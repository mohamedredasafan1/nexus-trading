"""Skills catalog — dynamic skill library with hot-reload and versioning."""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class SkillManifest:
    """Metadata for a registered skill."""
    skill_id: str
    name: str
    description: str
    version: str = "1.0.0"
    author: str = "nexus"
    category: str = "general"           # "strategy", "analysis", "data", "risk", "reporting"
    entry_point: str = ""               # module.function
    parameters: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    ts_registered: float = 0.0
    ts_last_used: float = 0.0
    use_count: int = 0
    enabled: bool = True
    source_hash: str = ""

    def __post_init__(self) -> None:
        if self.ts_registered == 0:
            self.ts_registered = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "category": self.category,
            "entry_point": self.entry_point,
            "tags": self.tags,
            "use_count": self.use_count,
            "enabled": self.enabled,
        }


class SkillsCatalog:
    """
    Dynamic skills library with:
    - Registration / discovery of skills (strategies, indicators, reports)
    - Hot-reload: update skills without restart
    - Versioning: track skill evolution
    - Usage tracking: which skills are used most
    - Category-based search
    """

    def __init__(self, skills_dir: str | Path = "skills") -> None:
        self._skills: dict[str, SkillManifest] = {}
        self._executors: dict[str, Callable] = {}
        self._skills_dir = Path(skills_dir)
        self._skills_dir.mkdir(parents=True, exist_ok=True)

    def register(
        self,
        skill_id: str,
        name: str,
        description: str,
        executor: Callable,
        category: str = "general",
        version: str = "1.0.0",
        tags: list[str] | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> SkillManifest:
        """Register a new skill."""
        manifest = SkillManifest(
            skill_id=skill_id,
            name=name,
            description=description,
            version=version,
            category=category,
            entry_point=f"{executor.__module__}.{executor.__name__}",
            parameters=parameters or {},
            tags=tags or [],
        )

        # Compute source hash for change detection
        try:
            source = importlib.util.find_spec(executor.__module__)
            if source and source.origin:
                content = Path(source.origin).read_bytes()
                manifest.source_hash = hashlib.md5(content).hexdigest()
        except Exception:
            pass

        self._skills[skill_id] = manifest
        self._executors[skill_id] = executor

        logger.info("skill_registered", id=skill_id, name=name, category=category)
        return manifest

    def execute(self, skill_id: str, **kwargs: Any) -> Any:
        """Execute a skill by ID."""
        if skill_id not in self._skills:
            raise ValueError(f"Unknown skill: {skill_id}")

        manifest = self._skills[skill_id]
        if not manifest.enabled:
            raise RuntimeError(f"Skill '{skill_id}' is disabled")

        executor = self._executors.get(skill_id)
        if not executor:
            raise RuntimeError(f"No executor for skill '{skill_id}'")

        manifest.use_count += 1
        manifest.ts_last_used = time.time()

        try:
            result = executor(**kwargs)
            return result
        except Exception as e:
            logger.error("skill_execution_error", skill_id=skill_id, error=str(e))
            raise

    async def execute_async(self, skill_id: str, **kwargs: Any) -> Any:
        """Execute a skill asynchronously."""
        if skill_id not in self._skills:
            raise ValueError(f"Unknown skill: {skill_id}")

        manifest = self._skills[skill_id]
        if not manifest.enabled:
            raise RuntimeError(f"Skill '{skill_id}' is disabled")

        executor = self._executors.get(skill_id)
        if not executor:
            raise RuntimeError(f"No executor for skill '{skill_id}'")

        manifest.use_count += 1
        manifest.ts_last_used = time.time()

        import asyncio
        if asyncio.iscoroutinefunction(executor):
            return await executor(**kwargs)
        return executor(**kwargs)

    def get(self, skill_id: str) -> SkillManifest | None:
        return self._skills.get(skill_id)

    def search(
        self,
        query: str = "",
        category: str | None = None,
        tags: list[str] | None = None,
    ) -> list[SkillManifest]:
        """Search skills by query, category, or tags."""
        results: list[SkillManifest] = []
        query_lower = query.lower()

        for manifest in self._skills.values():
            if category and manifest.category != category:
                continue
            if tags and not set(tags).intersection(set(manifest.tags)):
                continue
            if query_lower and query_lower not in manifest.name.lower() and query_lower not in manifest.description.lower():
                continue
            results.append(manifest)

        return sorted(results, key=lambda x: x.use_count, reverse=True)

    def list_all(self) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self._skills.values()]

    def enable(self, skill_id: str) -> bool:
        if skill_id in self._skills:
            self._skills[skill_id].enabled = True
            return True
        return False

    def disable(self, skill_id: str) -> bool:
        if skill_id in self._skills:
            self._skills[skill_id].enabled = False
            return True
        return False

    def hot_reload(self, skill_id: str) -> bool:
        """Reload a skill's module to pick up code changes."""
        manifest = self._skills.get(skill_id)
        if not manifest:
            return False

        try:
            parts = manifest.entry_point.rsplit(".", 1)
            if len(parts) == 2:
                module_name, func_name = parts
                module = importlib.import_module(module_name)
                importlib.reload(module)
                new_func = getattr(module, func_name)
                self._executors[skill_id] = new_func

                # Update hash
                spec = importlib.util.find_spec(module_name)
                if spec and spec.origin:
                    content = Path(spec.origin).read_bytes()
                    manifest.source_hash = hashlib.md5(content).hexdigest()

                logger.info("skill_hot_reloaded", skill_id=skill_id)
                return True
        except Exception as e:
            logger.error("skill_reload_failed", skill_id=skill_id, error=str(e))

        return False

    def save_index(self, path: str | Path | None = None) -> Path:
        """Save skill index to disk."""
        p = Path(path) if path else self._skills_dir / "skills_index.json"
        data = {
            "skills": {sid: m.to_dict() for sid, m in self._skills.items()},
            "ts_saved": time.time(),
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return p

    @property
    def count(self) -> int:
        return len(self._skills)

    def stats(self) -> dict[str, Any]:
        categories: dict[str, int] = {}
        for m in self._skills.values():
            categories[m.category] = categories.get(m.category, 0) + 1
        return {
            "total_skills": len(self._skills),
            "categories": categories,
            "most_used": sorted(
                [(m.skill_id, m.use_count) for m in self._skills.values()],
                key=lambda x: x[1], reverse=True,
            )[:5],
        }


def build_default_catalog() -> SkillsCatalog:
    """Build catalog with built-in NEXUS skills."""
    catalog = SkillsCatalog()

    # Register built-in strategies
    from nexus.quant.spread_math import compute_z_score, compute_half_life, compute_hurst_exponent
    from nexus.quant.cointegration import analyze_pair, find_cointegrated_pairs
    from nexus.quant.performance import compute_sharpe, compute_sortino, full_performance_report

    catalog.register("z_score", "Z-Score Computation", "Compute rolling z-score for a spread", compute_z_score, category="analysis", tags=["spread", "signal"])
    catalog.register("half_life", "Half-Life Estimation", "Estimate mean-reversion half-life", compute_half_life, category="analysis", tags=["spread", "mr"])
    catalog.register("hurst", "Hurst Exponent", "Compute Hurst exponent for regime detection", compute_hurst_exponent, category="analysis", tags=["regime"])
    catalog.register("pair_analysis", "Pair Cointegration Analysis", "Full ADF + Johansen analysis for a pair", analyze_pair, category="strategy", tags=["cointegration"])
    catalog.register("pair_scan", "Cointegrated Pair Scanner", "Scan universe for cointegrated pairs", find_cointegrated_pairs, category="strategy", tags=["scan"])
    catalog.register("sharpe", "Sharpe Ratio", "Compute annualized Sharpe ratio", compute_sharpe, category="analysis", tags=["performance"])
    catalog.register("sortino", "Sortino Ratio", "Compute Sortino ratio", compute_sortino, category="analysis", tags=["performance"])
    catalog.register("perf_report", "Performance Report", "Generate full performance report", full_performance_report, category="reporting", tags=["report"])

    return catalog
