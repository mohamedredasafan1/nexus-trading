"""Model registry — version control and lifecycle management for ML models.

Tracks model versions, training metadata, performance metrics,
and provides model selection for production deployment.

Features:
- Model versioning with semantic versioning
- Training metadata capture (data, params, metrics)
- Champion/challenger model management
- Automatic promotion based on performance criteria
- Model artifact storage and retrieval
- A/B testing framework
- Model deprecation and cleanup
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ModelVersion:
    """A registered model version."""
    model_id: str
    model_name: str
    version: str                   # Semantic version "1.0.0"
    status: str = "staging"        # staging, production, deprecated, archived
    created_at: float = 0.0

    # Training metadata
    training_samples: int = 0
    training_features: int = 0
    training_duration_s: float = 0.0
    training_params: dict[str, Any] = field(default_factory=dict)

    # Performance metrics
    train_mse: float = 0.0
    val_mse: float = 0.0
    val_accuracy: float = 0.0
    val_sharpe: float = 0.0
    test_mse: float = 0.0
    test_accuracy: float = 0.0

    # Production metrics
    production_predictions: int = 0
    production_accuracy: float = 0.0
    production_sharpe: float = 0.0
    production_start_ts: float = 0.0
    production_errors: int = 0

    # Feature info
    feature_importance: dict[str, float] = field(default_factory=dict)
    feature_version: str = "v1"

    # Lineage
    parent_version: str = ""
    retrain_reason: str = ""

    def __post_init__(self) -> None:
        if self.created_at == 0.0:
            self.created_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "version": self.version,
            "status": self.status,
            "created_at": self.created_at,
            "training_samples": self.training_samples,
            "val_mse": round(self.val_mse, 8),
            "val_accuracy": round(self.val_accuracy, 4),
            "val_sharpe": round(self.val_sharpe, 4),
            "production_predictions": self.production_predictions,
            "production_accuracy": round(self.production_accuracy, 4),
            "production_sharpe": round(self.production_sharpe, 4),
            "top_features": dict(sorted(
                self.feature_importance.items(),
                key=lambda x: x[1], reverse=True,
            )[:10]),
        }


@dataclass(slots=True)
class ABTestResult:
    """Result from an A/B test between model versions."""
    challenger_id: str
    champion_id: str
    test_samples: int
    challenger_accuracy: float
    champion_accuracy: float
    challenger_sharpe: float
    champion_sharpe: float
    p_value: float
    winner: str                    # "challenger", "champion", "inconclusive"
    duration_hours: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "challenger": self.challenger_id,
            "champion": self.champion_id,
            "samples": self.test_samples,
            "challenger_accuracy": round(self.challenger_accuracy, 4),
            "champion_accuracy": round(self.champion_accuracy, 4),
            "p_value": round(self.p_value, 4),
            "winner": self.winner,
            "duration_hours": round(self.duration_hours, 2),
        }


@dataclass
class PromotionCriteria:
    """Criteria for promoting a model to production."""
    min_val_accuracy: float = 0.52
    min_val_sharpe: float = 0.5
    max_val_mse: float = 0.1
    min_training_samples: int = 200
    min_improvement_pct: float = 2.0    # Must beat champion by this %
    min_ab_test_samples: int = 100
    max_p_value: float = 0.05


class ModelRegistry:
    """
    Model version control and lifecycle management.

    Tracks model versions, manages champion/challenger promotion,
    and provides model selection for production use.

    Parameters:
        storage_path: Path for model artifact storage
        promotion_criteria: Criteria for model promotion
        max_versions: Maximum versions to keep per model
    """

    def __init__(
        self,
        storage_path: str | Path | None = None,
        promotion_criteria: PromotionCriteria | None = None,
        max_versions: int = 20,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path else None
        self.criteria = promotion_criteria or PromotionCriteria()
        self.max_versions = max_versions

        self._versions: dict[str, ModelVersion] = {}
        self._model_versions: dict[str, list[str]] = defaultdict(list)  # model_name -> [version_ids]
        self._champion: dict[str, str] = {}  # model_name -> version_id of production model
        self._ab_tests: list[ABTestResult] = []
        self._version_counter: int = 0

    def register(
        self,
        model_name: str,
        version: str | None = None,
        training_params: dict[str, Any] | None = None,
        training_samples: int = 0,
        training_features: int = 0,
        training_duration_s: float = 0.0,
        val_mse: float = 0.0,
        val_accuracy: float = 0.0,
        val_sharpe: float = 0.0,
        feature_importance: dict[str, float] | None = None,
        feature_version: str = "v1",
        retrain_reason: str = "",
    ) -> ModelVersion:
        """Register a new model version."""
        self._version_counter += 1

        if version is None:
            # Auto-increment version
            existing = self._model_versions.get(model_name, [])
            if existing:
                last = self._versions[existing[-1]]
                parts = last.version.split(".")
                parts[-1] = str(int(parts[-1]) + 1)
                version = ".".join(parts)
            else:
                version = "1.0.0"

        model_id = f"{model_name}:{version}"

        parent = ""
        if model_name in self._champion:
            parent = self._champion[model_name]

        mv = ModelVersion(
            model_id=model_id,
            model_name=model_name,
            version=version,
            status="staging",
            training_samples=training_samples,
            training_features=training_features,
            training_duration_s=training_duration_s,
            training_params=training_params or {},
            val_mse=val_mse,
            val_accuracy=val_accuracy,
            val_sharpe=val_sharpe,
            feature_importance=feature_importance or {},
            feature_version=feature_version,
            parent_version=parent,
            retrain_reason=retrain_reason,
        )

        self._versions[model_id] = mv
        self._model_versions[model_name].append(model_id)

        # Trim old versions
        if len(self._model_versions[model_name]) > self.max_versions:
            old_id = self._model_versions[model_name].pop(0)
            old = self._versions.get(old_id)
            if old and old.status not in ("production",):
                old.status = "archived"

        logger.info(
            "model_registered",
            model_id=model_id,
            val_accuracy=round(val_accuracy, 4),
            val_sharpe=round(val_sharpe, 4),
        )

        # Auto-promote if no champion exists and criteria are met
        if model_name not in self._champion:
            if self._meets_criteria(mv):
                self.promote(model_id)

        return mv

    def promote(self, model_id: str) -> bool:
        """Promote a model version to production."""
        mv = self._versions.get(model_id)
        if not mv:
            return False

        # Demote current champion
        if mv.model_name in self._champion:
            old_id = self._champion[mv.model_name]
            old = self._versions.get(old_id)
            if old:
                old.status = "deprecated"

        mv.status = "production"
        mv.production_start_ts = time.time()
        self._champion[mv.model_name] = model_id

        logger.info("model_promoted", model_id=model_id)
        return True

    def get_champion(self, model_name: str) -> ModelVersion | None:
        """Get the current production model for a given model name."""
        champ_id = self._champion.get(model_name)
        if champ_id:
            return self._versions.get(champ_id)
        return None

    def should_promote(self, challenger_id: str) -> tuple[bool, str]:
        """Check if a challenger should be promoted over the current champion."""
        challenger = self._versions.get(challenger_id)
        if not challenger:
            return False, "Challenger not found"

        if not self._meets_criteria(challenger):
            return False, "Does not meet minimum criteria"

        champion_id = self._champion.get(challenger.model_name)
        if not champion_id:
            return True, "No current champion"

        champion = self._versions.get(champion_id)
        if not champion:
            return True, "Champion not found"

        # Compare metrics
        improvement_acc = (
            (challenger.val_accuracy - champion.val_accuracy) / max(champion.val_accuracy, 0.01)
        ) * 100

        improvement_sharpe = (
            (challenger.val_sharpe - champion.val_sharpe) / max(abs(champion.val_sharpe), 0.01)
        ) * 100

        if improvement_acc >= self.criteria.min_improvement_pct:
            return True, f"Accuracy improved by {improvement_acc:.1f}%"

        if improvement_sharpe >= self.criteria.min_improvement_pct:
            return True, f"Sharpe improved by {improvement_sharpe:.1f}%"

        return False, f"Insufficient improvement (acc: {improvement_acc:.1f}%, sharpe: {improvement_sharpe:.1f}%)"

    def run_ab_test(
        self,
        challenger_id: str,
        predictions_challenger: list[tuple[float, float]],  # (predicted, actual)
        predictions_champion: list[tuple[float, float]],
    ) -> ABTestResult:
        """Run an A/B test between challenger and champion."""
        champion_id = self._champion.get(
            self._versions[challenger_id].model_name, ""
        ) if challenger_id in self._versions else ""

        # Compute accuracy
        c_correct = sum(1 for p, a in predictions_challenger if (p > 0) == (a > 0))
        ch_correct = sum(1 for p, a in predictions_champion if (p > 0) == (a > 0))
        n_c = max(len(predictions_challenger), 1)
        n_ch = max(len(predictions_champion), 1)

        c_acc = c_correct / n_c
        ch_acc = ch_correct / n_ch

        # Sharpe
        c_returns = [
            (1 if p > 0 else -1) * a for p, a in predictions_challenger
        ]
        ch_returns = [
            (1 if p > 0 else -1) * a for p, a in predictions_champion
        ]

        c_sharpe = _sharpe(c_returns)
        ch_sharpe = _sharpe(ch_returns)

        # Simplified z-test for proportions
        p_pooled = (c_correct + ch_correct) / (n_c + n_ch)
        if p_pooled > 0 and p_pooled < 1:
            se = math.sqrt(p_pooled * (1 - p_pooled) * (1/n_c + 1/n_ch))
            z_stat = (c_acc - ch_acc) / se if se > 0 else 0
            # Two-tailed p-value approximation
            p_value = 2 * (1 - _normal_cdf(abs(z_stat)))
        else:
            p_value = 1.0

        # Winner
        if p_value < self.criteria.max_p_value:
            winner = "challenger" if c_acc > ch_acc else "champion"
        else:
            winner = "inconclusive"

        result = ABTestResult(
            challenger_id=challenger_id,
            champion_id=champion_id,
            test_samples=n_c,
            challenger_accuracy=c_acc,
            champion_accuracy=ch_acc,
            challenger_sharpe=c_sharpe,
            champion_sharpe=ch_sharpe,
            p_value=p_value,
            winner=winner,
            duration_hours=0,  # Set externally
        )

        self._ab_tests.append(result)

        logger.info(
            "ab_test_complete",
            winner=winner,
            challenger_acc=round(c_acc, 4),
            champion_acc=round(ch_acc, 4),
            p_value=round(p_value, 4),
        )

        return result

    def record_production_prediction(
        self,
        model_name: str,
        correct: bool,
        pnl: float = 0.0,
    ) -> None:
        """Record a production prediction outcome."""
        champ_id = self._champion.get(model_name)
        if not champ_id:
            return

        mv = self._versions.get(champ_id)
        if not mv:
            return

        mv.production_predictions += 1

        # Rolling accuracy update
        alpha = 2 / (min(mv.production_predictions, 100) + 1)
        target = 1.0 if correct else 0.0
        mv.production_accuracy = alpha * target + (1 - alpha) * mv.production_accuracy

    def _meets_criteria(self, mv: ModelVersion) -> bool:
        """Check if a model version meets minimum promotion criteria."""
        if mv.val_accuracy < self.criteria.min_val_accuracy:
            return False
        if mv.val_sharpe < self.criteria.min_val_sharpe:
            return False
        if mv.val_mse > self.criteria.max_val_mse:
            return False
        if mv.training_samples < self.criteria.min_training_samples:
            return False
        return True

    # ── Queries ──────────────────────────────────────────────────────────

    def get_version(self, model_id: str) -> ModelVersion | None:
        return self._versions.get(model_id)

    def list_versions(self, model_name: str) -> list[ModelVersion]:
        """List all versions for a model."""
        ids = self._model_versions.get(model_name, [])
        return [self._versions[mid] for mid in ids if mid in self._versions]

    def list_champions(self) -> dict[str, ModelVersion]:
        """List all current production champions."""
        return {
            name: self._versions[vid]
            for name, vid in self._champion.items()
            if vid in self._versions
        }

    def model_lineage(self, model_id: str) -> list[str]:
        """Get model version lineage (parent chain)."""
        lineage = [model_id]
        current = self._versions.get(model_id)

        while current and current.parent_version:
            lineage.append(current.parent_version)
            current = self._versions.get(current.parent_version)

        return lineage

    def performance_comparison(self, model_name: str) -> list[dict[str, Any]]:
        """Compare performance across versions."""
        versions = self.list_versions(model_name)
        return [
            {
                "version": v.version,
                "status": v.status,
                "val_accuracy": round(v.val_accuracy, 4),
                "val_sharpe": round(v.val_sharpe, 4),
                "val_mse": round(v.val_mse, 8),
                "training_samples": v.training_samples,
                "prod_predictions": v.production_predictions,
                "prod_accuracy": round(v.production_accuracy, 4),
            }
            for v in versions
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "total_versions": len(self._versions),
            "models_tracked": len(self._model_versions),
            "champions": {
                name: self._versions[vid].version
                for name, vid in self._champion.items()
                if vid in self._versions
            },
            "staging_count": sum(1 for v in self._versions.values() if v.status == "staging"),
            "production_count": sum(1 for v in self._versions.values() if v.status == "production"),
            "deprecated_count": sum(1 for v in self._versions.values() if v.status == "deprecated"),
            "ab_tests_run": len(self._ab_tests),
        }


# ── Utility Functions ────────────────────────────────────────────────────

def _sharpe(returns: list[float]) -> float:
    """Compute Sharpe ratio from returns."""
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns)
    std = float(np.std(arr))
    if std == 0:
        return 0.0
    return float(np.mean(arr) / std * np.sqrt(252))


def _normal_cdf(x: float) -> float:
    """Standard normal CDF approximation."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))
