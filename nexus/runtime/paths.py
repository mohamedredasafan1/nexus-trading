from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = _REPO
EXTERNAL_ROOT: Path = _REPO / "external"

_VENDOR_PYTHON_ROOTS: tuple[tuple[Path, str], ...] = (
    (EXTERNAL_ROOT / "mem0", "mem0ai from external/mem0"),
    (EXTERNAL_ROOT / "qlib", "microsoft/qlib"),
    (EXTERNAL_ROOT / "lightrag", "HKUDS/LightRAG"),
    (EXTERNAL_ROOT / "nautilus_trader", "nautechsystems/nautilus_trader"),
    (EXTERNAL_ROOT / "openbb", "OpenBB-finance/OpenBB"),
    (EXTERNAL_ROOT / "deer_flow" / "backend", "bytedance/deer-flow backend"),
)


def ensure_vendor_paths(*, verbose: bool = False) -> list[Path]:
    """Prepend vendored repo roots so `import mem0`, `import qlib`, etc. resolve without separate pip installs."""
    added: list[Path] = []
    for root, label in _VENDOR_PYTHON_ROOTS:
        if not root.is_dir():
            continue
        s = str(root.resolve())
        if s not in sys.path:
            sys.path.insert(0, s)
            added.append(root)
            if verbose:
                print(f"[nexus] sys.path += {label} -> {root}", flush=True)
    return added


def vibe_skills_root() -> Path:
    return EXTERNAL_ROOT / "vibe_trading" / "agent" / "src" / "skills"
