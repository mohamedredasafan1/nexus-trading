"""Approximate LOC under external/ + nexus/ (excludes .venv, node_modules)."""

from __future__ import annotations

import sys
from pathlib import Path

EXTS = frozenset(
    {
        ".py",
        ".rs",
        ".ts",
        ".tsx",
        ".go",
        ".java",
        ".md",
        ".sql",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
    }
)
SKIP = frozenset({".venv", "node_modules", "dist", ".git", "__pycache__", ".pytest_cache"})


def count_under(root: Path) -> tuple[int, int]:
    files = 0
    lines = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP for part in p.parts):
            continue
        if p.suffix.lower() not in EXTS:
            continue
        try:
            with p.open(encoding="utf-8", errors="ignore") as f:
                lines += sum(1 for _ in f)
            files += 1
        except OSError:
            continue
    return files, lines


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parts = [
        repo / "nexus",
        repo / "external",
        repo / "dashboard" / "src",
        repo / "tests",
    ]
    total_f, total_l = 0, 0
    for d in parts:
        if d.is_dir():
            f, l = count_under(d)
            print(f"{d.relative_to(repo)}: {l:,} lines in {f:,} files")
            total_f += f
            total_l += l
    print(f"TOTAL (listed trees): {total_l:,} lines in {total_f:,} files")


if __name__ == "__main__":
    main()
    sys.exit(0)
