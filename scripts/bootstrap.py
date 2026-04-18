#!/usr/bin/env python3
"""NEXUS bootstrap — full environment setup and validation.

Usage:
    python scripts/bootstrap.py [--skip-repos] [--skip-db] [--dev]

Steps:
    1. Create virtual environment & install dependencies
    2. Clone reference repositories (optional)
    3. Initialize database schema (Supabase/TimescaleDB)
    4. Validate environment variables
    5. Run initial pair discovery scan
    6. Generate .env from .env.example if missing
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"

REFERENCE_REPOS = [
    ("nautilus_trader", "https://github.com/nautechsystems/nautilus_trader.git"),
    ("trading_agents", "https://github.com/TauricResearch/TradingAgents.git"),
    ("lightrag", "https://github.com/HKUDS/LightRAG.git"),
    ("ai_trader", "https://github.com/HKUDS/AI-Trader.git"),
    ("mem0", "https://github.com/mem0ai/mem0.git"),
    ("qlib", "https://github.com/microsoft/qlib.git"),
    ("hummingbot", "https://github.com/hummingbot/hummingbot.git"),
    ("supermemory", "https://github.com/supermemoryai/supermemory.git"),
]

REQUIRED_ENV_VARS = [
    "NEXUS_ENV",
    "NEXUS_HYPERLIQUID_WALLET_ADDRESS",
]

OPTIONAL_ENV_VARS = [
    "NEXUS_ANTHROPIC_API_KEY",
    "NEXUS_OPENAI_API_KEY",
    "NEXUS_TELEGRAM_BOT_TOKEN",
    "NEXUS_LANGFUSE_PUBLIC_KEY",
    "NEXUS_SUPABASE_URL",
    "NEXUS_REDIS_URL",
]


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  > {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd or ROOT, check=check, capture_output=False)


def step_env_file() -> None:
    """Create .env from .env.example if it doesn't exist."""
    print("\n[1/6] Checking .env file...")
    if ENV_FILE.exists():
        print("  .env already exists, skipping.")
        return
    if ENV_EXAMPLE.exists():
        shutil.copy(ENV_EXAMPLE, ENV_FILE)
        print("  Created .env from .env.example — edit it with your API keys.")
    else:
        print("  WARNING: No .env.example found. Creating minimal .env.")
        ENV_FILE.write_text(
            "NEXUS_ENV=dev\n"
            "NEXUS_HYPERLIQUID_WALLET_ADDRESS=\n"
            "NEXUS_ANTHROPIC_API_KEY=\n"
            "NEXUS_REDIS_URL=redis://localhost:6379/0\n"
        )


def step_venv() -> None:
    """Create virtual environment and install dependencies."""
    print("\n[2/6] Setting up Python environment...")
    venv_path = ROOT / ".venv"
    if not venv_path.exists():
        run([sys.executable, "-m", "venv", str(venv_path)])
        print("  Virtual environment created.")

    # Determine python and pip paths
    if sys.platform == "win32":
        python = str(venv_path / "Scripts" / "python")
        pip = str(venv_path / "Scripts" / "pip")
    else:
        python = str(venv_path / "bin" / "python")
        pip = str(venv_path / "bin" / "pip")

    run([python, "-m", "pip", "install", "-U", "pip"])
    run([python, "-m", "pip", "install", "-U", "setuptools", "wheel"])
    run([python, "-m", "pip", "install", "-e", ".[llm,memory,observability,websocket]"])
    print("  Dependencies installed.")


def step_clone_repos(skip: bool = False) -> None:
    """Clone reference repositories for study/reference."""
    print("\n[3/6] Reference repositories...")
    if skip:
        print("  Skipped (--skip-repos).")
        return

    ext_dir = ROOT / "external"
    ext_dir.mkdir(exist_ok=True)

    for name, url in REFERENCE_REPOS:
        dest = ext_dir / name
        if dest.exists():
            print(f"  {name}: already cloned.")
            continue
        result = run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            check=False,
        )
        if result.returncode != 0:
            print(f"  WARNING: Failed to clone {name}")


def step_database(skip: bool = False) -> None:
    """Initialize database schema."""
    print("\n[4/6] Database initialization...")
    if skip:
        print("  Skipped (--skip-db).")
        return

    init_sql = ROOT / "scripts" / "init_db.sql"
    if not init_sql.exists():
        print("  No init_db.sql found, skipping.")
        return

    db_url = os.environ.get("NEXUS_SUPABASE_URL", "")
    if not db_url:
        print("  No NEXUS_SUPABASE_URL set. Run with docker-compose instead:")
        print("    docker-compose up -d postgres")
        print("  The init_db.sql will be applied automatically.")
        return

    try:
        result = run(
            ["psql", db_url, "-f", str(init_sql)],
            check=False,
        )
        if result.returncode == 0:
            print("  Database schema applied.")
        else:
            print("  WARNING: psql failed. Ensure PostgreSQL is running.")
    except FileNotFoundError:
        print("  psql not found. Install postgresql-client or use docker-compose.")


def step_validate_env() -> None:
    """Validate environment variables."""
    print("\n[5/6] Validating environment...")

    # Load .env file
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                if key.strip() not in os.environ:
                    os.environ[key.strip()] = value.strip()

    missing_required = [v for v in REQUIRED_ENV_VARS if not os.environ.get(v)]
    missing_optional = [v for v in OPTIONAL_ENV_VARS if not os.environ.get(v)]

    if missing_required:
        print(f"  MISSING REQUIRED: {', '.join(missing_required)}")
        print("  Set these in .env before running NEXUS.")
    else:
        print("  All required variables present.")

    if missing_optional:
        print(f"  Optional (not set): {', '.join(missing_optional)}")
        print("  Some features will be disabled.")


def step_initial_scan(dev: bool = False) -> None:
    """Run initial pair discovery if in dev mode."""
    print("\n[6/6] Initial setup...")
    if dev:
        print("  Dev mode: skipping initial pair scan.")
        print("  Run manually: python -m nexus.main scan")
        return
    print("  Run pair discovery: python -m nexus.main scan")
    print("  Start trading: python -m nexus.main trade")
    print("  Start API: python -m nexus.main api")


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS Bootstrap")
    parser.add_argument("--skip-repos", action="store_true", help="Skip cloning reference repos")
    parser.add_argument("--skip-db", action="store_true", help="Skip database initialization")
    parser.add_argument("--dev", action="store_true", help="Dev mode (minimal setup)")
    args = parser.parse_args()

    print("=" * 60)
    print("  NEXUS Bootstrap — Neural Expert Unified System")
    print("=" * 60)

    step_env_file()
    step_venv()
    step_clone_repos(skip=args.skip_repos)
    step_database(skip=args.skip_db)
    step_validate_env()
    step_initial_scan(dev=args.dev)

    print("\n" + "=" * 60)
    print("  Bootstrap complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
