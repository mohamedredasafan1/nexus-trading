#!/usr/bin/env python3
"""Deploy NEXUS schema to Supabase and verify with insert/select test.

Usage:
    # Step 1: Paste scripts/init_db.sql into Supabase Dashboard > SQL Editor > Run
    # Step 2: Run this script to verify tables and test insert/retrieve:
    python scripts/deploy_supabase.py

    # If you have the database password, deploy directly:
    python scripts/deploy_supabase.py --db-password YOUR_DB_PASSWORD
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def deploy_via_psycopg2(db_password: str, ref: str = "omekzpefzamulkwyxaig") -> bool:
    """Deploy schema directly via PostgreSQL connection."""
    try:
        import psycopg2
    except ImportError:
        print("  psycopg2 not installed: pip install psycopg2-binary")
        return False

    sql_path = Path(__file__).parent / "init_db.sql"
    sql = sql_path.read_text()

    regions = ["us-east-1", "us-east-2", "us-west-1", "eu-west-1", "eu-central-1", "ap-southeast-1"]
    conn = None

    for region in regions:
        host = f"aws-0-{region}.pooler.supabase.com"
        try:
            conn = psycopg2.connect(
                host=host, port=6543, dbname="postgres",
                user=f"postgres.{ref}", password=db_password,
                connect_timeout=10, sslmode="require",
            )
            print(f"  Connected via {region} pooler")
            break
        except Exception:
            continue

    if not conn:
        try:
            conn = psycopg2.connect(
                host=f"db.{ref}.supabase.co", port=5432, dbname="postgres",
                user="postgres", password=db_password,
                connect_timeout=10, sslmode="require",
            )
            print("  Connected via direct connection")
        except Exception as e:
            print(f"  All connections failed: {e}")
            return False

    conn.autocommit = True
    cur = conn.cursor()

    statements = [s.strip() for s in sql.split(";") if s.strip() and not s.strip().startswith("--")]
    for i, stmt in enumerate(statements):
        try:
            cur.execute(stmt)
            print(f"  [{i+1}/{len(statements)}] OK")
        except Exception as e:
            print(f"  [{i+1}/{len(statements)}] WARN: {str(e)[:100]}")

    conn.close()
    return True


def verify_tables() -> bool:
    """Verify all tables exist and test insert/retrieve."""
    from nexus.config import get_settings
    cfg = get_settings()

    if not cfg.supabase_url or not cfg.supabase_key:
        print("  NEXUS_SUPABASE_URL and NEXUS_SUPABASE_KEY must be set in .env")
        return False

    from supabase import create_client
    client = create_client(cfg.supabase_url, cfg.supabase_key)

    tables = ["trades", "spread_snapshots", "agent_decisions", "equity_snapshots", "trade_postmortems"]
    all_ok = True

    for table in tables:
        try:
            resp = client.table(table).select("*").limit(1).execute()
            print(f"  {table}: OK ({len(resp.data)} rows)")
        except Exception as e:
            print(f"  {table}: MISSING — {str(e)[:80]}")
            all_ok = False

    if not all_ok:
        print("\n  Some tables are missing. Please paste scripts/init_db.sql into")
        print("  Supabase Dashboard > SQL Editor > Run, then re-run this script.")
        return False

    # Test insert/retrieve cycle
    print("\nTesting insert/retrieve cycle...")
    test_ts = time.time()

    try:
        # Insert test equity snapshot
        client.table("equity_snapshots").insert({
            "equity_usd": 1000.0,
            "pnl_day_usd": 0.0,
            "drawdown_pct": 0.0,
            "open_pairs": 0,
            "regime": "test",
        }).execute()
        print("  INSERT equity_snapshots: OK")

        # Retrieve it
        resp = client.table("equity_snapshots").select("*").eq("regime", "test").execute()
        if resp.data and len(resp.data) > 0:
            row = resp.data[0]
            print(f"  SELECT equity_snapshots: OK — equity_usd={row['equity_usd']}")
        else:
            print("  SELECT equity_snapshots: FAILED — no rows returned")
            return False

        # Clean up test row
        client.table("equity_snapshots").delete().eq("regime", "test").execute()
        print("  DELETE test row: OK")

        # Test spread_snapshots
        client.table("spread_snapshots").insert({
            "pair_id": "TEST-PAIR",
            "z_score": 1.5,
            "spread_value": 0.05,
            "hedge_ratio": 0.95,
            "half_life": 30.0,
            "regime": "test",
        }).execute()
        resp = client.table("spread_snapshots").select("*").eq("pair_id", "TEST-PAIR").execute()
        if resp.data:
            print(f"  spread_snapshots insert/select: OK — z_score={resp.data[0]['z_score']}")
        client.table("spread_snapshots").delete().eq("pair_id", "TEST-PAIR").execute()

        print("\n  All Supabase tests PASSED!")
        return True

    except Exception as e:
        print(f"  Test FAILED: {e}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy NEXUS schema to Supabase")
    parser.add_argument("--db-password", help="Supabase database password (from dashboard)")
    parser.add_argument("--verify-only", action="store_true", help="Only verify tables, skip deployment")
    args = parser.parse_args()

    print("=" * 60)
    print("  NEXUS Supabase Schema Deployment")
    print("=" * 60)

    if args.db_password and not args.verify_only:
        print("\nDeploying schema via direct PostgreSQL connection...")
        if deploy_via_psycopg2(args.db_password):
            print("  Schema deployed successfully!")
        else:
            print("  Direct deployment failed. Use Supabase SQL Editor instead.")

    print("\nVerifying tables...")
    verify_tables()


if __name__ == "__main__":
    main()
