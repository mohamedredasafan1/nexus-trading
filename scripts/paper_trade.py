"""Paper trade — fetch real prices, run the 9-agent swarm, record to Supabase.

Usage:
    python -m scripts.paper_trade                    # defaults: ETH/SOL pair
    python -m scripts.paper_trade --pair BTC ETH     # custom pair
    python -m scripts.paper_trade --record           # also write to Supabase
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


async def fetch_prices_binance(symbols: list[str]) -> dict[str, float]:
    """Fetch live prices from Binance Futures API (no key required)."""
    import httpx

    prices: dict[str, float] = {}
    async with httpx.AsyncClient(timeout=15.0) as client:
        for sym in symbols:
            try:
                resp = await client.get(
                    "https://fapi.binance.com/fapi/v1/ticker/price",
                    params={"symbol": f"{sym}USDT"},
                )
                if resp.status_code == 200:
                    prices[sym] = float(resp.json()["price"])
            except Exception as e:
                print(f"  [WARN] Binance price fetch failed for {sym}: {e}")
    return prices


async def record_to_supabase(decision_dict: dict, signal_dict: dict) -> bool:
    """Write decision to Supabase agent_decisions table."""
    try:
        from nexus.config import get_settings
        cfg = get_settings()
        if not cfg.supabase_url or not cfg.supabase_key:
            print("  [SKIP] No Supabase credentials configured")
            return False

        import httpx

        row = {
            "decision_id": decision_dict["decision_id"],
            "pair_id": signal_dict["pair_id"],
            "action": decision_dict["action"],
            "confidence": decision_dict["confidence"],
            "z_score": decision_dict["z_score"],
            "risk_vetoed": decision_dict["risk_vetoed"],
            "veto_reason": decision_dict.get("veto_reason", ""),
            "regime": decision_dict["regime"],
            "consensus": decision_dict.get("is_consensus", False),
            "vote_count": decision_dict["vote_count"],
            "trace_id": decision_dict.get("trace_id", ""),
            "metadata": json.dumps({
                "hedge_ratio": decision_dict.get("hedge_ratio", 1.0),
                "suggested_size_pct": decision_dict.get("suggested_size_pct", 0.01),
            }),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(decision_dict["ts"])),
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{cfg.supabase_url}/rest/v1/agent_decisions",
                headers={
                    "apikey": cfg.supabase_key,
                    "Authorization": f"Bearer {cfg.supabase_key}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                },
                json=row,
            )
            if resp.status_code in (200, 201):
                print(f"  [OK] Recorded to Supabase: {decision_dict['decision_id']}")
                return True
            else:
                print(f"  [WARN] Supabase insert returned {resp.status_code}: {resp.text}")
                return False
    except Exception as e:
        print(f"  [ERROR] Supabase recording failed: {e}")
        return False


async def run_paper_trade(pair: tuple[str, str], record: bool = False) -> None:
    """Run one paper trade cycle: prices → signal → swarm → decision."""
    from nexus.models.signals import SpreadSignal, RegimeState
    from nexus.agents.pipeline import run_swarm_pipeline
    import numpy as np

    sym_a, sym_b = pair
    pair_id = f"{sym_a}-{sym_b}"

    print(f"\n{'='*60}")
    print(f"  NEXUS Paper Trade — {pair_id}")
    print(f"{'='*60}\n")

    # Step 1: Fetch real prices
    print("[1/4] Fetching live prices from Binance...")
    prices = await fetch_prices_binance([sym_a, sym_b])
    if sym_a not in prices or sym_b not in prices:
        print(f"  [ERROR] Could not fetch prices for {sym_a} and/or {sym_b}")
        return

    price_a = prices[sym_a]
    price_b = prices[sym_b]
    print(f"  {sym_a}: ${price_a:,.2f}")
    print(f"  {sym_b}: ${price_b:,.2f}")

    # Step 2: Compute spread signal
    print("\n[2/4] Computing spread signal...")
    hedge_ratio = price_a / price_b
    spread = np.log(price_a) - hedge_ratio * np.log(price_b)
    spread_mean = 0.0
    spread_std = max(abs(spread) * 0.3, 0.001)
    z_score = (spread - spread_mean) / spread_std

    signal = SpreadSignal(
        pair=pair,
        spread_value=float(spread),
        spread_mean=spread_mean,
        spread_std=spread_std,
        z_score=float(z_score),
        hedge_ratio=float(hedge_ratio),
        half_life=24.0,
        adf_pvalue=0.03,
        correlation=0.75,
        price_a=price_a,
        price_b=price_b,
        regime=RegimeState.MEAN_REVERTING,
    )

    print(f"  Spread: {spread:.6f}")
    print(f"  Z-Score: {z_score:.4f}")
    print(f"  Hedge Ratio: {hedge_ratio:.6f}")
    print(f"  Entry Direction: {signal.entry_direction}")

    # Step 3: Run swarm pipeline with live Groq LLM
    print(f"\n[3/4] Running 9-agent swarm pipeline (live Groq LLM)...")
    start = time.time()
    decision = await run_swarm_pipeline(signal)
    elapsed = time.time() - start

    print(f"\n  Pipeline completed in {elapsed:.1f}s")
    print(f"\n{'-'*40}")
    print(f"  DECISION SUMMARY")
    print(f"{'-'*40}")
    print(f"  Decision ID : {decision.decision_id}")
    print(f"  Action      : {decision.action}")
    print(f"  Confidence  : {decision.confidence.value} (T{decision.confidence.tier})")
    print(f"  Risk Vetoed : {decision.risk_vetoed}")
    if decision.veto_reason:
        print(f"  Veto Reason : {decision.veto_reason}")
    print(f"  Regime      : {decision.regime.value}")
    print(f"  Size %      : {decision.suggested_size_pct:.4f}")
    print(f"  Consensus   : {decision.is_consensus}")
    print(f"  Votes       : {len(decision.votes)}")
    for v in decision.votes:
        conf = v.confidence.value if hasattr(v.confidence, "value") else v.confidence
        print(f"    - {v.agent_name:20s} | {v.stance:8s} | {conf}")
    print(f"{'-'*40}")

    if decision.bull_case:
        bull = decision.bull_case[:200].encode("ascii", errors="replace").decode()
        print(f"\n  BULL CASE: {bull}...")
    if decision.bear_case:
        bear = decision.bear_case[:200].encode("ascii", errors="replace").decode()
        print(f"\n  BEAR CASE: {bear}...")

    # Step 4: Record to Supabase
    if record:
        print(f"\n[4/4] Recording to Supabase...")
        await record_to_supabase(decision.to_dict(), signal.to_dict())
    else:
        print(f"\n[4/4] Skipping Supabase recording (use --record to enable)")

    print(f"\n{'='*60}")
    print(f"  Paper trade complete!")
    print(f"{'='*60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS Paper Trade")
    parser.add_argument("--pair", nargs=2, default=["ETH", "SOL"],
                        metavar=("SYM_A", "SYM_B"), help="Trading pair (default: ETH SOL)")
    parser.add_argument("--record", action="store_true",
                        help="Record decision to Supabase")
    args = parser.parse_args()

    asyncio.run(run_paper_trade(tuple(args.pair), record=args.record))


if __name__ == "__main__":
    main()
