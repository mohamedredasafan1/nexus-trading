"""NEXUS main entry point — boots the full system."""

from __future__ import annotations

import asyncio
import signal
import sys

import structlog
import uvicorn

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


async def run_trading() -> None:
    """Boot the full NEXUS trading system."""
    from nexus.api.workers.trading_worker import TradingWorker
    from nexus.observability.telegram_condor import TelegramCondor

    settings = get_settings()
    worker = TradingWorker()
    condor = TelegramCondor()

    # Handle graceful shutdown
    shutdown_event = asyncio.Event()

    def _signal_handler() -> None:
        logger.info("shutdown_signal_received")
        shutdown_event.set()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    try:
        # Start Telegram condor in background
        telegram_task = asyncio.create_task(condor.start())

        # Start trading worker
        worker_task = asyncio.create_task(worker.start())

        logger.info(
            "nexus_system_started",
            env=settings.env,
            network=settings.hyperliquid_network,
            pairs=settings.pair_symbols,
            capital=settings.initial_capital_usd,
        )

        # Wait for shutdown
        await shutdown_event.wait()

    except KeyboardInterrupt:
        pass
    finally:
        logger.info("nexus_shutting_down")
        await worker.stop()
        await condor.stop()
        logger.info("nexus_shutdown_complete")


async def run_api() -> None:
    """Run just the API server."""
    settings = get_settings()
    config = uvicorn.Config(
        "nexus.api.server:app",
        host="0.0.0.0",
        port=settings.api_port,
        reload=settings.env == "dev",
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()


async def run_backtest_cli(
    symbol_a: str = "ETH",
    symbol_b: str = "BTC",
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> None:
    """Run a quick backtest from CLI."""
    from nexus.data.data_manager import DataManager
    from nexus.quant.backtest_detailed import run_spread_backtest_detailed
    from nexus.quant.cointegration import analyze_pair
    from nexus.quant.monte_carlo import full_stress_test

    dm = DataManager()
    print(f"\n🔍 Fetching data for {symbol_a}/{symbol_b}...")

    prices_a, prices_b = await dm.get_pair_prices(symbol_a, symbol_b)
    print(f"   Data points: {len(prices_a)}")

    # Cointegration analysis
    print(f"\n📊 Cointegration Analysis:")
    analysis = analyze_pair(prices_a.values, prices_b.values, symbol_a, symbol_b)
    print(f"   ADF p-value: {analysis.adf_pvalue:.6f}")
    print(f"   Hedge ratio: {analysis.hedge_ratio:.4f}")
    print(f"   Half-life: {analysis.half_life:.1f} bars")
    print(f"   Hurst: {analysis.hurst_exponent:.4f}")
    print(f"   Cointegrated: {'✅' if analysis.is_cointegrated else '❌'}")
    print(f"   Quality: {analysis.quality_grade} ({analysis.combined_score:.3f})")

    # Spread
    spread = prices_a - analysis.hedge_ratio * prices_b

    # Detailed backtest
    print(f"\n📈 Backtest Results (entry_z={entry_z}, exit_z={exit_z}):")
    result = run_spread_backtest_detailed(
        spread, entry_z=entry_z, exit_z=exit_z,
    )
    print(f"   Sharpe: {result.sharpe:.3f}")
    print(f"   Sortino: {result.sortino:.3f}")
    print(f"   Total P&L: {result.total_pnl:.4f}")
    print(f"   Max Drawdown: {result.max_drawdown:.2%}")
    print(f"   Win Rate: {result.win_rate:.1%}")
    print(f"   Trades: {result.trades_count}")
    print(f"   Profit Factor: {result.profit_factor:.2f}")
    print(f"   Avg Hold: {result.avg_hold_bars:.0f} bars")

    # Monte Carlo
    print(f"\n🎲 Monte Carlo Stress Test:")
    stress = full_stress_test(spread, entry_z=entry_z, exit_z=exit_z)
    summary = stress["summary"]
    print(f"   Shuffle Significant: {'✅' if summary['shuffle_significant'] else '❌'}")
    print(f"   Shuffle Confidence: {summary['shuffle_confidence']:.1f}%")
    print(f"   Bootstrap Prob Profit: {summary['bootstrap_prob_profit']:.1f}%")
    print(f"   Fat-Tail Survival: {summary['fat_tail_survival']:.1f}%")
    print(f"   Passes All Tests: {'✅' if summary['passes_all_tests'] else '❌'}")

    print(f"\n{'='*60}")
    if summary['passes_all_tests'] and analysis.is_cointegrated:
        print(f"✅ {symbol_a}/{symbol_b} is a STRONG candidate for stat-arb")
    elif analysis.is_cointegrated:
        print(f"⚠️ {symbol_a}/{symbol_b} is cointegrated but Monte Carlo raises concerns")
    else:
        print(f"❌ {symbol_a}/{symbol_b} does NOT pass cointegration tests")


async def run_pair_scan() -> None:
    """Scan the universe for cointegrated pairs."""
    from nexus.data.data_manager import DataManager
    from nexus.quant.cointegration import find_cointegrated_pairs

    settings = get_settings()
    dm = DataManager()
    symbols = settings.pair_symbols

    print(f"\n🔍 Scanning {len(symbols)} assets for cointegrated pairs...")
    prices_df = await dm.get_multi_asset_prices(symbols)
    print(f"   Data shape: {prices_df.shape}")

    pairs = find_cointegrated_pairs(
        prices_df,
        max_pairs=10,
    )

    print(f"\n📊 Found {len(pairs)} cointegrated pairs:\n")
    print(f"{'Pair':<20} {'Grade':<6} {'Score':<8} {'ADF-p':<10} {'HR':<8} {'HL':<8} {'Hurst':<8} {'Z':<8}")
    print("-" * 80)

    for p in pairs:
        print(
            f"{p.pair_id:<20} "
            f"{p.quality_grade:<6} "
            f"{p.combined_score:<8.3f} "
            f"{p.adf_pvalue:<10.6f} "
            f"{p.hedge_ratio:<8.4f} "
            f"{p.half_life:<8.1f} "
            f"{p.hurst_exponent:<8.4f} "
            f"{p.current_z_score:<8.3f}"
        )


def main() -> None:
    """CLI entry point."""
    import argparse

    # Configure structured logging
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )

    parser = argparse.ArgumentParser(
        description="NEXUS — Neural Expert Unified System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  trade      Start the full trading system
  api        Start the API server only
  backtest   Run a pair backtest
  scan       Scan for cointegrated pairs
  status     Show system status

Examples:
  nexus trade
  nexus api
  nexus backtest --pair ETH BTC --entry-z 2.0 --exit-z 0.5
  nexus scan
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Trade command
    subparsers.add_parser("trade", help="Start the full trading system")

    # API command
    subparsers.add_parser("api", help="Start the API server only")

    # Backtest command
    bt_parser = subparsers.add_parser("backtest", help="Run a pair backtest")
    bt_parser.add_argument("--pair", nargs=2, default=["ETH", "BTC"], help="Pair symbols")
    bt_parser.add_argument("--entry-z", type=float, default=2.0, help="Entry z-score threshold")
    bt_parser.add_argument("--exit-z", type=float, default=0.5, help="Exit z-score threshold")

    # Scan command
    subparsers.add_parser("scan", help="Scan for cointegrated pairs")

    # Status command
    subparsers.add_parser("status", help="Show system status")

    args = parser.parse_args()

    banner = r"""
    ╔══════════════════════════════════════════════════════════╗
    ║  _   _ _____ __  __ _   _ ____                          ║
    ║ | \ | | ____|\ \/ /| | | / ___|                         ║
    ║ |  \| |  _|   \  / | | | \___ \                         ║
    ║ | |\  | |___  /  \ | |_| |___) |                        ║
    ║ |_| \_|_____|/_/\_\ \___/|____/                         ║
    ║                                                          ║
    ║  Neural Expert Unified System v1.0.0                     ║
    ║  Delta-Neutral Stat-Arb Engine + 8-Agent AI Swarm        ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)

    if args.command == "trade":
        print("🚀 Starting NEXUS Trading Engine...\n")
        asyncio.run(run_trading())

    elif args.command == "api":
        print("🌐 Starting NEXUS API Server...\n")
        asyncio.run(run_api())

    elif args.command == "backtest":
        sym_a, sym_b = args.pair
        print(f"📊 Running backtest on {sym_a}/{sym_b}...\n")
        asyncio.run(run_backtest_cli(sym_a, sym_b, args.entry_z, args.exit_z))

    elif args.command == "scan":
        print("🔍 Scanning for cointegrated pairs...\n")
        asyncio.run(run_pair_scan())

    elif args.command == "status":
        from nexus.runtime.state import runtime_state
        snap = runtime_state.snapshot()
        print(f"System Running: {snap['system_running']}")
        print(f"Trading Paused: {snap['trading_paused']}")
        print(f"Equity: ${snap['equity_usd']:,.2f}")
        print(f"P&L Today: ${snap['pnl_usd_day']:+,.2f}")
        print(f"Regime: {snap['current_regime']}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
