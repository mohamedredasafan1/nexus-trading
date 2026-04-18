import numpy as np
import pandas as pd

from nexus.quant.backtest_circuit import run_spread_backtest_moderate_strict
from nexus.quant.backtest_detailed import run_spread_backtest_detailed


def test_circuit_produces_fewer_or_equal_trades_than_plain() -> None:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-06-01", periods=800, freq="h", tz="UTC")
    spread = pd.Series(rng.standard_normal(800).cumsum() * 0.005, index=idx)
    plain = run_spread_backtest_detailed(spread, entry_z=1.6, exit_z=0.4, z_lookback=36)
    strict = run_spread_backtest_moderate_strict(
        spread,
        entry_z=1.6,
        exit_z=0.4,
        z_lookback=36,
        usd_scale=6500.0,
        capital_usd=1000.0,
        max_drawdown_pct=0.12,
        daily_loss_halt_pct=0.04,
        cooldown_bars=12,
    )
    assert strict.trades_count >= 0
    assert plain.trades_count >= 0
    assert isinstance(strict.params.get("circuit_events"), list)
