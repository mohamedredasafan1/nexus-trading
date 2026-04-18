import numpy as np
import pandas as pd

from nexus.quant.backtest_detailed import run_spread_backtest_detailed


def test_detailed_backtest_runs_and_has_equity() -> None:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    spread = pd.Series(rng.standard_normal(400).cumsum() * 0.01, index=idx)
    res = run_spread_backtest_detailed(spread, entry_z=1.8, exit_z=0.4, z_lookback=40)
    assert len(res.equity_curve) == len(spread)
    assert res.trades_count >= 0
    assert isinstance(res.trades, list)
