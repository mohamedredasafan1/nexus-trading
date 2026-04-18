import numpy as np
import pandas as pd

from nexus.quant.backtest_detailed import run_spread_backtest_detailed
from nexus.reports.paper_session import _opportunity_events


def test_opportunity_events_lists_bars_past_entry_z() -> None:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    spread = pd.Series(rng.standard_normal(200).cumsum() * 0.008, index=idx)
    res = run_spread_backtest_detailed(spread, entry_z=1.25, exit_z=0.4, z_lookback=30)
    op = _opportunity_events(spread, res.z_score, res.position, 1.25)
    assert isinstance(op, list)
    for row in op:
        assert abs(row["z"]) >= 1.25 - 1e-9
        assert row["type"] in ("eligible_entry", "signal_while_positioned")
        assert "position_prev_bar" in row
