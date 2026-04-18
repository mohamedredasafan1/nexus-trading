import numpy as np
import pandas as pd

from nexus.reports.paper_session import _tune_moderate_on_train


def test_tune_moderate_finds_params_on_synthetic() -> None:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2023-01-01", periods=500, freq="h", tz="UTC")
    t = np.arange(500, dtype=float)
    spread = pd.Series(np.sin(t / 15.0) * 0.12 + rng.normal(0, 0.003, 500), index=idx)
    got = _tune_moderate_on_train(spread, min_trades=3, max_dd_cap=0.55)
    assert got is not None
    ez, xz, lb, res = got
    assert 1.4 < ez < 2.2
    assert 0.2 < xz < ez
    assert lb >= 12
    assert res.trades_count >= 3
