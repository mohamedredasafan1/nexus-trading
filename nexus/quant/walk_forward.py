"""Walk-forward optimization — Qlib-style lookahead-protected parameter search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from nexus.quant.backtest_engine import run_spread_backtest
from nexus.quant.backtest_detailed import run_spread_backtest_detailed, DetailedBacktestResult


@dataclass(slots=True)
class WalkForwardFold:
    """Results from a single walk-forward fold."""
    fold_index: int = 0
    train_start: int = 0
    train_end: int = 0
    test_start: int = 0
    test_end: int = 0
    train_start_date: str = ""
    train_end_date: str = ""
    test_start_date: str = ""
    test_end_date: str = ""
    # Best params from training
    best_entry_z: float = 2.0
    best_exit_z: float = 0.5
    best_z_lookback: int = 60
    train_sharpe: float = 0.0
    train_pnl: float = 0.0
    train_max_dd: float = 0.0
    # Out-of-sample test results
    test_sharpe: float = 0.0
    test_pnl: float = 0.0
    test_max_dd: float = 0.0
    test_trades: int = 0
    test_win_rate: float = 0.0
    # Overfit indicator
    sharpe_degradation_pct: float = 0.0   # how much worse OOS vs IS

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass(slots=True)
class WalkForwardResult:
    """Combined results from walk-forward optimization."""
    folds: list[WalkForwardFold] = field(default_factory=list)
    # Aggregate OOS metrics
    oos_sharpe: float = 0.0
    oos_pnl: float = 0.0
    oos_max_dd: float = 0.0
    oos_win_rate: float = 0.0
    oos_trades: int = 0
    # IS metrics for comparison
    is_sharpe_avg: float = 0.0
    is_pnl_avg: float = 0.0
    # Overfit analysis
    avg_sharpe_degradation: float = 0.0
    pct_folds_profitable: float = 0.0
    pct_folds_positive_sharpe: float = 0.0
    # Recommended params
    recommended_entry_z: float = 2.0
    recommended_exit_z: float = 0.5
    recommended_lookback: int = 60
    # Equity curve from OOS periods concatenated
    oos_equity: pd.Series | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "n_folds": len(self.folds),
            "oos_sharpe": round(self.oos_sharpe, 4),
            "oos_pnl": round(self.oos_pnl, 4),
            "oos_max_dd": round(self.oos_max_dd, 4),
            "oos_win_rate": round(self.oos_win_rate, 3),
            "oos_trades": self.oos_trades,
            "is_sharpe_avg": round(self.is_sharpe_avg, 4),
            "avg_sharpe_degradation": round(self.avg_sharpe_degradation, 2),
            "pct_folds_profitable": round(self.pct_folds_profitable, 1),
            "pct_folds_positive_sharpe": round(self.pct_folds_positive_sharpe, 1),
            "recommended_entry_z": self.recommended_entry_z,
            "recommended_exit_z": self.recommended_exit_z,
            "recommended_lookback": self.recommended_lookback,
            "folds": [f.to_dict() for f in self.folds],
        }
        return d


def walk_forward_optimize(
    spread: pd.Series,
    *,
    train_window: int = 500,
    test_window: int = 100,
    step: int | None = None,
    entry_z_grid: list[float] | None = None,
    exit_z_grid: list[float] | None = None,
    lookback_grid: list[int] | None = None,
    min_train_sharpe: float = -float("inf"),
    verbose: bool = False,
) -> WalkForwardResult:
    """
    Walk-forward optimization with lookahead bias protection.

    For each fold:
    1. Train: find best (entry_z, exit_z, lookback) on training window
    2. Test: apply those params on out-of-sample test window
    3. Walk forward by step size

    This prevents curve-fitting: no future data leaks into parameter selection.
    """
    if entry_z_grid is None:
        entry_z_grid = [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5]
    if exit_z_grid is None:
        exit_z_grid = [0.25, 0.5, 0.75, 1.0]
    if lookback_grid is None:
        lookback_grid = [30, 45, 60, 90]
    if step is None:
        step = test_window

    n = len(spread)
    folds: list[WalkForwardFold] = []
    oos_pnl_steps_all: list[float] = []
    oos_trades_all: list[dict] = []
    fold_idx = 0

    i = 0
    while i + train_window + test_window <= n:
        train_spread = spread.iloc[i:i + train_window]
        test_spread = spread.iloc[i + train_window:i + train_window + test_window]

        # --- Training: grid search for best parameters ---
        best_sharpe = -float("inf")
        best_ez = entry_z_grid[0]
        best_xz = exit_z_grid[0]
        best_lb = lookback_grid[0]
        best_train_result: BacktestResult | None = None

        for lb in lookback_grid:
            for ez in entry_z_grid:
                for xz in exit_z_grid:
                    if ez <= xz:
                        continue
                    try:
                        res = run_spread_backtest(train_spread, entry_z=ez, exit_z=xz)
                        if res.sharpe > best_sharpe:
                            best_sharpe = res.sharpe
                            best_ez = ez
                            best_xz = xz
                            best_lb = lb
                            best_train_result = res
                    except Exception:
                        continue

        if best_train_result is None or best_sharpe < min_train_sharpe:
            i += step
            fold_idx += 1
            continue

        # --- Testing: apply best params on OOS data ---
        try:
            test_result = run_spread_backtest_detailed(
                test_spread,
                entry_z=best_ez,
                exit_z=best_xz,
                z_lookback=best_lb,
            )
            test_sharpe = test_result.sharpe
            test_pnl = test_result.total_pnl
            test_dd = test_result.max_drawdown
            test_trades_n = test_result.trades_count
            test_wr = test_result.win_rate

            # Collect OOS equity
            oos_pnl_steps_all.extend(test_result.pnl_steps.tolist())
            oos_trades_all.extend(test_result.trades)
        except Exception:
            test_sharpe = 0.0
            test_pnl = 0.0
            test_dd = 0.0
            test_trades_n = 0
            test_wr = 0.0

        # Sharpe degradation
        degradation = 0.0
        if best_sharpe > 1e-6:
            degradation = (1 - test_sharpe / best_sharpe) * 100

        # Dates
        def _date_str(idx: int) -> str:
            try:
                return str(spread.index[idx])
            except Exception:
                return str(idx)

        fold = WalkForwardFold(
            fold_index=fold_idx,
            train_start=i,
            train_end=i + train_window,
            test_start=i + train_window,
            test_end=i + train_window + test_window,
            train_start_date=_date_str(i),
            train_end_date=_date_str(i + train_window - 1),
            test_start_date=_date_str(i + train_window),
            test_end_date=_date_str(min(i + train_window + test_window - 1, n - 1)),
            best_entry_z=best_ez,
            best_exit_z=best_xz,
            best_z_lookback=best_lb,
            train_sharpe=best_sharpe,
            train_pnl=best_train_result.pnl,
            train_max_dd=best_train_result.max_drawdown,
            test_sharpe=test_sharpe,
            test_pnl=test_pnl,
            test_max_dd=test_dd,
            test_trades=test_trades_n,
            test_win_rate=test_wr,
            sharpe_degradation_pct=degradation,
        )
        folds.append(fold)

        i += step
        fold_idx += 1

    if not folds:
        return WalkForwardResult()

    # --- Aggregate OOS metrics ---
    oos_sharpes = [f.test_sharpe for f in folds]
    oos_pnls = [f.test_pnl for f in folds]
    oos_dds = [f.test_max_dd for f in folds]
    is_sharpes = [f.train_sharpe for f in folds]

    # Combined OOS equity curve
    oos_equity = None
    if oos_pnl_steps_all:
        oos_equity = pd.Series(np.cumsum(oos_pnl_steps_all))

    # Aggregate Sharpe from concatenated OOS returns
    if oos_pnl_steps_all:
        oos_arr = np.array(oos_pnl_steps_all, dtype=float)
        non_zero = oos_arr[oos_arr != 0]
        aggregate_sharpe = float(np.sqrt(252) * np.mean(non_zero) / (np.std(non_zero) + 1e-12)) if len(non_zero) > 1 else 0.0
    else:
        aggregate_sharpe = 0.0

    # Most common best parameters → recommended
    from collections import Counter
    ez_counts = Counter(f.best_entry_z for f in folds)
    xz_counts = Counter(f.best_exit_z for f in folds)
    lb_counts = Counter(f.best_z_lookback for f in folds)

    rec_ez = ez_counts.most_common(1)[0][0] if ez_counts else 2.0
    rec_xz = xz_counts.most_common(1)[0][0] if xz_counts else 0.5
    rec_lb = lb_counts.most_common(1)[0][0] if lb_counts else 60

    total_oos_trades = sum(f.test_trades for f in folds)
    total_oos_wr_sum = sum(f.test_win_rate * f.test_trades for f in folds if f.test_trades > 0)
    avg_oos_wr = total_oos_wr_sum / max(total_oos_trades, 1)

    return WalkForwardResult(
        folds=folds,
        oos_sharpe=aggregate_sharpe,
        oos_pnl=sum(oos_pnls),
        oos_max_dd=max(oos_dds) if oos_dds else 0.0,
        oos_win_rate=avg_oos_wr,
        oos_trades=total_oos_trades,
        is_sharpe_avg=float(np.mean(is_sharpes)),
        is_pnl_avg=float(np.mean([f.train_pnl for f in folds])),
        avg_sharpe_degradation=float(np.mean([f.sharpe_degradation_pct for f in folds])),
        pct_folds_profitable=float(np.mean([f.test_pnl > 0 for f in folds]) * 100),
        pct_folds_positive_sharpe=float(np.mean([f.test_sharpe > 0 for f in folds]) * 100),
        recommended_entry_z=rec_ez,
        recommended_exit_z=rec_xz,
        recommended_lookback=rec_lb,
        oos_equity=oos_equity,
    )
