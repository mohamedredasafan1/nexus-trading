"""Combinatorial Purged Cross-Validation (CPCV).

Implements the CPCV method from Marcos Lopez de Prado's
'Advances in Financial Machine Learning' (2018), Ch. 12.

Key idea: instead of testing a single train/test split (walk-forward),
test ALL combinatorial path-dependent splits with purging (remove
samples near test boundaries to prevent leakage) and embargo
(block samples after test set to prevent look-ahead).

This gives a distribution of out-of-sample performance paths,
making it much harder for a strategy to pass by luck.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from nexus.quant.backtest_engine import run_spread_backtest, BacktestResult


@dataclass(slots=True)
class CPCVResult:
    """Results from Combinatorial Purged Cross-Validation."""
    n_groups: int = 0
    n_test_groups: int = 0
    n_paths: int = 0
    n_paths_tested: int = 0
    # Per-path OOS Sharpe distribution
    path_sharpes: list[float] = field(default_factory=list)
    path_pnls: list[float] = field(default_factory=list)
    path_max_dds: list[float] = field(default_factory=list)
    # Aggregate
    oos_sharpe_mean: float = 0.0
    oos_sharpe_std: float = 0.0
    oos_sharpe_median: float = 0.0
    oos_sharpe_p5: float = 0.0
    oos_sharpe_p95: float = 0.0
    oos_pnl_mean: float = 0.0
    oos_max_dd_mean: float = 0.0
    oos_max_dd_p95: float = 0.0
    pct_positive_sharpe: float = 0.0
    pct_profitable: float = 0.0
    # Deflated Sharpe Ratio (probability the Sharpe is real)
    deflated_sharpe_pvalue: float = 1.0
    is_significant: bool = False
    # Backtest params used
    entry_z: float = 2.0
    exit_z: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_groups": self.n_groups,
            "n_test_groups": self.n_test_groups,
            "n_paths": self.n_paths,
            "n_paths_tested": self.n_paths_tested,
            "oos_sharpe_mean": round(self.oos_sharpe_mean, 4),
            "oos_sharpe_std": round(self.oos_sharpe_std, 4),
            "oos_sharpe_median": round(self.oos_sharpe_median, 4),
            "oos_sharpe_p5": round(self.oos_sharpe_p5, 4),
            "oos_sharpe_p95": round(self.oos_sharpe_p95, 4),
            "oos_pnl_mean": round(self.oos_pnl_mean, 6),
            "oos_max_dd_mean": round(self.oos_max_dd_mean, 4),
            "oos_max_dd_p95": round(self.oos_max_dd_p95, 4),
            "pct_positive_sharpe": round(self.pct_positive_sharpe, 1),
            "pct_profitable": round(self.pct_profitable, 1),
            "deflated_sharpe_pvalue": round(self.deflated_sharpe_pvalue, 4),
            "is_significant": self.is_significant,
        }


def _purge_embargo(
    n: int,
    test_indices: set[int],
    purge_bars: int,
    embargo_bars: int,
) -> set[int]:
    """Return indices to exclude from training (purge zone + embargo zone)."""
    excluded = set(test_indices)
    for idx in test_indices:
        for p in range(1, purge_bars + 1):
            if idx - p >= 0:
                excluded.add(idx - p)
            if idx + p < n:
                excluded.add(idx + p)
    test_max = max(test_indices)
    for e in range(1, embargo_bars + 1):
        if test_max + e < n:
            excluded.add(test_max + e)
    return excluded


def _deflated_sharpe_ratio(
    observed_sharpe: float,
    sharpe_distribution: list[float],
    n_observations: int,
) -> float:
    """Compute the Deflated Sharpe Ratio p-value (de Prado 2018).

    Tests H0: the observed Sharpe is no better than the median
    of the distribution of Sharpes from all tested paths.
    Lower p-value = more likely the Sharpe is real.
    """
    if not sharpe_distribution or n_observations < 2:
        return 1.0

    from scipy import stats

    sharpes = np.array(sharpe_distribution, dtype=float)
    sr0 = float(np.median(sharpes))

    skew = float(stats.skew(sharpes)) if len(sharpes) > 2 else 0.0
    kurt = float(stats.kurtosis(sharpes, fisher=True)) if len(sharpes) > 3 else 0.0

    se = np.sqrt(
        (1.0 - skew * observed_sharpe + (kurt - 1) / 4.0 * observed_sharpe**2)
        / (n_observations - 1)
    )

    if se < 1e-12:
        return 0.0 if observed_sharpe > sr0 else 1.0

    z_stat = (observed_sharpe - sr0) / se
    p_value = 1.0 - float(stats.norm.cdf(z_stat))
    return p_value


def cpcv_backtest(
    spread: pd.Series,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_bars: int = 10,
    embargo_bars: int = 5,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    z_lookback: int = 60,
    max_paths: int = 100,
) -> CPCVResult:
    """Run Combinatorial Purged Cross-Validation on a spread series.

    Splits data into `n_groups` contiguous groups. For each combination
    of `n_test_groups` groups used as test set:
      1. Purge: remove bars near test boundaries to prevent leakage
      2. Embargo: block bars after test set
      3. Train on remaining, find best params
      4. Test on held-out groups

    This creates C(n_groups, n_test_groups) test paths, each covering
    n_test_groups/n_groups fraction of the data.

    Args:
        spread: Spread time series
        n_groups: Number of contiguous groups to split data into
        n_test_groups: Number of groups to hold out for testing per path
        purge_bars: Bars to purge around test boundary
        embargo_bars: Bars to embargo after test set
        entry_z: Z-score entry threshold (or grid search)
        exit_z: Z-score exit threshold
        z_lookback: Lookback window for z-score
        max_paths: Cap on number of combinatorial paths to test
    """
    n = len(spread)
    group_size = n // n_groups
    if group_size < z_lookback + 20:
        return CPCVResult(n_groups=n_groups, n_test_groups=n_test_groups)

    group_boundaries = [(i * group_size, min((i + 1) * group_size, n))
                        for i in range(n_groups)]

    all_combos = list(combinations(range(n_groups), n_test_groups))
    total_paths = len(all_combos)

    if total_paths > max_paths:
        rng = np.random.default_rng(42)
        selected_indices = rng.choice(total_paths, size=max_paths, replace=False)
        all_combos = [all_combos[i] for i in sorted(selected_indices)]

    path_sharpes: list[float] = []
    path_pnls: list[float] = []
    path_max_dds: list[float] = []

    entry_z_grid = [1.5, 2.0, 2.5, 3.0]
    exit_z_grid = [0.25, 0.5, 0.75]

    for combo in all_combos:
        test_indices: set[int] = set()
        for g in combo:
            start, end = group_boundaries[g]
            test_indices.update(range(start, end))

        excluded = _purge_embargo(n, test_indices, purge_bars, embargo_bars)
        train_indices = sorted(set(range(n)) - excluded)

        if len(train_indices) < z_lookback + 50:
            continue

        train_spread = spread.iloc[train_indices]

        # Grid search on training data
        best_sharpe = -float("inf")
        best_ez = entry_z
        best_xz = exit_z

        for ez in entry_z_grid:
            for xz in exit_z_grid:
                if ez <= xz:
                    continue
                try:
                    res = run_spread_backtest(
                        train_spread, entry_z=ez, exit_z=xz,
                        z_lookback=z_lookback,
                    )
                    if res.sharpe > best_sharpe:
                        best_sharpe = res.sharpe
                        best_ez = ez
                        best_xz = xz
                except Exception:
                    continue

        # Test on held-out groups
        test_spread = spread.iloc[sorted(test_indices)]
        try:
            test_res = run_spread_backtest(
                test_spread, entry_z=best_ez, exit_z=best_xz,
                z_lookback=z_lookback,
            )
            path_sharpes.append(test_res.sharpe)
            path_pnls.append(test_res.pnl)
            path_max_dds.append(test_res.max_drawdown)
        except Exception:
            path_sharpes.append(0.0)
            path_pnls.append(0.0)
            path_max_dds.append(0.0)

    if not path_sharpes:
        return CPCVResult(n_groups=n_groups, n_test_groups=n_test_groups)

    s_arr = np.array(path_sharpes)
    p_arr = np.array(path_pnls)
    d_arr = np.array(path_max_dds)

    observed_sharpe = float(np.mean(s_arr))
    dsr_pvalue = _deflated_sharpe_ratio(observed_sharpe, path_sharpes, n)

    return CPCVResult(
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        n_paths=total_paths,
        n_paths_tested=len(path_sharpes),
        path_sharpes=path_sharpes,
        path_pnls=path_pnls,
        path_max_dds=path_max_dds,
        oos_sharpe_mean=observed_sharpe,
        oos_sharpe_std=float(np.std(s_arr)),
        oos_sharpe_median=float(np.median(s_arr)),
        oos_sharpe_p5=float(np.percentile(s_arr, 5)),
        oos_sharpe_p95=float(np.percentile(s_arr, 95)),
        oos_pnl_mean=float(np.mean(p_arr)),
        oos_max_dd_mean=float(np.mean(d_arr)),
        oos_max_dd_p95=float(np.percentile(d_arr, 95)),
        pct_positive_sharpe=float(np.mean(s_arr > 0) * 100),
        pct_profitable=float(np.mean(p_arr > 0) * 100),
        deflated_sharpe_pvalue=dsr_pvalue,
        is_significant=dsr_pvalue < 0.05,
        entry_z=entry_z,
        exit_z=exit_z,
    )
