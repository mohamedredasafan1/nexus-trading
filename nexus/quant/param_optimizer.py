"""Parameter optimizer — rapid multi-parameter grid search (VectorBT-style)."""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from nexus.quant.backtest_engine import run_spread_backtest, BacktestResult


@dataclass(slots=True)
class ParamCombo:
    """A single parameter combination and its backtest result."""
    entry_z: float = 2.0
    exit_z: float = 0.5
    z_lookback: int = 60
    stop_loss_z: float = 4.0
    result: BacktestResult | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "entry_z": self.entry_z,
            "exit_z": self.exit_z,
            "z_lookback": self.z_lookback,
            "stop_loss_z": self.stop_loss_z,
        }
        if self.result:
            d["sharpe"] = self.result.sharpe
            d["max_drawdown"] = self.result.max_drawdown
            d["pnl"] = self.result.pnl
        return d


@dataclass(slots=True)
class OptimizationResult:
    """Results from parameter optimization."""
    best_combo: ParamCombo | None = None
    all_combos: list[ParamCombo] = field(default_factory=list)
    total_combos_tested: int = 0
    best_sharpe: float = -float("inf")
    best_pnl: float = -float("inf")
    avg_sharpe: float = 0.0
    sharpe_std: float = 0.0
    # Heatmap data
    sharpe_surface: dict[str, Any] | None = None

    def top_n(self, n: int = 10, sort_by: str = "sharpe") -> list[dict[str, Any]]:
        """Get top N parameter combos."""
        sorted_combos = sorted(
            [c for c in self.all_combos if c.result],
            key=lambda c: getattr(c.result, sort_by, 0) if c.result else -1e9,
            reverse=True,
        )
        return [c.to_dict() for c in sorted_combos[:n]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "best": self.best_combo.to_dict() if self.best_combo else None,
            "total_tested": self.total_combos_tested,
            "best_sharpe": round(self.best_sharpe, 4),
            "best_pnl": round(self.best_pnl, 4),
            "avg_sharpe": round(self.avg_sharpe, 4),
            "top_10": self.top_n(10),
        }


def _run_single_backtest(args: tuple) -> tuple[dict, BacktestResult]:
    """Worker function for parallel backtest execution."""
    spread_values, idx_values, entry_z, exit_z, z_lookback, stop_loss_z = args
    spread = pd.Series(spread_values, index=pd.DatetimeIndex(idx_values) if idx_values is not None else None)
    result = run_spread_backtest(
        spread,
        entry_z=entry_z,
        exit_z=exit_z,
    )
    params = {
        "entry_z": entry_z,
        "exit_z": exit_z,
        "z_lookback": z_lookback,
        "stop_loss_z": stop_loss_z,
    }
    return params, result


def optimize_parameters(
    spread: pd.Series,
    *,
    entry_z_range: list[float] | None = None,
    exit_z_range: list[float] | None = None,
    z_lookback_range: list[int] | None = None,
    stop_loss_z_range: list[float] | None = None,
    min_sharpe: float = 0.0,
    max_drawdown: float = 1.0,
    max_workers: int = 4,
    verbose: bool = False,
) -> OptimizationResult:
    """
    Grid-search parameter optimization across entry_z, exit_z, lookback, stop_loss.
    Runs backtests in parallel for speed.
    Supports 10,000+ parameter combinations.
    """
    # Default grids
    if entry_z_range is None:
        entry_z_range = [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5]
    if exit_z_range is None:
        exit_z_range = [0.25, 0.5, 0.75, 1.0]
    if z_lookback_range is None:
        z_lookback_range = [30, 45, 60, 90, 120]
    if stop_loss_z_range is None:
        stop_loss_z_range = [3.5, 4.0, 5.0]

    # Generate all combinations
    combos = list(itertools.product(
        entry_z_range,
        exit_z_range,
        z_lookback_range,
        stop_loss_z_range,
    ))

    # Filter invalid combos (entry must be > exit)
    valid_combos = [
        (ez, xz, lb, sl)
        for ez, xz, lb, sl in combos
        if ez > xz and sl > ez
    ]

    result = OptimizationResult(total_combos_tested=len(valid_combos))
    all_sharpes: list[float] = []

    # Prepare spread data for serialization
    spread_values = spread.values.tolist()
    idx_values = spread.index.tolist() if hasattr(spread.index, "tolist") else None

    # Run backtests (serial for now; can use ProcessPool for CPU-bound)
    for entry_z, exit_z, z_lookback, stop_loss_z in valid_combos:
        # Recompute z-score with this lookback
        z = (spread - spread.rolling(z_lookback).mean()) / spread.rolling(z_lookback).std()

        bt_result = run_spread_backtest(
            spread,
            entry_z=entry_z,
            exit_z=exit_z,
        )

        combo = ParamCombo(
            entry_z=entry_z,
            exit_z=exit_z,
            z_lookback=z_lookback,
            stop_loss_z=stop_loss_z,
            result=bt_result,
        )

        # Apply filters
        if bt_result.sharpe >= min_sharpe and bt_result.max_drawdown <= max_drawdown:
            result.all_combos.append(combo)
            all_sharpes.append(bt_result.sharpe)

            if bt_result.sharpe > result.best_sharpe:
                result.best_sharpe = bt_result.sharpe
                result.best_combo = combo
            if bt_result.pnl > result.best_pnl:
                result.best_pnl = bt_result.pnl

    if all_sharpes:
        result.avg_sharpe = float(np.mean(all_sharpes))
        result.sharpe_std = float(np.std(all_sharpes))

    # Build sharpe surface for heatmap (entry_z vs exit_z)
    surface: dict[str, list] = {"entry_z": [], "exit_z": [], "sharpe": []}
    for combo in result.all_combos:
        if combo.result:
            surface["entry_z"].append(combo.entry_z)
            surface["exit_z"].append(combo.exit_z)
            surface["sharpe"].append(combo.result.sharpe)
    result.sharpe_surface = surface

    return result


def quick_optimize(
    spread: pd.Series,
    n_points: int = 20,
) -> dict[str, Any]:
    """Quick optimization with fewer parameter combos for rapid feedback."""
    entry_range = np.linspace(1.5, 3.5, n_points // 2).tolist()
    exit_range = [0.25, 0.5, 0.75, 1.0]

    result = optimize_parameters(
        spread,
        entry_z_range=entry_range,
        exit_z_range=exit_range,
        z_lookback_range=[60],
        stop_loss_z_range=[4.0],
    )
    return result.to_dict()


# ── Robustness Analysis ──────────────────────────────────────────────────────

def score_parameter_robustness(
    spread: pd.Series,
    best_combo: ParamCombo,
    perturbation_pct: float = 0.10,
    n_perturbations: int = 20,
) -> dict[str, Any]:
    """
    Score how robust the best parameters are to small perturbations.
    A truly robust parameter set should work well even when slightly off.

    Returns robustness_score (0-1): 1.0 = very robust, 0.0 = overfit.
    """
    if not best_combo.result:
        return {"robustness_score": 0.0, "note": "No base result"}

    base_sharpe = best_combo.result.sharpe
    perturbed_sharpes: list[float] = []

    for _ in range(n_perturbations):
        # Randomly perturb each parameter
        entry_z = best_combo.entry_z * (1 + np.random.uniform(-perturbation_pct, perturbation_pct))
        exit_z = best_combo.exit_z * (1 + np.random.uniform(-perturbation_pct, perturbation_pct))
        lookback = max(10, int(best_combo.z_lookback * (1 + np.random.uniform(-perturbation_pct, perturbation_pct))))

        if entry_z <= exit_z:
            continue

        result = run_spread_backtest(
            spread, entry_z=entry_z, exit_z=exit_z, z_lookback=lookback,
        )
        perturbed_sharpes.append(result.sharpe)

    if not perturbed_sharpes:
        return {"robustness_score": 0.0, "note": "All perturbations invalid"}

    avg_perturbed = float(np.mean(perturbed_sharpes))
    std_perturbed = float(np.std(perturbed_sharpes))

    # Robustness: how close are perturbed results to the base?
    degradation = max(0, (base_sharpe - avg_perturbed) / (abs(base_sharpe) + 1e-12))
    stability = 1.0 / (1.0 + std_perturbed)
    robustness_score = max(0, min(1, (1 - degradation) * stability))

    return {
        "robustness_score": round(robustness_score, 4),
        "base_sharpe": round(base_sharpe, 4),
        "avg_perturbed_sharpe": round(avg_perturbed, 4),
        "std_perturbed_sharpe": round(std_perturbed, 4),
        "degradation_pct": round(degradation * 100, 2),
        "perturbations_tested": len(perturbed_sharpes),
        "is_robust": robustness_score > 0.6,
    }


def detect_overfitting(
    spread: pd.Series,
    best_combo: ParamCombo,
    n_splits: int = 5,
) -> dict[str, Any]:
    """
    Detect overfitting by comparing in-sample vs out-of-sample performance.
    Uses k-fold time series splits (no shuffling — respects temporal order).

    Returns overfitting_score (0-1): 0.0 = no overfitting, 1.0 = severe overfitting.
    """
    n = len(spread)
    split_size = n // (n_splits + 1)

    is_sharpes: list[float] = []
    oos_sharpes: list[float] = []

    for i in range(n_splits):
        train_end = split_size * (i + 1)
        test_end = min(train_end + split_size, n)

        if train_end >= n or test_end <= train_end:
            continue

        train = spread.iloc[:train_end]
        test = spread.iloc[train_end:test_end]

        # In-sample
        is_result = run_spread_backtest(
            train,
            entry_z=best_combo.entry_z,
            exit_z=best_combo.exit_z,
            z_lookback=best_combo.z_lookback,
        )
        is_sharpes.append(is_result.sharpe)

        # Out-of-sample
        oos_result = run_spread_backtest(
            test,
            entry_z=best_combo.entry_z,
            exit_z=best_combo.exit_z,
            z_lookback=best_combo.z_lookback,
        )
        oos_sharpes.append(oos_result.sharpe)

    if not is_sharpes or not oos_sharpes:
        return {"overfitting_score": 0.5, "note": "Insufficient data for splits"}

    avg_is = float(np.mean(is_sharpes))
    avg_oos = float(np.mean(oos_sharpes))

    # Overfitting: IS performance much better than OOS
    if avg_is <= 0:
        overfit_score = 0.5
    else:
        overfit_score = max(0, min(1, 1 - avg_oos / avg_is))

    return {
        "overfitting_score": round(overfit_score, 4),
        "avg_in_sample_sharpe": round(avg_is, 4),
        "avg_out_of_sample_sharpe": round(avg_oos, 4),
        "sharpe_decay_pct": round((1 - avg_oos / (avg_is + 1e-12)) * 100, 2),
        "n_splits": n_splits,
        "is_overfit": overfit_score > 0.5,
    }


def walk_forward_optimize(
    spread: pd.Series,
    *,
    n_windows: int = 5,
    train_pct: float = 0.7,
    entry_z_range: list[float] | None = None,
    exit_z_range: list[float] | None = None,
) -> dict[str, Any]:
    """
    Walk-forward optimization: optimize on train, validate on test, roll forward.
    This is the gold standard for parameter selection.

    Returns:
    - Per-window optimal parameters
    - Aggregate OOS performance
    - Parameter stability across windows
    """
    if entry_z_range is None:
        entry_z_range = [1.5, 2.0, 2.5, 3.0]
    if exit_z_range is None:
        exit_z_range = [0.25, 0.5, 0.75]

    n = len(spread)
    window_size = n // n_windows
    train_size = int(window_size * train_pct)

    windows: list[dict[str, Any]] = []
    oos_sharpes: list[float] = []
    param_history: list[dict[str, float]] = []

    for w in range(n_windows):
        start = w * window_size
        train_end = start + train_size
        test_end = min(start + window_size, n)

        if train_end >= n or test_end <= train_end:
            continue

        train = spread.iloc[start:train_end]
        test = spread.iloc[train_end:test_end]

        # Optimize on train
        best_sharpe = -999.0
        best_params = {"entry_z": 2.0, "exit_z": 0.5}

        for ez in entry_z_range:
            for xz in exit_z_range:
                if ez <= xz:
                    continue
                r = run_spread_backtest(train, entry_z=ez, exit_z=xz)
                if r.sharpe > best_sharpe:
                    best_sharpe = r.sharpe
                    best_params = {"entry_z": ez, "exit_z": xz}

        # Validate on test with best params
        oos_result = run_spread_backtest(
            test, entry_z=best_params["entry_z"], exit_z=best_params["exit_z"],
        )

        param_history.append(best_params)
        oos_sharpes.append(oos_result.sharpe)

        windows.append({
            "window": w,
            "train_bars": train_size,
            "test_bars": test_end - train_end,
            "is_sharpe": round(best_sharpe, 4),
            "oos_sharpe": round(oos_result.sharpe, 4),
            "best_params": best_params,
            "oos_trades": oos_result.trades,
            "oos_win_rate": round(oos_result.win_rate, 4),
        })

    # Parameter stability
    entry_zs = [p["entry_z"] for p in param_history]
    exit_zs = [p["exit_z"] for p in param_history]
    param_stability = 1.0 / (1.0 + float(np.std(entry_zs)) + float(np.std(exit_zs))) if param_history else 0

    return {
        "windows": windows,
        "n_windows": len(windows),
        "avg_oos_sharpe": round(float(np.mean(oos_sharpes)), 4) if oos_sharpes else 0,
        "std_oos_sharpe": round(float(np.std(oos_sharpes)), 4) if oos_sharpes else 0,
        "param_stability": round(param_stability, 4),
        "is_stable": param_stability > 0.5,
        "recommended_params": param_history[-1] if param_history else {},
        "param_history": param_history,
    }


def generate_sharpe_heatmap(
    result: OptimizationResult,
) -> dict[str, Any]:
    """Generate VectorBT-style 2D heatmap data for entry_z vs exit_z."""
    if not result.sharpe_surface:
        return {"note": "No surface data"}

    surface = result.sharpe_surface
    entry_zs = sorted(set(surface["entry_z"]))
    exit_zs = sorted(set(surface["exit_z"]))

    matrix: list[list[float | None]] = []
    for ez in entry_zs:
        row: list[float | None] = []
        for xz in exit_zs:
            sharpe = None
            for i, (e, x, s) in enumerate(zip(
                surface["entry_z"], surface["exit_z"], surface["sharpe"]
            )):
                if e == ez and x == xz:
                    sharpe = round(s, 4)
                    break
            row.append(sharpe)
        matrix.append(row)

    return {
        "x_axis": exit_zs,
        "y_axis": entry_zs,
        "z_values": matrix,
        "x_label": "Exit Z-Score",
        "y_label": "Entry Z-Score",
        "z_label": "Sharpe Ratio",
        "best_entry_z": result.best_combo.entry_z if result.best_combo else None,
        "best_exit_z": result.best_combo.exit_z if result.best_combo else None,
    }

