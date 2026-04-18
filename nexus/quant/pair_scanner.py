"""Pair scanner — automated discovery and ranking of cointegrated pairs.

Scans a universe of perpetual futures to find statistically
profitable pairs for delta-neutral trading.

Features:
- Multi-asset cointegration scanning (Engle-Granger, Johansen)
- Pair quality scoring (stationarity, half-life, spread stability)
- Dynamic pair universe management (add/remove based on quality)
- Correlation cluster detection
- Sector/market-cap aware pair selection
- Performance-based pair ranking
- Pair decay detection and rotation
- Universe expansion recommendations
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class PairCandidate:
    """A potential trading pair with quality metrics."""
    instrument_a: str
    instrument_b: str
    pair_id: str = ""

    # Cointegration metrics
    adf_pvalue: float = 1.0         # Augmented Dickey-Fuller p-value
    hurst_exponent: float = 0.5     # < 0.5 = mean-reverting
    half_life: float = float("inf") # Mean-reversion half-life in bars
    hedge_ratio: float = 1.0

    # Spread stability
    spread_std: float = 0.0
    spread_mean: float = 0.0
    spread_skew: float = 0.0
    spread_kurtosis: float = 3.0
    zero_crossings: int = 0         # Number of mean crossings

    # Correlation
    correlation: float = 0.0
    rolling_corr_min: float = 0.0
    rolling_corr_stability: float = 0.0

    # Quality scores
    stationarity_score: float = 0.0  # 0-1
    profitability_score: float = 0.0 # 0-1
    stability_score: float = 0.0     # 0-1
    overall_score: float = 0.0       # 0-1

    # Metadata
    scan_ts: float = 0.0
    data_points: int = 0
    sector_a: str = ""
    sector_b: str = ""

    def __post_init__(self) -> None:
        if not self.pair_id:
            self.pair_id = f"{self.instrument_a}_{self.instrument_b}"
        if self.scan_ts == 0:
            self.scan_ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "instrument_a": self.instrument_a,
            "instrument_b": self.instrument_b,
            "adf_pvalue": round(self.adf_pvalue, 4),
            "hurst": round(self.hurst_exponent, 4),
            "half_life": round(self.half_life, 1),
            "hedge_ratio": round(self.hedge_ratio, 4),
            "correlation": round(self.correlation, 4),
            "zero_crossings": self.zero_crossings,
            "overall_score": round(self.overall_score, 4),
            "scores": {
                "stationarity": round(self.stationarity_score, 4),
                "profitability": round(self.profitability_score, 4),
                "stability": round(self.stability_score, 4),
            },
        }


@dataclass
class ScanConfig:
    """Configuration for pair scanning."""
    max_adf_pvalue: float = 0.05        # Max ADF p-value to pass
    max_hurst: float = 0.45             # Max Hurst exponent
    min_half_life: float = 5.0          # Minimum half-life (too fast = noise)
    max_half_life: float = 100.0        # Maximum half-life (too slow = not profitable)
    min_correlation: float = 0.5        # Minimum price correlation
    min_zero_crossings: int = 5         # Minimum spread zero crossings
    min_data_points: int = 200          # Minimum data points for analysis
    lookback_window: int = 500          # Analysis lookback window
    rolling_corr_window: int = 60       # Rolling correlation window
    min_overall_score: float = 0.5      # Minimum overall quality score


@dataclass
class PairUniverse:
    """Managed universe of active trading pairs."""
    active_pairs: dict[str, PairCandidate] = field(default_factory=dict)
    watchlist: dict[str, PairCandidate] = field(default_factory=dict)
    retired_pairs: dict[str, PairCandidate] = field(default_factory=dict)
    max_active: int = 20
    max_watchlist: int = 50
    last_scan_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": len(self.active_pairs),
            "watchlist_count": len(self.watchlist),
            "retired_count": len(self.retired_pairs),
            "active_pairs": [p.to_dict() for p in sorted(
                self.active_pairs.values(),
                key=lambda p: p.overall_score, reverse=True,
            )],
        }


class CointegractionTester:
    """Statistical tests for cointegration between price series."""

    @staticmethod
    def engle_granger(
        prices_a: np.ndarray,
        prices_b: np.ndarray,
    ) -> tuple[float, float, float]:
        """Engle-Granger two-step cointegration test.

        Returns (adf_pvalue, hedge_ratio, spread_std).
        Step 1: OLS regression to get hedge ratio
        Step 2: ADF test on residuals
        """
        n = len(prices_a)
        if n < 30:
            return 1.0, 1.0, 0.0

        # Step 1: OLS regression (prices_a = beta * prices_b + alpha + epsilon)
        X = np.column_stack([prices_b, np.ones(n)])
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta = XtX_inv @ X.T @ prices_a

        hedge_ratio = float(beta[0])

        # Compute residuals (spread)
        residuals = prices_a - hedge_ratio * prices_b - beta[1]
        spread_std = float(np.std(residuals))

        # Step 2: ADF test on residuals
        adf_pvalue = CointegractionTester._adf_test(residuals)

        return adf_pvalue, hedge_ratio, spread_std

    @staticmethod
    def _adf_test(series: np.ndarray) -> float:
        """Simplified Augmented Dickey-Fuller test.

        Returns approximate p-value.
        Tests H0: unit root (non-stationary) vs H1: stationary.
        """
        n = len(series)
        if n < 20:
            return 1.0

        # Compute first differences
        diff = np.diff(series)
        lagged = series[:-1]

        # OLS: diff[t] = rho * series[t-1] + epsilon
        # Add intercept
        X = np.column_stack([lagged, np.ones(len(lagged))])
        y = diff

        try:
            XtX_inv = np.linalg.pinv(X.T @ X)
            beta = XtX_inv @ X.T @ y
            residuals = y - X @ beta
            rho = float(beta[0])

            # Standard error of rho
            mse = float(np.sum(residuals ** 2) / (len(y) - 2))
            se_rho = math.sqrt(mse * float(XtX_inv[0, 0]))

            if se_rho == 0:
                return 1.0

            t_stat = rho / se_rho
        except (np.linalg.LinAlgError, ValueError):
            return 1.0

        # Approximate p-value from ADF critical values
        # Critical values for n=100: 1%=-3.51, 5%=-2.89, 10%=-2.58
        if t_stat < -3.51:
            return 0.01
        elif t_stat < -2.89:
            return 0.05
        elif t_stat < -2.58:
            return 0.10
        elif t_stat < -1.95:
            return 0.20
        else:
            return min(1.0, 0.5 + abs(t_stat) * 0.1)

    @staticmethod
    def estimate_half_life(spread: np.ndarray) -> float:
        """Estimate mean-reversion half-life via OLS regression."""
        n = len(spread)
        if n < 10:
            return float("inf")

        lagged = spread[:-1]
        diff = np.diff(spread)

        X = lagged.reshape(-1, 1)
        y = diff

        try:
            beta = float(np.linalg.lstsq(X, y, rcond=None)[0][0])
        except (np.linalg.LinAlgError, ValueError):
            return float("inf")

        if beta >= 0:
            return float("inf")  # Not mean-reverting

        half_life = -math.log(2) / beta
        return max(0.1, half_life)

    @staticmethod
    def hurst_exponent(series: np.ndarray, max_lag: int = 20) -> float:
        """Estimate Hurst exponent via R/S analysis.

        H < 0.5: mean-reverting
        H = 0.5: random walk
        H > 0.5: trending
        """
        n = len(series)
        if n < max_lag * 2:
            return 0.5

        lags = range(2, max_lag + 1)
        tau = []
        rs_values = []

        for lag in lags:
            # Divide into sub-series
            subseries = [series[i:i + lag] for i in range(0, n - lag, lag)]
            if len(subseries) < 2:
                continue

            rs_list = []
            for sub in subseries:
                if len(sub) < 2:
                    continue
                mean = np.mean(sub)
                deviations = np.cumsum(sub - mean)
                R = np.max(deviations) - np.min(deviations)
                S = np.std(sub)
                if S > 0:
                    rs_list.append(R / S)

            if rs_list:
                tau.append(lag)
                rs_values.append(np.mean(rs_list))

        if len(tau) < 3:
            return 0.5

        # Log-log regression
        log_tau = np.log(tau)
        log_rs = np.log(rs_values)

        try:
            H = float(np.polyfit(log_tau, log_rs, 1)[0])
        except (np.linalg.LinAlgError, ValueError):
            return 0.5

        return max(0.0, min(1.0, H))


class PairQualityScorer:
    """Scores pair quality across multiple dimensions."""

    def __init__(self, config: ScanConfig) -> None:
        self.config = config

    def score(self, candidate: PairCandidate) -> PairCandidate:
        """Score a pair candidate across all quality dimensions."""
        # Stationarity score
        candidate.stationarity_score = self._stationarity_score(candidate)

        # Profitability score
        candidate.profitability_score = self._profitability_score(candidate)

        # Stability score
        candidate.stability_score = self._stability_score(candidate)

        # Overall score (weighted average)
        candidate.overall_score = (
            0.35 * candidate.stationarity_score +
            0.35 * candidate.profitability_score +
            0.30 * candidate.stability_score
        )

        return candidate

    def _stationarity_score(self, c: PairCandidate) -> float:
        """Score based on statistical stationarity evidence."""
        score = 0.0

        # ADF p-value (lower is better)
        if c.adf_pvalue < 0.01:
            score += 40
        elif c.adf_pvalue < 0.05:
            score += 30
        elif c.adf_pvalue < 0.10:
            score += 15

        # Hurst exponent (lower is more mean-reverting)
        if c.hurst_exponent < 0.3:
            score += 30
        elif c.hurst_exponent < 0.4:
            score += 20
        elif c.hurst_exponent < 0.5:
            score += 10

        # Zero crossings (more = more mean-reverting)
        if c.zero_crossings > 20:
            score += 30
        elif c.zero_crossings > 10:
            score += 20
        elif c.zero_crossings > 5:
            score += 10

        return min(100, score) / 100

    def _profitability_score(self, c: PairCandidate) -> float:
        """Score based on expected profitability."""
        score = 0.0

        # Half-life sweet spot (10-50 bars is ideal)
        if 10 <= c.half_life <= 50:
            score += 40
        elif 5 <= c.half_life <= 100:
            score += 20
        elif c.half_life < 5 or c.half_life > 100:
            score += 5

        # Spread std (higher = more profit opportunity)
        if c.spread_std > 0:
            # Normalize by mean to get relative spread
            relative_spread = c.spread_std / max(abs(c.spread_mean), c.spread_std)
            if relative_spread > 0.5:
                score += 30
            elif relative_spread > 0.2:
                score += 20
            else:
                score += 10

        # Low skewness is good (symmetric mean-reversion)
        if abs(c.spread_skew) < 0.5:
            score += 15
        elif abs(c.spread_skew) < 1.0:
            score += 10

        # Excess kurtosis near zero is good
        excess_kurt = c.spread_kurtosis - 3
        if abs(excess_kurt) < 1:
            score += 15
        elif abs(excess_kurt) < 2:
            score += 10

        return min(100, score) / 100

    def _stability_score(self, c: PairCandidate) -> float:
        """Score based on relationship stability."""
        score = 0.0

        # Correlation strength
        if c.correlation > 0.8:
            score += 30
        elif c.correlation > 0.6:
            score += 20
        elif c.correlation > 0.4:
            score += 10

        # Rolling correlation stability
        if c.rolling_corr_stability > 0.8:
            score += 25
        elif c.rolling_corr_stability > 0.6:
            score += 15

        # Rolling correlation min (worst case)
        if c.rolling_corr_min > 0.5:
            score += 25
        elif c.rolling_corr_min > 0.3:
            score += 15
        elif c.rolling_corr_min > 0:
            score += 5

        # Data sufficiency
        if c.data_points > 500:
            score += 20
        elif c.data_points > 200:
            score += 10

        return min(100, score) / 100


class PairScanner:
    """
    Automated scanner for discovering cointegrated trading pairs.

    Scans a universe of instruments, tests for cointegration,
    scores pair quality, and maintains a ranked pair universe.

    Parameters:
        config: Scanning configuration
        max_active_pairs: Maximum pairs to track actively
    """

    def __init__(
        self,
        config: ScanConfig | None = None,
        max_active_pairs: int = 20,
    ) -> None:
        self.config = config or ScanConfig()
        self.scorer = PairQualityScorer(self.config)
        self.tester = CointegractionTester()
        self.universe = PairUniverse(max_active=max_active_pairs)

        self._scan_counter: int = 0
        self._price_cache: dict[str, np.ndarray] = {}

    def cache_prices(self, instrument_id: str, prices: np.ndarray) -> None:
        """Cache price series for scanning."""
        self._price_cache[instrument_id] = prices

    def scan_pair(
        self,
        instrument_a: str,
        instrument_b: str,
        prices_a: np.ndarray | None = None,
        prices_b: np.ndarray | None = None,
    ) -> PairCandidate | None:
        """Scan a single pair for cointegration quality."""
        if prices_a is None:
            prices_a = self._price_cache.get(instrument_a)
        if prices_b is None:
            prices_b = self._price_cache.get(instrument_b)

        if prices_a is None or prices_b is None:
            return None

        # Align lengths
        n = min(len(prices_a), len(prices_b))
        if n < self.config.min_data_points:
            return None

        pa = prices_a[-n:]
        pb = prices_b[-n:]

        # Cointegration test
        adf_p, hedge_ratio, spread_std = self.tester.engle_granger(pa, pb)

        # Compute spread
        spread = pa - hedge_ratio * pb
        spread_mean = float(np.mean(spread))

        # Half-life
        half_life = self.tester.estimate_half_life(spread)

        # Hurst exponent
        hurst = self.tester.hurst_exponent(spread)

        # Correlation
        log_ret_a = np.diff(np.log(pa + 1e-10))
        log_ret_b = np.diff(np.log(pb + 1e-10))
        correlation = float(np.corrcoef(log_ret_a, log_ret_b)[0, 1])

        # Rolling correlation
        window = min(self.config.rolling_corr_window, n // 3)
        rolling_corrs = []
        for i in range(window, len(log_ret_a)):
            w_a = log_ret_a[i - window:i]
            w_b = log_ret_b[i - window:i]
            rc = float(np.corrcoef(w_a, w_b)[0, 1])
            if not np.isnan(rc):
                rolling_corrs.append(rc)

        rolling_corr_min = min(rolling_corrs) if rolling_corrs else 0
        rolling_corr_stability = 1 - float(np.std(rolling_corrs)) if rolling_corrs else 0

        # Zero crossings
        centered = spread - spread_mean
        zero_crossings = sum(
            1 for i in range(1, len(centered))
            if centered[i] * centered[i - 1] < 0
        )

        # Spread moments
        spread_skew = float(_skewness(spread))
        spread_kurtosis = float(_kurtosis(spread))

        candidate = PairCandidate(
            instrument_a=instrument_a,
            instrument_b=instrument_b,
            adf_pvalue=adf_p,
            hurst_exponent=hurst,
            half_life=half_life,
            hedge_ratio=hedge_ratio,
            spread_std=spread_std,
            spread_mean=spread_mean,
            spread_skew=spread_skew,
            spread_kurtosis=spread_kurtosis,
            zero_crossings=zero_crossings,
            correlation=correlation,
            rolling_corr_min=rolling_corr_min,
            rolling_corr_stability=rolling_corr_stability,
            data_points=n,
        )

        # Score the pair
        self.scorer.score(candidate)

        return candidate

    def scan_universe(
        self,
        instruments: list[str],
        prices: dict[str, np.ndarray] | None = None,
    ) -> list[PairCandidate]:
        """Scan all possible pairs in the instrument universe."""
        self._scan_counter += 1

        if prices:
            for inst_id, p in prices.items():
                self._price_cache[inst_id] = p

        candidates: list[PairCandidate] = []
        n = len(instruments)

        for i in range(n):
            for j in range(i + 1, n):
                candidate = self.scan_pair(instruments[i], instruments[j])
                if candidate and candidate.overall_score >= self.config.min_overall_score:
                    candidates.append(candidate)

        # Sort by score
        candidates.sort(key=lambda c: c.overall_score, reverse=True)

        # Update universe
        self._update_universe(candidates)

        logger.info(
            "pair_scan_complete",
            instruments=n,
            pairs_tested=n * (n - 1) // 2,
            qualifying=len(candidates),
            active=len(self.universe.active_pairs),
        )

        return candidates

    def _update_universe(self, candidates: list[PairCandidate]) -> None:
        """Update the pair universe based on scan results."""
        # Move degraded active pairs to watchlist
        for pair_id, pair in list(self.universe.active_pairs.items()):
            # Re-scan
            refreshed = self.scan_pair(pair.instrument_a, pair.instrument_b)
            if refreshed and refreshed.overall_score < self.config.min_overall_score * 0.8:
                self.universe.watchlist[pair_id] = refreshed
                del self.universe.active_pairs[pair_id]

        # Promote top candidates to active
        for candidate in candidates:
            if len(self.universe.active_pairs) >= self.universe.max_active:
                # Replace worst active pair if candidate is better
                if self.universe.active_pairs:
                    worst_id = min(
                        self.universe.active_pairs,
                        key=lambda pid: self.universe.active_pairs[pid].overall_score,
                    )
                    worst_score = self.universe.active_pairs[worst_id].overall_score
                    if candidate.overall_score > worst_score * 1.1:  # 10% improvement threshold
                        self.universe.retired_pairs[worst_id] = self.universe.active_pairs.pop(worst_id)
                    else:
                        continue

            self.universe.active_pairs[candidate.pair_id] = candidate

        # Add remaining to watchlist
        for candidate in candidates:
            if candidate.pair_id not in self.universe.active_pairs:
                self.universe.watchlist[candidate.pair_id] = candidate

        # Trim watchlist
        if len(self.universe.watchlist) > self.universe.max_watchlist:
            sorted_watch = sorted(
                self.universe.watchlist.items(),
                key=lambda x: x[1].overall_score, reverse=True,
            )
            self.universe.watchlist = dict(sorted_watch[:self.universe.max_watchlist])

        self.universe.last_scan_ts = time.time()

    def get_active_pairs(self) -> list[PairCandidate]:
        """Get active trading pairs sorted by score."""
        return sorted(
            self.universe.active_pairs.values(),
            key=lambda p: p.overall_score,
            reverse=True,
        )

    def pair_decay_check(self) -> list[dict[str, Any]]:
        """Check active pairs for quality decay."""
        decaying = []
        for pair_id, pair in self.universe.active_pairs.items():
            refreshed = self.scan_pair(pair.instrument_a, pair.instrument_b)
            if refreshed:
                score_change = refreshed.overall_score - pair.overall_score
                if score_change < -0.1:
                    decaying.append({
                        "pair_id": pair_id,
                        "old_score": round(pair.overall_score, 4),
                        "new_score": round(refreshed.overall_score, 4),
                        "change": round(score_change, 4),
                        "recommendation": "rotate" if refreshed.overall_score < 0.3 else "monitor",
                    })
        return decaying

    def correlation_clusters(self) -> list[list[str]]:
        """Find clusters of highly correlated instruments."""
        instruments = list(self._price_cache.keys())
        n = len(instruments)
        if n < 3:
            return []

        # Build correlation matrix
        corr_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    corr_matrix[i, j] = 1.0
                    continue

                pa = self._price_cache[instruments[i]]
                pb = self._price_cache[instruments[j]]
                min_len = min(len(pa), len(pb))
                if min_len < 20:
                    continue

                ret_a = np.diff(np.log(pa[-min_len:] + 1e-10))
                ret_b = np.diff(np.log(pb[-min_len:] + 1e-10))
                c = float(np.corrcoef(ret_a, ret_b)[0, 1])
                if not np.isnan(c):
                    corr_matrix[i, j] = c
                    corr_matrix[j, i] = c

        # Simple clustering: group instruments with correlation > 0.7
        clusters: list[list[str]] = []
        assigned: set[int] = set()

        for i in range(n):
            if i in assigned:
                continue
            cluster = [instruments[i]]
            assigned.add(i)

            for j in range(i + 1, n):
                if j in assigned:
                    continue
                if corr_matrix[i, j] > 0.7:
                    cluster.append(instruments[j])
                    assigned.add(j)

            if len(cluster) > 1:
                clusters.append(cluster)

        return clusters

    def summary(self) -> dict[str, Any]:
        return {
            "total_scans": self._scan_counter,
            "cached_instruments": len(self._price_cache),
            "universe": self.universe.to_dict(),
        }


# ── Utility ────────────────────────────────────────────────────────────────


def _skewness(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 3:
        return 0.0
    mean = np.mean(arr)
    std = np.std(arr)
    if std == 0:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 3))


def _kurtosis(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 4:
        return 3.0
    mean = np.mean(arr)
    std = np.std(arr)
    if std == 0:
        return 3.0
    return float(np.mean(((arr - mean) / std) ** 4))
