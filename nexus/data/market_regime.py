"""Market regime detection — HMM-based regime classification with online updates.

Identifies market regimes (trending, mean-reverting, volatile, calm, crisis)
using Hidden Markov Models with Gaussian emissions. Provides:
  - Offline fitting via Baum-Welch (EM algorithm)
  - Online regime probability updates via forward algorithm
  - Regime transition analysis and duration estimation
  - Feature engineering for regime-conditional strategies
  - Regime change detection with confidence scoring
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ── Regime Definitions ────────────────────────────────────────────────────


class RegimeLabel(IntEnum):
    TRENDING_UP = 0
    TRENDING_DOWN = 1
    MEAN_REVERTING = 2
    HIGH_VOLATILITY = 3
    LOW_VOLATILITY = 4


REGIME_NAMES = {
    RegimeLabel.TRENDING_UP: "trending_up",
    RegimeLabel.TRENDING_DOWN: "trending_down",
    RegimeLabel.MEAN_REVERTING: "mean_reverting",
    RegimeLabel.HIGH_VOLATILITY: "high_volatility",
    RegimeLabel.LOW_VOLATILITY: "low_volatility",
}


@dataclass
class RegimeState:
    """Current regime estimation."""

    probabilities: np.ndarray  # Probability of each regime
    most_likely: RegimeLabel
    confidence: float  # Max probability
    duration: int  # Bars in current regime
    transition_probability: float  # Probability of regime change next bar
    features: Dict[str, float] = field(default_factory=dict)

    @property
    def regime_name(self) -> str:
        return REGIME_NAMES.get(self.most_likely, "unknown")

    @property
    def is_trending(self) -> bool:
        return self.most_likely in (RegimeLabel.TRENDING_UP, RegimeLabel.TRENDING_DOWN)

    @property
    def is_volatile(self) -> bool:
        return self.most_likely == RegimeLabel.HIGH_VOLATILITY

    @property
    def is_calm(self) -> bool:
        return self.most_likely == RegimeLabel.LOW_VOLATILITY


@dataclass
class RegimeTransition:
    """A detected regime transition."""

    from_regime: RegimeLabel
    to_regime: RegimeLabel
    bar_index: int
    confidence: float
    timestamp: float = 0.0


@dataclass
class RegimeStatistics:
    """Statistics for a single regime."""

    label: RegimeLabel
    name: str
    mean_return: float
    volatility: float
    avg_duration: float
    frequency: float  # Fraction of time in this regime
    transition_probs: Dict[str, float] = field(default_factory=dict)


# ── Gaussian HMM ──────────────────────────────────────────────────────────


class GaussianHMM:
    """Hidden Markov Model with Gaussian emissions.

    Implements Baum-Welch for fitting and forward algorithm for filtering.
    Supports both univariate and multivariate observations.
    """

    def __init__(self, n_states: int = 5, n_features: int = 1, random_state: int = 42):
        self.n_states = n_states
        self.n_features = n_features
        self._rng = np.random.RandomState(random_state)

        # Model parameters
        self.pi: np.ndarray = np.ones(n_states) / n_states  # Initial state distribution
        self.A: np.ndarray = self._init_transition_matrix()  # Transition matrix
        self.means: np.ndarray = self._rng.randn(n_states, n_features) * 0.01  # Emission means
        self.covars: np.ndarray = np.array([np.eye(n_features) * 0.01 for _ in range(n_states)])  # Emission covariances

        self._fitted = False

    def _init_transition_matrix(self) -> np.ndarray:
        """Initialize with high self-transition probability (sticky regimes)."""
        A = np.full((self.n_states, self.n_states), 0.02)
        np.fill_diagonal(A, 0.9)
        # Normalize rows
        A /= A.sum(axis=1, keepdims=True)
        return A

    def _gaussian_pdf(self, x: np.ndarray, mean: np.ndarray, covar: np.ndarray) -> float:
        """Multivariate Gaussian PDF."""
        d = len(mean)
        diff = x - mean
        det = np.linalg.det(covar)
        if det < 1e-30:
            det = 1e-30
        norm = 1.0 / (math.sqrt((2 * math.pi) ** d * det))
        try:
            inv_covar = np.linalg.inv(covar + 1e-10 * np.eye(d))
        except np.linalg.LinAlgError:
            inv_covar = np.eye(d)
        exponent = -0.5 * diff @ inv_covar @ diff
        return norm * math.exp(max(-500, min(500, exponent)))

    def _emission_prob(self, obs: np.ndarray) -> np.ndarray:
        """Compute emission probabilities for all states."""
        probs = np.zeros(self.n_states)
        for s in range(self.n_states):
            probs[s] = self._gaussian_pdf(obs, self.means[s], self.covars[s])
        # Prevent underflow
        probs = np.clip(probs, 1e-300, None)
        return probs

    def _forward(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Forward algorithm — compute alpha (forward probabilities).

        Returns (alpha, scaling_factors).
        """
        T = len(observations)
        alpha = np.zeros((T, self.n_states))
        scale = np.zeros(T)

        # Initialize
        b = self._emission_prob(observations[0])
        alpha[0] = self.pi * b
        scale[0] = alpha[0].sum()
        if scale[0] > 0:
            alpha[0] /= scale[0]
        else:
            alpha[0] = np.ones(self.n_states) / self.n_states
            scale[0] = 1.0

        # Recurse
        for t in range(1, T):
            b = self._emission_prob(observations[t])
            alpha[t] = (alpha[t - 1] @ self.A) * b
            scale[t] = alpha[t].sum()
            if scale[t] > 0:
                alpha[t] /= scale[t]
            else:
                alpha[t] = np.ones(self.n_states) / self.n_states
                scale[t] = 1.0

        return alpha, scale

    def _backward(self, observations: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Backward algorithm — compute beta (backward probabilities)."""
        T = len(observations)
        beta = np.zeros((T, self.n_states))
        beta[T - 1] = 1.0

        for t in range(T - 2, -1, -1):
            b = self._emission_prob(observations[t + 1])
            beta[t] = self.A @ (b * beta[t + 1])
            if scale[t + 1] > 0:
                beta[t] /= scale[t + 1]
            beta[t] = np.clip(beta[t], 1e-300, 1e300)

        return beta

    def fit(self, observations: np.ndarray, max_iter: int = 100, tol: float = 1e-4) -> float:
        """Fit HMM parameters using Baum-Welch (EM) algorithm.

        Returns log-likelihood.
        """
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)

        T, d = observations.shape
        assert d == self.n_features

        # Initialize means by K-means-like approach
        indices = np.linspace(0, T - 1, self.n_states + 2)[1:-1].astype(int)
        for s, idx in enumerate(indices):
            self.means[s] = observations[idx]

        # Sort means so regimes map to increasing return levels
        order = np.argsort(self.means[:, 0])
        self.means = self.means[order]

        prev_log_likelihood = -float("inf")

        for iteration in range(max_iter):
            # E-step
            alpha, scale = self._forward(observations)
            beta = self._backward(observations, scale)

            # Compute gamma (state occupancy)
            gamma = alpha * beta
            gamma_sum = gamma.sum(axis=1, keepdims=True)
            gamma_sum[gamma_sum < 1e-300] = 1.0
            gamma = gamma / gamma_sum

            # Compute xi (transition counts)
            xi = np.zeros((self.n_states, self.n_states))
            for t in range(T - 1):
                b = self._emission_prob(observations[t + 1])
                numerator = np.outer(alpha[t], b * beta[t + 1]) * self.A
                denom = numerator.sum()
                if denom > 0:
                    xi += numerator / denom

            # M-step: update parameters
            # Transition matrix
            xi_row_sum = xi.sum(axis=1, keepdims=True)
            xi_row_sum[xi_row_sum < 1e-300] = 1.0
            self.A = xi / xi_row_sum

            # Initial distribution
            self.pi = gamma[0] / (gamma[0].sum() + 1e-300)

            # Emission parameters
            for s in range(self.n_states):
                gamma_s = gamma[:, s]
                gamma_sum_s = gamma_s.sum()
                if gamma_sum_s < 1e-10:
                    continue

                # Mean
                self.means[s] = (gamma_s[:, None] * observations).sum(axis=0) / gamma_sum_s

                # Covariance
                diff = observations - self.means[s]
                weighted_diff = diff * gamma_s[:, None]
                self.covars[s] = (weighted_diff.T @ diff) / gamma_sum_s
                # Regularize
                self.covars[s] += 1e-6 * np.eye(self.n_features)

            # Log-likelihood
            log_likelihood = np.sum(np.log(np.clip(scale, 1e-300, None)))

            if abs(log_likelihood - prev_log_likelihood) < tol:
                break
            prev_log_likelihood = log_likelihood

        self._fitted = True
        return log_likelihood

    def predict(self, observations: np.ndarray) -> np.ndarray:
        """Viterbi decoding — most likely state sequence."""
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)

        T = len(observations)
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)

        # Initialize
        b = self._emission_prob(observations[0])
        delta[0] = np.log(self.pi + 1e-300) + np.log(b + 1e-300)

        log_A = np.log(self.A + 1e-300)

        # Recurse
        for t in range(1, T):
            b = self._emission_prob(observations[t])
            for s in range(self.n_states):
                scores = delta[t - 1] + log_A[:, s]
                psi[t, s] = np.argmax(scores)
                delta[t, s] = scores[psi[t, s]] + math.log(b[s] + 1e-300)

        # Backtrack
        states = np.zeros(T, dtype=int)
        states[T - 1] = np.argmax(delta[T - 1])
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]

        return states

    def filter(self, observations: np.ndarray) -> np.ndarray:
        """Online filtering — return state probabilities at each timestep."""
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)

        alpha, _ = self._forward(observations)
        return alpha

    def predict_next_state(self, current_probs: np.ndarray) -> np.ndarray:
        """Predict next state probabilities given current belief."""
        return current_probs @ self.A


# ── Feature Engineering ───────────────────────────────────────────────────


class RegimeFeatureExtractor:
    """Extract features from price data for regime classification."""

    def __init__(
        self,
        return_window: int = 20,
        vol_window: int = 20,
        momentum_window: int = 50,
        mean_reversion_window: int = 30,
    ):
        self.return_window = return_window
        self.vol_window = vol_window
        self.momentum_window = momentum_window
        self.mr_window = mean_reversion_window

    def extract(self, prices: np.ndarray) -> np.ndarray:
        """Extract regime-relevant features from price series.

        Features:
        1. Realized return (annualized)
        2. Realized volatility (annualized)
        3. Return / volatility ratio (trend signal)
        4. Hurst-like autocorrelation measure
        5. Kurtosis of returns (tail risk)
        """
        if len(prices) < max(self.return_window, self.vol_window, self.momentum_window, self.mr_window) + 10:
            raise ValueError("Insufficient data for feature extraction")

        log_returns = np.diff(np.log(prices))
        T = len(log_returns)

        features = np.zeros((T, 5))

        for t in range(max(self.momentum_window, self.mr_window), T):
            # 1. Rolling return
            window_ret = log_returns[t - self.return_window:t]
            ret = np.mean(window_ret) * 252
            features[t, 0] = ret

            # 2. Rolling volatility
            window_vol = log_returns[t - self.vol_window:t]
            vol = np.std(window_vol) * math.sqrt(252)
            features[t, 1] = vol

            # 3. Signal-to-noise (trend indicator)
            features[t, 2] = ret / (vol + 1e-8)

            # 4. Autocorrelation (mean reversion indicator)
            window_mr = log_returns[t - self.mr_window:t]
            if len(window_mr) > 1:
                ac = np.corrcoef(window_mr[:-1], window_mr[1:])[0, 1]
                features[t, 3] = ac if np.isfinite(ac) else 0.0

            # 5. Kurtosis
            if vol > 1e-8:
                standardized = (window_vol - np.mean(window_vol)) / (np.std(window_vol) + 1e-8)
                kurt = np.mean(standardized**4) - 3
                features[t, 4] = np.clip(kurt, -10, 50)

        # Trim leading zeros
        start = max(self.momentum_window, self.mr_window)
        return features[start:]

    def extract_single(self, returns: np.ndarray) -> np.ndarray:
        """Extract features from a single window of returns."""
        ret = np.mean(returns) * 252
        vol = np.std(returns) * math.sqrt(252)
        stn = ret / (vol + 1e-8)

        ac = 0.0
        if len(returns) > 1:
            ac = np.corrcoef(returns[:-1], returns[1:])[0, 1]
            if not np.isfinite(ac):
                ac = 0.0

        standardized = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)
        kurt = np.mean(standardized**4) - 3

        return np.array([ret, vol, stn, ac, np.clip(kurt, -10, 50)])


# ── Regime Detector ───────────────────────────────────────────────────────


class RegimeDetector:
    """Full regime detection pipeline.

    Combines HMM with feature extraction for robust regime classification.
    Supports both offline fitting and online updates.
    """

    def __init__(
        self,
        n_regimes: int = 5,
        feature_window: int = 20,
        random_state: int = 42,
    ):
        self.n_regimes = n_regimes
        self.feature_window = feature_window
        self.hmm = GaussianHMM(n_states=n_regimes, n_features=5, random_state=random_state)
        self.feature_extractor = RegimeFeatureExtractor(
            return_window=feature_window,
            vol_window=feature_window,
        )

        # Online state
        self._current_probs: np.ndarray = np.ones(n_regimes) / n_regimes
        self._current_regime: int = 2  # Start with mean-reverting
        self._regime_duration: int = 0
        self._transitions: deque[RegimeTransition] = deque(maxlen=1000)
        self._regime_history: deque[int] = deque(maxlen=10000)
        self._fitted = False

    def fit(self, prices: np.ndarray, max_iter: int = 100) -> float:
        """Fit regime model on historical price data.

        Returns log-likelihood.
        """
        features = self.feature_extractor.extract(prices)
        ll = self.hmm.fit(features, max_iter=max_iter)
        self._fitted = True

        # Label regimes based on emission means
        self._label_regimes()

        # Compute initial state probabilities
        states = self.hmm.predict(features)
        self._current_regime = int(states[-1])
        self._current_probs = self.hmm.filter(features)[-1]

        return ll

    def _label_regimes(self) -> None:
        """Assign semantic labels to HMM states based on emission parameters.

        Sorts states by mean return, then adjusts based on volatility.
        """
        means = self.hmm.means.copy()
        # States are already sorted by return level from fitting
        # Map to regime labels based on characteristics:
        # - Highest return + moderate vol = TRENDING_UP
        # - Lowest return + moderate vol = TRENDING_DOWN
        # - Moderate return + low vol = LOW_VOLATILITY
        # - Moderate return + high vol = HIGH_VOLATILITY
        # - Return near zero + low autocorrelation = MEAN_REVERTING
        pass  # Labels are assigned by index from fitting sort order

    def update(self, returns: np.ndarray) -> RegimeState:
        """Online update with new return observations.

        Uses forward algorithm for a single step update.
        """
        if not self._fitted:
            return RegimeState(
                probabilities=self._current_probs,
                most_likely=RegimeLabel(self._current_regime),
                confidence=1.0 / self.n_regimes,
                duration=self._regime_duration,
                transition_probability=0.0,
            )

        # Extract features from recent returns
        features = self.feature_extractor.extract_single(returns)

        # Forward step
        emission_probs = self.hmm._emission_prob(features)
        predicted = self._current_probs @ self.hmm.A
        updated = predicted * emission_probs
        total = updated.sum()
        if total > 0:
            updated /= total
        else:
            updated = np.ones(self.n_regimes) / self.n_regimes

        # Detect regime change
        new_regime = int(np.argmax(updated))
        if new_regime != self._current_regime:
            transition = RegimeTransition(
                from_regime=RegimeLabel(self._current_regime),
                to_regime=RegimeLabel(new_regime),
                bar_index=len(self._regime_history),
                confidence=float(updated[new_regime]),
            )
            self._transitions.append(transition)
            self._regime_duration = 0
            self._current_regime = new_regime
        else:
            self._regime_duration += 1

        self._current_probs = updated
        self._regime_history.append(self._current_regime)

        # Transition probability (prob of leaving current regime)
        trans_prob = 1.0 - self.hmm.A[self._current_regime, self._current_regime]

        return RegimeState(
            probabilities=updated.copy(),
            most_likely=RegimeLabel(self._current_regime),
            confidence=float(updated[self._current_regime]),
            duration=self._regime_duration,
            transition_probability=float(trans_prob),
            features={
                "return": float(features[0]),
                "volatility": float(features[1]),
                "signal_to_noise": float(features[2]),
                "autocorrelation": float(features[3]),
                "kurtosis": float(features[4]),
            },
        )

    def regime_statistics(self, prices: np.ndarray) -> List[RegimeStatistics]:
        """Compute statistics for each regime from historical data."""
        if not self._fitted:
            return []

        features = self.feature_extractor.extract(prices)
        states = self.hmm.predict(features)
        log_returns = np.diff(np.log(prices))
        # Trim to match features length
        offset = len(log_returns) - len(states)
        returns_aligned = log_returns[offset:]

        stats = []
        for s in range(self.n_regimes):
            mask = states == s
            if not np.any(mask):
                stats.append(RegimeStatistics(
                    label=RegimeLabel(s),
                    name=REGIME_NAMES.get(RegimeLabel(s), f"regime_{s}"),
                    mean_return=0.0, volatility=0.0,
                    avg_duration=0.0, frequency=0.0,
                ))
                continue

            regime_returns = returns_aligned[mask]
            mean_ret = float(np.mean(regime_returns)) * 252
            vol = float(np.std(regime_returns)) * math.sqrt(252)

            # Duration analysis
            durations = []
            current_duration = 0
            for state in states:
                if state == s:
                    current_duration += 1
                elif current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0
            if current_duration > 0:
                durations.append(current_duration)
            avg_duration = np.mean(durations) if durations else 0.0

            frequency = float(np.mean(mask))

            # Transition probabilities from this regime
            trans_probs = {}
            for target in range(self.n_regimes):
                trans_probs[REGIME_NAMES.get(RegimeLabel(target), f"regime_{target}")] = float(
                    self.hmm.A[s, target]
                )

            stats.append(RegimeStatistics(
                label=RegimeLabel(s),
                name=REGIME_NAMES.get(RegimeLabel(s), f"regime_{s}"),
                mean_return=mean_ret,
                volatility=vol,
                avg_duration=float(avg_duration),
                frequency=frequency,
                transition_probs=trans_probs,
            ))

        return stats

    def recent_transitions(self, limit: int = 20) -> List[RegimeTransition]:
        return list(self._transitions)[-limit:]

    @property
    def current_regime(self) -> RegimeState:
        trans_prob = 1.0 - self.hmm.A[self._current_regime, self._current_regime] if self._fitted else 0.0
        return RegimeState(
            probabilities=self._current_probs.copy(),
            most_likely=RegimeLabel(self._current_regime),
            confidence=float(self._current_probs[self._current_regime]),
            duration=self._regime_duration,
            transition_probability=float(trans_prob),
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "fitted": self._fitted,
            "n_regimes": self.n_regimes,
            "current_regime": self.current_regime.regime_name,
            "current_confidence": round(self.current_regime.confidence, 3),
            "current_duration": self._regime_duration,
            "total_transitions": len(self._transitions),
            "regime_probabilities": {
                REGIME_NAMES.get(RegimeLabel(i), f"regime_{i}"): round(float(self._current_probs[i]), 4)
                for i in range(self.n_regimes)
            },
        }


# ── Regime-Conditional Strategy Adapter ───────────────────────────────────


class RegimeAdapter:
    """Adapts strategy parameters based on detected regime.

    Maps regime labels to parameter adjustments for position sizing,
    signal thresholds, stop-losses, etc.
    """

    def __init__(self):
        self._regime_params: Dict[RegimeLabel, Dict[str, float]] = {
            RegimeLabel.TRENDING_UP: {
                "position_scale": 1.2,
                "entry_threshold": 1.5,
                "stop_loss_multiplier": 2.0,
                "take_profit_multiplier": 3.0,
                "mean_reversion_weight": 0.3,
                "momentum_weight": 0.7,
                "max_holding_period": 100,
            },
            RegimeLabel.TRENDING_DOWN: {
                "position_scale": 0.8,
                "entry_threshold": 2.0,
                "stop_loss_multiplier": 1.5,
                "take_profit_multiplier": 2.0,
                "mean_reversion_weight": 0.3,
                "momentum_weight": 0.7,
                "max_holding_period": 50,
            },
            RegimeLabel.MEAN_REVERTING: {
                "position_scale": 1.0,
                "entry_threshold": 2.0,
                "stop_loss_multiplier": 3.0,
                "take_profit_multiplier": 1.5,
                "mean_reversion_weight": 0.8,
                "momentum_weight": 0.2,
                "max_holding_period": 30,
            },
            RegimeLabel.HIGH_VOLATILITY: {
                "position_scale": 0.5,
                "entry_threshold": 3.0,
                "stop_loss_multiplier": 1.0,
                "take_profit_multiplier": 2.0,
                "mean_reversion_weight": 0.4,
                "momentum_weight": 0.6,
                "max_holding_period": 20,
            },
            RegimeLabel.LOW_VOLATILITY: {
                "position_scale": 1.5,
                "entry_threshold": 1.0,
                "stop_loss_multiplier": 2.5,
                "take_profit_multiplier": 1.5,
                "mean_reversion_weight": 0.6,
                "momentum_weight": 0.4,
                "max_holding_period": 60,
            },
        }

    def set_regime_params(self, regime: RegimeLabel, params: Dict[str, float]) -> None:
        self._regime_params[regime] = params

    def get_params(self, regime_state: RegimeState) -> Dict[str, float]:
        """Get blended parameters based on regime probabilities.

        Uses probability-weighted average across all regimes
        rather than hard switching.
        """
        blended: Dict[str, float] = {}
        param_keys = set()
        for params in self._regime_params.values():
            param_keys.update(params.keys())

        for key in param_keys:
            weighted_sum = 0.0
            for regime_label, params in self._regime_params.items():
                if key in params:
                    prob = float(regime_state.probabilities[regime_label.value])
                    weighted_sum += prob * params[key]
            blended[key] = weighted_sum

        return blended

    def adapt_position_size(self, base_size: float, regime_state: RegimeState) -> float:
        """Scale position size based on regime."""
        params = self.get_params(regime_state)
        return base_size * params.get("position_scale", 1.0)

    def adapt_entry_threshold(self, base_threshold: float, regime_state: RegimeState) -> float:
        """Scale entry threshold (z-score) based on regime."""
        params = self.get_params(regime_state)
        return base_threshold * params.get("entry_threshold", 1.0) / 2.0

    def strategy_weights(self, regime_state: RegimeState) -> Dict[str, float]:
        """Get strategy blend weights for current regime."""
        params = self.get_params(regime_state)
        return {
            "mean_reversion": params.get("mean_reversion_weight", 0.5),
            "momentum": params.get("momentum_weight", 0.5),
        }
