"""Kalman filter — dynamic hedge ratio + spread tracking for stat-arb pairs."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class KalmanState:
    """Current state of the Kalman filter for a pair."""
    beta: float = 1.0                      # hedge ratio
    intercept: float = 0.0                 # spread intercept
    p_beta: float = 1.0                    # state covariance (beta)
    p_intercept: float = 1.0              # state covariance (intercept)
    spread: float = 0.0                    # current spread
    spread_mean: float = 0.0              # rolling mean of spread
    spread_var: float = 1.0               # rolling variance of spread
    z_score: float = 0.0                  # current z-score
    n_updates: int = 0
    last_y: float = 0.0
    last_x: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "beta": round(self.beta, 6),
            "intercept": round(self.intercept, 6),
            "spread": round(self.spread, 6),
            "spread_mean": round(self.spread_mean, 6),
            "spread_var": round(self.spread_var, 6),
            "z_score": round(self.z_score, 4),
            "n_updates": self.n_updates,
        }


class KalmanHedgeRatio:
    """
    Full Kalman filter for dynamic hedge ratio estimation.

    State vector: [beta, intercept]
    Observation: y = beta * x + intercept + noise
    Process: state evolves with process noise Q
    Observation noise: R

    This tracks:
    - Dynamic hedge ratio (beta) as the relationship evolves
    - Spread = y - beta*x - intercept
    - Running z-score of the spread

    Better than fixed OLS regression that goes stale over time.
    """

    def __init__(
        self,
        process_var: float = 1e-5,
        obs_var: float = 1e-3,
        initial_beta: float = 1.0,
        initial_intercept: float = 0.0,
        spread_lookback: int = 60,
        use_intercept: bool = True,
    ) -> None:
        self.process_var = process_var
        self.obs_var = obs_var
        self.use_intercept = use_intercept
        self.spread_lookback = spread_lookback

        # State vector: [beta, intercept]
        self._state = KalmanState(
            beta=initial_beta,
            intercept=initial_intercept,
        )

        # Covariance matrix (2x2 if intercept, 1x1 otherwise)
        if use_intercept:
            self._P = np.eye(2) * 1.0
            self._Q = np.eye(2) * process_var
        else:
            self._P = np.array([[1.0]])
            self._Q = np.array([[process_var]])

        self._R = obs_var

        # Spread history for rolling statistics
        self._spread_history: list[float] = []

    @property
    def beta(self) -> float:
        return self._state.beta

    @property
    def intercept(self) -> float:
        return self._state.intercept

    @property
    def state(self) -> KalmanState:
        return self._state

    def _update_single(self, y: float, x: float) -> None:
        """Single Kalman filter update step."""
        if abs(x) < 1e-12 and not self.use_intercept:
            return

        # --- Predict ---
        # State transition: state doesn't change (random walk)
        # Covariance grows by process noise
        self._P = self._P + self._Q

        # --- Update ---
        if self.use_intercept:
            # Observation model: y = [x, 1] @ [beta, intercept] + noise
            H = np.array([[x, 1.0]])
            state_vec = np.array([self._state.beta, self._state.intercept])
        else:
            H = np.array([[x]])
            state_vec = np.array([self._state.beta])

        # Innovation
        y_hat = float(H @ state_vec)
        innovation = y - y_hat

        # Innovation covariance
        S = float(H @ self._P @ H.T + self._R)
        if abs(S) < 1e-15:
            return

        # Kalman gain
        K = (self._P @ H.T) / S

        # State update
        state_vec = state_vec + (K.flatten() * innovation)
        self._state.beta = float(state_vec[0])
        if self.use_intercept:
            self._state.intercept = float(state_vec[1])

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(len(state_vec)) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + (K * self._R) @ K.T

        # Update spread
        self._state.spread = innovation
        self._state.last_y = y
        self._state.last_x = x
        self._state.n_updates += 1

        # Update spread statistics
        self._spread_history.append(innovation)
        if len(self._spread_history) > self.spread_lookback * 2:
            self._spread_history = self._spread_history[-self.spread_lookback:]

        tail = self._spread_history[-self.spread_lookback:]
        if len(tail) >= 5:
            arr = np.array(tail, dtype=float)
            self._state.spread_mean = float(np.mean(arr))
            var = float(np.var(arr, ddof=1))
            self._state.spread_var = max(var, 1e-12)
            std = np.sqrt(self._state.spread_var)
            self._state.z_score = (innovation - self._state.spread_mean) / (std + 1e-12)

    def update(self, y: float, x: float) -> KalmanState:
        """Update filter with new observation, return current state."""
        self._update_single(y, x)
        return self._state

    def fit(self, y: np.ndarray, x: np.ndarray) -> KalmanState:
        """Fit filter on historical data."""
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        n = min(len(y), len(x))
        y, x = y[-n:], x[-n:]
        for i in range(n):
            self._update_single(y[i], x[i])
        return self._state

    def fit_and_get_all(
        self,
        y: np.ndarray,
        x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit on historical data and return full series.
        Returns: (betas, spreads, z_scores)
        """
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        n = min(len(y), len(x))
        y, x = y[-n:], x[-n:]

        betas = np.zeros(n, dtype=float)
        spreads = np.zeros(n, dtype=float)
        z_scores = np.zeros(n, dtype=float)

        for i in range(n):
            self._update_single(y[i], x[i])
            betas[i] = self._state.beta
            spreads[i] = self._state.spread
            z_scores[i] = self._state.z_score

        return betas, spreads, z_scores

    def reset(self, beta: float = 1.0, intercept: float = 0.0) -> None:
        """Reset filter to initial state."""
        self._state = KalmanState(beta=beta, intercept=intercept)
        if self.use_intercept:
            self._P = np.eye(2) * 1.0
        else:
            self._P = np.array([[1.0]])
        self._spread_history.clear()

    def get_spread_stats(self) -> dict[str, float]:
        """Get current spread statistics."""
        return {
            "beta": self._state.beta,
            "intercept": self._state.intercept,
            "spread": self._state.spread,
            "spread_mean": self._state.spread_mean,
            "spread_std": np.sqrt(self._state.spread_var),
            "z_score": self._state.z_score,
            "n_updates": self._state.n_updates,
        }


class MultiPairKalmanTracker:
    """
    Manages Kalman filters for multiple pairs simultaneously.
    Centralized access for the strategy layer.
    """

    def __init__(
        self,
        process_var: float = 1e-5,
        obs_var: float = 1e-3,
        spread_lookback: int = 60,
    ) -> None:
        self.process_var = process_var
        self.obs_var = obs_var
        self.spread_lookback = spread_lookback
        self._filters: dict[str, KalmanHedgeRatio] = {}

    def get_or_create(self, pair_id: str) -> KalmanHedgeRatio:
        """Get existing filter or create new one for a pair."""
        if pair_id not in self._filters:
            self._filters[pair_id] = KalmanHedgeRatio(
                process_var=self.process_var,
                obs_var=self.obs_var,
                spread_lookback=self.spread_lookback,
            )
        return self._filters[pair_id]

    def update(self, pair_id: str, price_a: float, price_b: float) -> KalmanState:
        """Update a pair's Kalman filter with new prices."""
        kf = self.get_or_create(pair_id)
        return kf.update(price_a, price_b)

    def get_state(self, pair_id: str) -> KalmanState | None:
        """Get current state for a pair."""
        kf = self._filters.get(pair_id)
        return kf.state if kf else None

    def all_states(self) -> dict[str, KalmanState]:
        """Get states for all tracked pairs."""
        return {pid: kf.state for pid, kf in self._filters.items()}

    def remove(self, pair_id: str) -> None:
        """Remove a pair from tracking."""
        self._filters.pop(pair_id, None)

    @property
    def pair_count(self) -> int:
        return len(self._filters)

    def summary(self) -> list[dict[str, Any]]:
        """Summary of all tracked pairs."""
        return [
            {"pair_id": pid, **kf.state.to_dict()}
            for pid, kf in self._filters.items()
        ]
