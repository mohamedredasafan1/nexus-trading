"""LSTM spread predictor — sequence model for spread trajectory forecasting.

Predicts the next N spread values given a window of historical features.
Used for:
- Multi-step ahead z-score forecasting
- Spread trajectory confidence intervals
- Early exit signal when predicted trajectory diverges

Architecture: 2-layer LSTM with attention, outputs spread forecast + confidence.
Falls back to simple linear extrapolation when PyTorch is unavailable.

Reference: Vibe-Trading LSTM augmentation
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class LSTMSpreadPredictor:
    """
    LSTM-based spread trajectory predictor.

    Input: sequence of spread values and features (window_size x n_features)
    Output: predicted spread values for next forecast_horizon bars

    Falls back to linear trend extrapolation when PyTorch is not available.
    """

    def __init__(
        self,
        window_size: int = 60,
        forecast_horizon: int = 10,
        hidden_dim: int = 64,
        n_layers: int = 2,
        model_path: str | Path | None = None,
    ) -> None:
        self._window_size = window_size
        self._forecast_horizon = forecast_horizon
        self._hidden_dim = hidden_dim
        self._n_layers = n_layers
        self._model_path = Path(model_path) if model_path else None
        self._model: Any = None
        self._scaler_mean: np.ndarray | None = None
        self._scaler_std: np.ndarray | None = None
        self._is_fitted = False
        self._torch_available = False
        self._train_count = 0

        try:
            import torch
            self._torch_available = True
        except ImportError:
            logger.info("pytorch_not_available", hint="pip install torch — using linear fallback")

    def _build_model(self, input_dim: int) -> Any:
        """Build the LSTM model architecture."""
        if not self._torch_available:
            return None

        import torch
        import torch.nn as nn

        class SpreadLSTM(nn.Module):
            def __init__(self, input_dim: int, hidden_dim: int, n_layers: int, forecast_horizon: int):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_dim, hidden_dim, n_layers,
                    batch_first=True, dropout=0.2 if n_layers > 1 else 0.0,
                )
                self.attention = nn.Linear(hidden_dim, 1)
                self.fc_out = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim // 2, forecast_horizon),
                )
                self.fc_confidence = nn.Sequential(
                    nn.Linear(hidden_dim, 1),
                    nn.Sigmoid(),
                )

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                lstm_out, _ = self.lstm(x)  # (batch, seq, hidden)
                # Attention over time steps
                attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
                context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden)
                forecast = self.fc_out(context)
                confidence = self.fc_confidence(context)
                return forecast, confidence

        model = SpreadLSTM(input_dim, self._hidden_dim, self._n_layers, self._forecast_horizon)
        return model

    def train(
        self,
        spreads: np.ndarray,
        features: np.ndarray | None = None,
        epochs: int = 50,
        lr: float = 0.001,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Train the LSTM on historical spread data."""
        if not self._torch_available:
            logger.warning("lstm_train_skip", reason="PyTorch not available")
            return {"error": "pytorch_not_available"}

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        # Prepare sequences
        if features is not None:
            # Combine spread + features
            data = np.column_stack([spreads.reshape(-1, 1), features])
        else:
            data = spreads.reshape(-1, 1)

        # Normalize
        self._scaler_mean = data.mean(axis=0)
        self._scaler_std = data.std(axis=0) + 1e-8
        data_norm = (data - self._scaler_mean) / self._scaler_std

        # Create sequences
        X_list, y_list = [], []
        for i in range(len(data_norm) - self._window_size - self._forecast_horizon):
            X_list.append(data_norm[i : i + self._window_size])
            y_list.append(data_norm[i + self._window_size : i + self._window_size + self._forecast_horizon, 0])

        X = torch.FloatTensor(np.array(X_list))
        y = torch.FloatTensor(np.array(y_list))

        # Train/val split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # Build model
        input_dim = data.shape[1]
        self._model = self._build_model(input_dim)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        dataset = TensorDataset(X_train, y_train)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        for epoch in range(epochs):
            self._model.train()
            total_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred, _ = self._model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            # Validation
            self._model.eval()
            with torch.no_grad():
                val_pred, _ = self._model(X_val)
                val_loss = criterion(val_pred, y_val).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss

            if (epoch + 1) % 10 == 0:
                logger.debug(
                    "lstm_train_epoch",
                    epoch=epoch + 1,
                    train_loss=round(total_loss / len(loader), 6),
                    val_loss=round(val_loss, 6),
                )

        self._is_fitted = True
        self._train_count += 1

        result = {
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "best_val_loss": round(best_val_loss, 6),
            "epochs": epochs,
            "input_dim": input_dim,
        }
        logger.info("lstm_trained", **result)
        return result

    def predict(
        self,
        spread_window: np.ndarray,
        features_window: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Predict next N spread values from a window of data."""
        # Fallback to linear extrapolation
        if not self._is_fitted or not self._torch_available or self._model is None:
            return self._linear_fallback(spread_window)

        import torch

        # Prepare input
        if features_window is not None:
            data = np.column_stack([spread_window.reshape(-1, 1), features_window])
        else:
            data = spread_window.reshape(-1, 1)

        # Normalize
        data_norm = (data - self._scaler_mean) / self._scaler_std

        # Pad/trim to window_size
        if len(data_norm) < self._window_size:
            pad = np.zeros((self._window_size - len(data_norm), data_norm.shape[1]))
            data_norm = np.vstack([pad, data_norm])
        else:
            data_norm = data_norm[-self._window_size:]

        x = torch.FloatTensor(data_norm).unsqueeze(0)

        self._model.eval()
        with torch.no_grad():
            forecast_norm, confidence = self._model(x)

        # Denormalize forecast (spread is column 0)
        forecast = forecast_norm.numpy()[0] * self._scaler_std[0] + self._scaler_mean[0]

        return {
            "forecast": forecast.tolist(),
            "confidence": float(confidence.item()),
            "horizon": self._forecast_horizon,
            "direction": "mean_reverting" if forecast[-1] < spread_window[-1] else "diverging",
            "predicted_z_change": float(forecast[-1] - spread_window[-1]),
            "model": "lstm",
        }

    def _linear_fallback(self, spread_window: np.ndarray) -> dict[str, Any]:
        """Simple linear trend extrapolation when LSTM is unavailable."""
        n = len(spread_window)
        if n < 5:
            return {
                "forecast": [float(spread_window[-1])] * self._forecast_horizon,
                "confidence": 0.1,
                "horizon": self._forecast_horizon,
                "direction": "unknown",
                "predicted_z_change": 0.0,
                "model": "linear_fallback",
            }

        # Fit linear trend to recent window
        x = np.arange(n)
        coeffs = np.polyfit(x, spread_window, 1)
        slope, intercept = coeffs

        # Mean reversion assumption: dampen slope by 50%
        damped_slope = slope * 0.5
        forecast = [
            float(intercept + damped_slope * (n + i))
            for i in range(self._forecast_horizon)
        ]

        return {
            "forecast": forecast,
            "confidence": 0.3,
            "horizon": self._forecast_horizon,
            "direction": "mean_reverting" if abs(damped_slope) < abs(slope) else "trending",
            "predicted_z_change": float(forecast[-1] - spread_window[-1]),
            "model": "linear_fallback",
        }

    def save(self, path: str | Path | None = None) -> None:
        save_path = Path(path) if path else self._model_path
        if not save_path or not self._torch_available or not self._model:
            return
        import torch
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": self._model.state_dict(),
            "scaler_mean": self._scaler_mean,
            "scaler_std": self._scaler_std,
            "config": {
                "window_size": self._window_size,
                "forecast_horizon": self._forecast_horizon,
                "hidden_dim": self._hidden_dim,
                "n_layers": self._n_layers,
            },
        }, save_path)

    def load(self, path: str | Path | None = None) -> bool:
        load_path = Path(path) if path else self._model_path
        if not load_path or not load_path.exists() or not self._torch_available:
            return False
        try:
            import torch
            checkpoint = torch.load(load_path, map_location="cpu")
            config = checkpoint["config"]
            self._window_size = config["window_size"]
            self._forecast_horizon = config["forecast_horizon"]
            self._hidden_dim = config["hidden_dim"]
            self._n_layers = config["n_layers"]
            self._scaler_mean = checkpoint["scaler_mean"]
            self._scaler_std = checkpoint["scaler_std"]
            # Need to know input_dim to rebuild model
            input_dim = len(self._scaler_mean)
            self._model = self._build_model(input_dim)
            self._model.load_state_dict(checkpoint["model_state"])
            self._is_fitted = True
            return True
        except Exception as e:
            logger.warning("lstm_load_error", error=str(e))
            return False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def stats(self) -> dict[str, Any]:
        return {
            "fitted": self._is_fitted,
            "torch_available": self._torch_available,
            "train_count": self._train_count,
            "window_size": self._window_size,
            "forecast_horizon": self._forecast_horizon,
        }
