"""Population reference updates shared by the width forecasts."""

import numpy as np

from .metrics import MEAN_AMPLITUDE
from .model import Autoencoder


def isolated_gains(
    rates: np.ndarray, common: int, initial_gain: float, step_size: float, steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Population path for independent scalar ReLU reconstruction objectives."""
    mean = MEAN_AMPLITUDE * rates
    second = (7 / 12) * rates
    gain = np.full(len(rates), initial_gain)
    bias = np.zeros_like(gain)
    gains = [gain]
    losses = []
    for _ in range(steps + 1):
        residual_gain = gain - 1
        losses.append(float(np.sum((residual_gain**2 * second + 2 * residual_gain * bias * mean + bias**2)[:common])))
        gain, bias = (
            gain * (1 - 4 * step_size * (residual_gain * second + bias * mean))**2,
            bias - 2 * step_size * (residual_gain * mean + bias),
        )
        gains.append(gain)
    return np.asarray(gains[:-1]), np.asarray(losses)


def population_step(
    model: Autoencoder, examples: np.ndarray, weights: np.ndarray, step: float, masked_index: int | None,
) -> None:
    """Apply both tied gradient paths with weighted population moments."""
    hidden = examples @ model.weights.T
    logits = hidden @ model.weights + model.bias
    residual = (np.maximum(logits, 0) - examples) * (logits > 0)
    if masked_index is not None:
        residual[examples[:, masked_index] == 0, masked_index] = 0
    residual *= weights[:, None]
    model.weights -= 2 * step * (hidden.T @ residual + (residual @ model.weights.T).T @ examples)
    model.bias -= 2 * step * residual.sum(axis=0)
