"""Independent, sparse feature data."""

import numpy as np


def power_law_rates(features: int, mean_active: float, skew: float) -> np.ndarray:
    """Return clipped power-law firing rates with the given expected active count."""
    if not 0 < mean_active < features:
        raise ValueError("mean active count must lie between zero and feature count")
    if not np.isfinite(skew) or skew < 0:
        raise ValueError("skew must be finite and nonnegative")

    weights = np.arange(1, features + 1, dtype=float) ** -skew
    if weights[-1] == 0:
        raise ValueError("skew is too large to represent all ranks with positive rates")
    rates = np.ones(features)
    for saturated in range(features):
        remaining = weights[saturated:]
        scaled = remaining * ((mean_active - saturated) / remaining.sum())
        if scaled[0] <= 1:
            rates[saturated:] = scaled
            return rates
    raise ValueError("could not normalize the firing rates")


def sample_amplitudes(
    rng: np.random.Generator, shape: int | tuple[int, int], active_min: float
) -> np.ndarray:
    return active_min + (1 - active_min) * rng.random(shape)


def bounded_input_moments(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of independent inputs with active amplitudes in [1/2, 1]."""
    mean = 0.75 * rates
    return mean, (7 / 12) * rates - mean**2


def sample_features(
    rng: np.random.Generator, count: int, rates: np.ndarray, active_min: float
) -> np.ndarray:
    shape = (count, len(rates))
    mask = rng.random(shape) < rates
    return (mask * sample_amplitudes(rng, shape, active_min)).astype(np.float32)
