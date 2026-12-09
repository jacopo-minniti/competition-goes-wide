"""Moments of a rectified Gaussian readout."""

import math

import numpy as np


def normal_readout(
    offset: np.ndarray, deviation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return gate probability, positive mean and second moment, and density at zero."""
    score = np.divide(offset, deviation, out=np.zeros_like(offset), where=deviation > 0)
    magnitude = np.abs(score)
    density = np.exp(-0.5 * np.minimum(magnitude, 40)**2) / math.sqrt(2 * math.pi)
    inverse = 1 / (1 + 0.2316419 * magnitude)
    # Polynomial normal tail approximation, with absolute CDF error below 1e-7.
    tail = density * inverse * (
        0.319381530 + inverse * (-0.356563782 + inverse * (
            1.781477937 + inverse * (-1.821255978 + inverse * 1.330274429)
        ))
    )
    gate = np.where(deviation > 0, np.where(score >= 0, 1 - tail, tail), offset > 0)
    density_at_zero = np.divide(density, deviation, out=np.zeros_like(offset), where=deviation > 0)
    # Cancellation in the far tail can put an approximate moment below zero.
    first = np.maximum(offset * gate + deviation * density, 0)
    second = np.maximum((offset**2 + deviation**2) * gate + offset * deviation * density, 0)
    return gate, first, second, density_at_zero
