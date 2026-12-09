"""Evaluation examples shared by ordinary SGD and input-law forecasts."""

import numpy as np

from .data import sample_amplitudes, sample_features


def exposure_examples(
    rates: np.ndarray, seed: int, rank: int, batch_size: int, probe_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share an exposure, its same-background sham, and fresh evaluation probes."""
    index = rank - 1
    rng = np.random.default_rng(np.random.SeedSequence([818851, seed, rank]))
    sham = sample_features(rng, batch_size, rates, 0.5)
    sham[:, index] = 0
    pulse = sham.copy()
    pulse[:, index] = sample_amplitudes(rng, batch_size, 0.5)
    probes = sample_features(rng, probe_count, rates, 0.5)
    probes[:, index] = sample_amplitudes(rng, probe_count, 0.5)
    return pulse, sham, probes
