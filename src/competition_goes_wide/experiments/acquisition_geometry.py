"""Checkpoint diagnostics for the source of a rare output's spillover."""

from dataclasses import dataclass

import numpy as np

from ..model import Autoencoder


@dataclass
class Spillover:
    overlaps: np.ndarray
    gain: float
    bias: float

    @classmethod
    def from_model(cls, model: Autoencoder, index: int) -> Spillover:
        column = model.weights[:, index]
        overlaps = model.weights.T @ column
        overlaps[index] = 0
        return cls(overlaps, float(column @ column), float(model.bias[index]))

    def moments(self, mean: np.ndarray, variance: np.ndarray) -> tuple[float, float]:
        return float(self.overlaps @ mean), float(np.sqrt(self.overlaps**2 @ variance))

    def measure(
        self, model: Autoencoder, background: np.ndarray, variance: np.ndarray, common: np.ndarray,
    ) -> dict:
        width = model.weights.shape[0]
        hidden_norm = np.linalg.norm(background @ model.weights.T, axis=1)
        strength = np.sqrt(self.gain) * hidden_norm
        cross = background @ self.overlaps
        keep = strength > 0
        # A zero-strength background carries no angular measurement.
        scaled = np.sqrt(width) * cross[keep] / strength[keep]
        if not len(scaled):
            scaled = np.zeros(1)
        weighted_variance = variance * self.overlaps**2
        total_variance = weighted_variance.sum()
        return {
            "gain": self.gain,
            "bias": self.bias,
            "background_rms": float(np.sqrt(np.mean(hidden_norm**2))),
            "cross_mean": float(cross.mean()),
            "cross_rms": float(np.sqrt(np.mean(cross**2))),
            "scaled_cosine_mean": float(scaled.mean()),
            "scaled_cosine_rms": float(np.sqrt(np.mean(scaled**2))),
            "scaled_cosine_sd": float(scaled.std()),
            "scaled_cosine_positive_mean": float(np.maximum(scaled, 0).mean()),
            "scaled_cosine_q10": float(np.quantile(scaled, 0.1)),
            "scaled_cosine_q90": float(np.quantile(scaled, 0.9)),
            "nonzero_background_fraction": float(keep.mean()),
            "false_prediction_mean": float(np.maximum(cross + self.bias, 0).mean()),
            "common_variance_share": float(weighted_variance[common].sum() / total_variance) if total_variance else 0.0,
        }


def hybrid_readouts(
    native: Spillover, donor: Spillover, mean: np.ndarray, variance: np.ndarray, common: np.ndarray,
) -> dict[str, tuple[float, float, np.ndarray]]:
    """Return gain, intercept and coefficients for one-term gate interventions."""
    native_mean, native_sd = native.moments(mean, variance)
    donor_mean, donor_sd = donor.moments(mean, variance)
    native_pattern = native.overlaps / native_sd if native_sd else native.overlaps
    donor_pattern = donor.overlaps / donor_sd if donor_sd else donor.overlaps

    def with_native_moments(pattern: np.ndarray) -> tuple[float, float, np.ndarray]:
        sd = np.sqrt(pattern**2 @ variance)
        weights = pattern * (native_sd / sd) if sd else pattern
        return native.gain, native.bias + native_mean - float(weights @ mean), weights

    return {
        "gain": (donor.gain, native.bias, native.overlaps),
        "bias": (native.gain, donor.bias, native.overlaps),
        "spillover": (native.gain, native.bias, donor.overlaps),
        "spillover_mean": (native.gain, native.bias + donor_mean - native_mean, native.overlaps),
        "spillover_scale": (native.gain, native.bias + native_mean - donor_sd * float(native_pattern @ mean),
                            donor_sd * native_pattern),
        "spillover_pattern": with_native_moments(donor_pattern),
        "common_pattern": with_native_moments(np.where(common, donor_pattern, native_pattern)),
        "other_pattern": with_native_moments(np.where(common, native_pattern, donor_pattern)),
        "common_spillover": (native.gain, native.bias, np.where(common, donor.overlaps, native.overlaps)),
        "other_spillover": (native.gain, native.bias, np.where(common, native.overlaps, donor.overlaps)),
    }
