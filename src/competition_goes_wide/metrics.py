"""Reconstruction and rare-readout metrics shared across experiments."""


import numpy as np

from .model import Autoencoder


MEAN_AMPLITUDE = 0.75


def measure(
    model: Autoencoder, probes: np.ndarray, target: int, active_min: float
) -> dict[str, float]:
    column = model.readout_weights[:, target]
    gain = float(column @ model.weights[:, target])
    overlaps = model.weights.T @ column
    overlaps[target] = 0
    cross_talk = probes @ overlaps
    bias = model.bias[target]
    amplitude = probes[:, target]
    absent = np.maximum(cross_talk + bias, 0)
    present = np.maximum(gain * amplitude + cross_talk + bias, 0)

    # Fixed interior amplitudes keep both counterfactual inputs active.
    lower = active_min + 0.25 * (1 - active_min)
    upper = active_min + 0.75 * (1 - active_min)
    lower_logits = gain * lower + cross_talk + bias
    upper_logits = gain * upper + cross_talk + bias
    active_difference = np.maximum(upper_logits, 0) - np.maximum(lower_logits, 0)
    return {
        "active_mse": float(np.mean((present - amplitude) ** 2)),
        "gain": gain,
        "bias": float(bias),
        "absent_mse": float(np.mean(absent**2)),
        "on_off_response_mse": float(np.mean((present - absent - amplitude) ** 2)),
        "paired_active_response_mse": float(np.mean((active_difference - (upper - lower)) ** 2)),
        "paired_active_gate_failure": float(np.mean((lower_logits <= 0) | (upper_logits <= 0))),
    }


def budget_threshold(scores: np.ndarray, budget: float) -> float:
    """Find the smallest cutoff with empirical mean positive excess at most budget."""
    descending = np.sort(scores)[::-1]
    excess = descending.cumsum() - len(descending) * budget
    return float(np.max(excess / np.arange(1, len(descending) + 1)))


def bias_statistics(scores: np.ndarray, gain: float, cutoff: float) -> dict:
    """Integrate the uniform present amplitude at each background score."""
    offset = scores - cutoff
    threshold = np.clip(-offset / gain, 0.5, 1)
    weighted_open = 1 - threshold**2
    open_fraction = 2 * (1 - threshold)
    return {
        "supervision": float(weighted_open.mean() / MEAN_AMPLITUDE),
        "mean_false_output": float(np.maximum(offset, 0).mean()),
        "present_bias_force": float(((1 - gain) * weighted_open - offset * open_fraction).mean()),
    }


def common_loss(model: Autoencoder, probes: np.ndarray, common: int) -> float:
    columns = model.weights[:, :common]
    logits = probes @ (model.weights.T @ columns) + model.bias[:common]
    return float(np.mean(np.sum((np.maximum(logits, 0) - probes[:, :common])**2, axis=1)))


def cutoff_metrics(
    fit: np.ndarray, evaluation: np.ndarray, center: float, bias: float, gain: float,
    budget: float,
) -> dict:
    cutoff = budget_threshold(fit - center, budget)
    return {
        "centered_cutoff": cutoff,
        "supervision": bias_statistics(evaluation, gain, -bias)["supervision"],
        "at_budget_supervision": bias_statistics(evaluation - center, gain, cutoff)["supervision"],
        "gain": gain,
        "bias": bias,
    }
