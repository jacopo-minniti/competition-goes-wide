"""Matched-exposure retention and forecasts from the start of the gap."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..data import bounded_input_moments, power_law_rates, sample_amplitudes, sample_features
from ..model import Autoencoder
from ..moments import normal_readout
from .retention import RetentionConfig


@dataclass
class Readout:
    gain: float
    bias: float
    cross_talk: np.ndarray

    def logits(self, amplitude: np.ndarray | float) -> np.ndarray:
        return self.gain * amplitude + self.bias + self.cross_talk

    def metrics(self, amplitude: np.ndarray) -> dict[str, float]:
        lower = self.logits(0.625)
        upper = self.logits(0.875)
        response = np.maximum(upper, 0) - np.maximum(lower, 0)
        return {
            "active_mse": float(np.mean((np.maximum(self.logits(amplitude), 0) - amplitude) ** 2)),
            "absent_mse": float(np.mean(np.maximum(self.logits(0), 0) ** 2)),
            "paired_active_response_mse": float(np.mean((response - 0.25) ** 2)),
            "paired_active_gate_failure": float(np.mean(lower <= 0)),
            "absent_gate_open": float(np.mean(self.logits(0) > 0)),
            "gain": self.gain,
            "bias": self.bias,
            "cross_mean": float(np.mean(self.cross_talk)),
            "cross_second_moment": float(np.mean(self.cross_talk**2)),
        }


def _overlaps(model: Autoencoder, index: int) -> np.ndarray:
    overlaps = (model.weights.T @ model.readout_weights[:, index]).astype(np.float64)
    overlaps[index] = 0.0
    return overlaps


def _readout(model: Autoencoder, index: int, background: np.ndarray) -> Readout:
    column = model.weights[:, index]
    return Readout(float(column @ model.readout_weights[:, index]), float(model.bias[index]), background @ _overlaps(model, index))


def _error_change(start: Readout, end: Readout, amplitude: np.ndarray) -> dict[str, float]:
    """Allocate the exact change along the straight segment between two readouts."""
    delta_gain = (end.gain - start.gain) * amplitude
    delta_bias = end.bias - start.bias
    delta_cross_talk = end.cross_talk - start.cross_talk
    delta_logit = delta_gain + delta_bias + delta_cross_talk
    old_logit = start.logits(amplitude)
    old_output = np.maximum(old_logit, 0)
    new_output = np.maximum(old_logit + delta_logit, 0)
    gate = np.divide(
        new_output - old_output,
        delta_logit,
        out=(old_logit > 0).astype(np.float64),
        where=delta_logit != 0,
    )
    slope = gate * (new_output + old_output - 2 * amplitude)
    return {
        "gain": float(np.mean(slope * delta_gain)),
        "bias": float(np.mean(slope * delta_bias)),
        "cross_talk": float(np.mean(slope * delta_cross_talk)),
    }


@dataclass
class GapForecast:
    """Track the focal readout by applying the absent-output Gram update."""

    gain: float
    bias: float
    overlaps: np.ndarray
    geometry: np.ndarray

    @classmethod
    def from_model(
        cls, model: Autoencoder, index: int, *, diagonal: bool,
    ) -> GapForecast:
        weights = model.weights.copy()
        column = weights[:, index]
        gain = float(column @ column)
        weights[:, index] = 0
        gram = weights.T @ weights
        geometry = gram.diagonal().copy() if diagonal else gram
        return cls(gain, float(model.bias[index]), _overlaps(model, index), geometry)

    def step_sparse(self, background: np.ndarray, step: float) -> None:
        false_output = np.maximum(background @ self.overlaps + self.bias, 0)
        joint = background.T @ false_output / len(false_output)
        self._step(step, float(false_output.mean()), joint)

    def step_gaussian(self, mean: np.ndarray, variance: np.ndarray, step: float) -> None:
        offset = np.asarray(self.overlaps @ mean + self.bias)
        deviation = np.sqrt(self.overlaps**2 @ variance)
        gate, first, _, _ = normal_readout(offset, deviation)
        false_mean = float(first)
        joint = mean * false_mean + variance * self.overlaps * gate
        self._step(step, false_mean, joint)

    def _step(self, step: float, false_mean: float, joint: np.ndarray) -> None:
        gain, overlaps, geometry = self.gain, self.overlaps, self.geometry
        diagonal = geometry.ndim == 1
        projection = geometry * joint if diagonal else geometry @ joint
        overlap_drive = overlaps @ joint
        self.bias -= 2 * step * false_mean
        self.gain = float(gain - 4 * step * overlap_drive + 4 * step**2 * (joint @ projection))
        self.overlaps = overlaps - 2 * step * (projection + gain * joint) + 4 * step**2 * joint * overlap_drive
        if diagonal:
            geometry += -4 * step * overlaps * joint + 4 * step**2 * gain * joint**2
        else:
            outer = np.outer(overlaps, joint)
            geometry += -2 * step * (outer + outer.T) + 4 * step**2 * gain * np.outer(joint, joint)

    def readout(self, backgrounds: np.ndarray) -> Readout:
        return Readout(self.gain, self.bias, backgrounds @ self.overlaps)


def _step_rare_loss(model: Autoencoder, index: int, batch: np.ndarray, learning_rate: float) -> None:
    """Score only the absent readout, including both weight gradients."""
    if model.decoder_weights is not None:
        model.step(batch, learning_rate, only_output=index)
        return
    column = model.weights[:, index].copy()
    hidden = batch @ model.weights.T
    false_activation = np.maximum(hidden @ column + model.bias[index], 0)
    step = (2 * learning_rate) / len(batch)
    model.weights -= step * np.outer(column, false_activation @ batch)
    model.weights[:, index] -= step * (false_activation @ hidden)
    model.bias[index] -= 2 * learning_rate * float(np.mean(false_activation))


def _matched_exposures(
    config: RetentionConfig,
    index: int,
    models: dict[int, Autoencoder],
    rates: np.ndarray,
    fitting_background: np.ndarray,
    fitting_amplitude: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, dict[int, tuple[float, Autoencoder, Autoencoder]]]:
    shape = (config.exposure_steps, config.batch_size)
    schedule = sample_features(rng, np.prod(shape), rates, config.active_min).reshape(*shape, config.features)
    amplitude = sample_amplitudes(rng, shape, config.active_min)
    uniforms = rng.random(shape)

    def try_dose(width: int, dose: float) -> tuple[float, Autoencoder]:
        model = models[width].copy()
        for background, active, draw in zip(schedule, amplitude, uniforms):
            examples = background.copy()
            examples[:, index] = active * (draw < dose)
            model.step(examples, config.learning_rate)
        prediction = np.maximum(_readout(model, index, fitting_background).logits(fitting_amplitude), 0)
        return float(np.mean((prediction - fitting_amplitude) ** 2)), model

    grid = np.linspace(0.0, 1.0, 9)
    trials = {width: [try_dose(width, dose) for dose in grid] for width in config.widths}
    benefits = {
        width: [trials[width][0][0] - error for error, _ in trials[width]]
        for width in config.widths
    }
    target = min(0.06, 0.68 * min(max(values) for values in benefits.values()))
    if target < 1e-6:
        return target, {}

    matched = {}
    for width in config.widths:
        crossing = next(j for j, value in enumerate(benefits[width]) if value >= target)
        low, high = grid[crossing - 1], grid[crossing]
        best_index = min((crossing - 1, crossing), key=lambda j: abs(benefits[width][j] - target))
        error, exposed = trials[width][best_index]
        dose = float(grid[best_index])
        control_error, control = trials[width][0]
        for _ in range(10):
            mid = (low + high) / 2
            candidate_error, candidate = try_dose(width, mid)
            candidate_benefit = control_error - candidate_error
            if abs(candidate_benefit - target) < abs(control_error - error - target):
                error, dose, exposed = candidate_error, float(mid), candidate
            if candidate_benefit < target:
                low = mid
            else:
                high = mid
        matched[width] = (dose, exposed, control)
    return target, matched


def _run_rank(
    config: RetentionConfig,
    rank: int,
    seed: int,
    rates: np.ndarray,
    pretrained: dict[int, Autoencoder],
    checkpoints: tuple[int, ...],
) -> tuple[float, list[dict]]:
    index = rank - 1
    rng = np.random.default_rng(np.random.SeedSequence([130037, seed, rank]))
    fitting = sample_features(rng, max(1, config.probe_count // 2), rates, config.active_min)
    probes = sample_features(rng, config.probe_count, rates, config.active_min)
    forecast_background = sample_features(rng, config.probe_count, rates, config.active_min).astype(np.float64)
    forecast_background[:, index] = 0
    absence_rates = rates.copy()
    absence_rates[index] = 0
    forecast_mean, forecast_variance = bounded_input_moments(absence_rates)
    fitting_amplitude = sample_amplitudes(rng, len(fitting), config.active_min)
    probe_amplitude = sample_amplitudes(rng, len(probes), config.active_min)

    target, matched = _matched_exposures(config, index, pretrained, rates, fitting, fitting_amplitude, rng)
    if not matched:
        return target, []

    rows = []
    for width, (dose, exposed, control) in matched.items():
        # Every width receives exactly the same stream of absence batches.
        gap_rng = np.random.default_rng(np.random.SeedSequence([937189, seed, rank]))
        ordinary = (exposed, control)
        rare_loss = tuple(model.copy() for model in ordinary)
        common_loss = tuple(model.copy() for model in ordinary)
        start = tuple(_readout(model, index, probes) for model in ordinary)
        forecasts = {} if exposed.decoder_weights is not None else {
            name: [GapForecast.from_model(model, index, diagonal=diagonal) for model in ordinary]
            for name, diagonal in (("sampled_diagonal", True), ("sampled_full", False), ("normal_full", False))
        }

        def record(step: int) -> None:
            current = tuple(_readout(model, index, probes) for model in ordinary)
            changes = [_error_change(before, after, probe_amplitude) for before, after in zip(start, current)]
            row = {
                "seed": seed,
                "rank": rank,
                "width": width,
                "gap_steps": step,
                "dose": dose,
                "arms": {
                    "ordinary": [r.metrics(probe_amplitude) for r in current],
                    "rare_loss": [_readout(model, index, probes).metrics(probe_amplitude) for model in rare_loss],
                    "common_loss": [_readout(model, index, probes).metrics(probe_amplitude) for model in common_loss],
                    **{name: [f.readout(probes).metrics(probe_amplitude) for f in pair]
                       for name, pair in forecasts.items()},
                },
                "lost_benefit": {name: changes[0][name] - changes[1][name] for name in changes[0]},
            }
            if step == 0:
                # The change from the exposed readout to the control is the initial benefit.
                row["initial_benefit"] = _error_change(start[0], start[1], probe_amplitude)
            rows.append(row)

        record(0)
        for step in range(1, checkpoints[-1] + 1):
            batch = sample_features(gap_rng, config.batch_size, rates, config.active_min)
            batch[:, index] = 0
            for model in ordinary:
                model.step(batch, config.learning_rate)
            for model in rare_loss:
                _step_rare_loss(model, index, batch, config.learning_rate)
            for model in common_loss:
                model.step(batch, config.learning_rate, mask_absent=index)
            if forecasts:
                for forecast in forecasts["sampled_diagonal"] + forecasts["sampled_full"]:
                    forecast.step_sparse(forecast_background, config.learning_rate)
                for forecast in forecasts["normal_full"]:
                    forecast.step_gaussian(forecast_mean, forecast_variance, config.learning_rate)
            if step in checkpoints:
                record(step)
    return target, rows


def run_retention_law(
    config: RetentionConfig, ranks: tuple[int, ...], checkpoints: tuple[int, ...], *, untied: bool = False,
) -> dict:
    if config.active_min != 0.5:
        raise ValueError("this experiment uses active amplitudes uniform on [1/2, 1]")
    if not ranks or len(set(ranks)) != len(ranks) or any(not 1 <= r <= config.features for r in ranks):
        raise ValueError("provide distinct feature ranks in the inventory")
    if not checkpoints or min(checkpoints) < 0:
        raise ValueError("provide nonnegative checkpoints")
    checkpoints = tuple(sorted({0, *checkpoints}))
    rates = power_law_rates(config.features, config.mean_active, config.skew)
    if any(rates[r - 1] == 1 for r in ranks):
        raise ValueError("the probed features must have a chance of absence")
    targets, rows = [], []
    for seed in range(config.seed, config.seed + config.seeds):
        rng = np.random.default_rng(seed)
        draws = rng.standard_normal((max(config.widths), config.features), dtype=np.float32)
        pretrained = {
            width: Autoencoder.from_standard_normal(draws, width, config.initial_scale, untied=untied)
            for width in config.widths
        }
        for _ in range(config.pretrain_steps):
            batch = sample_features(rng, config.batch_size, rates, config.active_min)
            for model in pretrained.values():
                model.step(batch, config.learning_rate)
        for rank in ranks:
            target, observations = _run_rank(config, rank, seed, rates, pretrained, checkpoints)
            targets.append({"seed": seed, "rank": rank, "target": target, "matched": bool(observations)})
            rows.extend(observations)
    settings = asdict(config)
    settings["gap_steps"] = checkpoints[-1]
    if untied:
        settings["untied"] = True
    return {"config": settings, "ranks": ranks, "checkpoints": checkpoints, "targets": targets, "runs": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, nargs="+", default=(104, 120))
    parser.add_argument("--checkpoints", type=int, nargs="+", default=(1, 2, 4, 8, 32, 64, 128, 256))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=61329)
    parser.add_argument("--pretrain-steps", type=int, default=2400)
    parser.add_argument("--probe-count", type=int, default=8192)
    parser.add_argument("--skew", type=float, default=0.9, help="power-law exponent at fixed mean activity")
    parser.add_argument("--untied", action="store_true",
                        help="train encoder and decoder independently from identical initial predictions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = RetentionConfig(
        active_min=0.5, exposure_steps=20, gap_steps=max(args.checkpoints), skew=args.skew,
        seed=args.seed, seeds=args.seeds, pretrain_steps=args.pretrain_steps, probe_count=args.probe_count,
    )
    result = run_retention_law(config, tuple(args.ranks), tuple(args.checkpoints), untied=args.untied)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
