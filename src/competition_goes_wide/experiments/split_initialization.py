"""Check the width law as common inputs with unequal variances learn."""

import argparse
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np

from ..protocols import exposure_examples
from ..reference import population_step
from ..data import bounded_input_moments, sample_features
from ..model import Autoencoder
from ..metrics import cutoff_metrics, measure


def common_quadrature(rates: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    values = np.r_[0.0, 0.75 + nodes / 4]
    indices = np.array(list(itertools.product(range(len(values)), repeat=len(rates))))
    mixtures = np.column_stack((1 - rates, rates[:, None] * weights / 2))
    return values[indices], mixtures[np.arange(len(rates)), indices].prod(axis=1)


def reference_path(args: argparse.Namespace) -> tuple[list[Autoencoder], dict[int, list[str]], int]:
    rates = np.asarray(args.rates)
    mean, variance = bounded_input_moments(rates)
    covariance = np.diag(variance)
    examples, masses = common_quadrature(rates, args.quadrature_order)
    common_scale = args.initial_scale if args.common_initial_scale is None else args.common_initial_scale
    model = Autoencoder(common_scale * np.eye(len(rates)), np.zeros(len(rates)))
    states = [model.copy()]
    checkpoints: dict[int, list[str]] = {}
    fast_seen = False
    gated_steps = 0
    for step in range(1, args.max_steps + 1):
        gram = model.weights.T @ model.weights
        if np.all(model.bias + np.minimum(gram, 0).sum(axis=1) >= 0):
            difference = gram - np.eye(len(rates))
            bias_force = difference @ mean + model.bias
            force = covariance @ difference + difference @ covariance
            force += np.outer(mean, bias_force) + np.outer(bias_force, mean)
            model.weights -= 2 * args.step_size * (model.weights @ force)
            model.bias -= 2 * args.step_size * bias_force
        else:
            population_step(model, examples, masses, args.step_size, None)
            gated_steps += 1
        states.append(model.copy())
        gains = np.linalg.eigvalsh(model.weights.T @ model.weights)
        if not fast_seen and gains[-1] >= args.fast_target:
            checkpoints.setdefault(step, []).append("fast")
            fast_seen = True
        if gains[0] >= args.slow_target:
            checkpoints.setdefault(step, []).append("slow")
            break
    return states, checkpoints, gated_steps


def pulse_check(
    model: Autoencoder, reference: Autoencoder, rare_projection: np.ndarray, rare_bias: float,
    v: float, examples: tuple[np.ndarray, np.ndarray, np.ndarray], step_size: float,
) -> dict:
    pulse, sham, probes = examples
    index = pulse.shape[1] - 1
    common = len(rare_projection)
    amplitude = pulse[:, index].astype(float)
    signal_scale = math.sqrt(model.weights.shape[0] * v)
    scores = (pulse[:, :common] @ reference.weights.T) @ rare_projection + rare_bias + signal_scale * amplitude
    open_amplitude = amplitude * (scores > 0)
    focal_update = open_amplitude @ pulse[:, :common] / len(pulse)
    prediction = 2 * step_size * (open_amplitude.mean() + probes[:, :common] @ focal_update)
    probe_amplitude = probes[:, index]
    prediction += 4 * step_size**2 * (focal_update @ focal_update) * probe_amplitude

    exposed, control = model.copy(), model.copy()
    exposed.step(pulse, step_size)
    control.step(sham, step_size)
    # Keep the finite focal offset and gain in a second, reference-only pulse.
    projection = math.sqrt(v / model.weights.shape[0]) * rare_projection
    reduced_weights = np.zeros((common + 1, common + 1))
    reduced_weights[:common, :common] = reference.weights
    reduced_weights[:common, common] = projection
    reduced_weights[common, common] = math.sqrt(max(v - float(projection @ projection), 0))
    reduced = Autoencoder(reduced_weights, np.r_[reference.bias, math.sqrt(v / model.weights.shape[0]) * rare_bias])
    reduced_exposed = reduced.copy()
    columns = [*range(common), index]
    reduced_probes = probes[:, columns]
    reduced_exposed.step(pulse[:, columns], step_size)
    reduced.step(sham[:, columns], step_size)
    return {
        "predicted_pulse_benefit": float(np.mean(2 * probe_amplitude * prediction - prediction**2)),
        "finite_reference_pulse_benefit": measure(reduced, reduced_probes, common, 0.5)["active_mse"]
        - measure(reduced_exposed, reduced_probes, common, 0.5)["active_mse"],
        "observed_pulse_benefit": measure(control, probes, index, 0.5)["active_mse"]
        - measure(exposed, probes, index, 0.5)["active_mse"],
    }


def run_seed(
    args: argparse.Namespace, rates: np.ndarray, states: list[Autoencoder],
    checkpoints: dict[int, list[str]], seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((max(args.widths), args.features), dtype=np.float32)
    models = {n: Autoencoder.from_standard_normal(draws, n, args.initial_scale) for n in args.widths}
    probe_rng = np.random.default_rng(np.random.SeedSequence([882911, seed]))
    integration_rng = np.random.default_rng(np.random.SeedSequence([885329, seed]))
    index = args.features - 1
    common = len(args.rates)
    if args.common_initial_scale is not None:
        for width, model in models.items():
            model.weights[:, :common] = draws[:width, :common] * (args.common_initial_scale / math.sqrt(width))
    fit = sample_features(probe_rng, args.probes, rates, 0.5).astype(float)
    probes = sample_features(probe_rng, args.probes, rates, 0.5).astype(float)
    fit[:, index] = probes[:, index] = 0
    mean, _ = bounded_input_moments(rates)
    rare_projection = integration_rng.standard_normal(common)
    rare_bias = 0.0
    v = args.initial_scale**2
    budget = args.budget_coefficient * v
    pulse_examples = None if args.pulse_step_size is None else exposure_examples(
        rates, seed, index + 1, args.batch_size, args.probes,
    )
    rows = []
    tail_count = 0
    for step, common_state in enumerate(states[:-1], start=1):
        batch = sample_features(rng, args.batch_size, rates, 0.5)
        tail_count += int(np.count_nonzero(batch[:, common:]))
        for model in models.values():
            model.step(batch, args.step_size)
        contexts = sample_features(integration_rng, args.integration_draws, rates[:common], 0.5).astype(float)
        hidden = contexts @ common_state.weights.T
        false = np.maximum(hidden @ rare_projection + rare_bias, 0)
        rare_projection -= 2 * args.step_size * (false @ hidden) / len(hidden)
        rare_bias -= 2 * args.step_size * false.mean()
        if step not in checkpoints:
            continue
        late = states[step]
        overlaps_reference = late.weights.T @ rare_projection
        reference_error = late.predict(probes[:, :common]) - probes[:, :common]
        reference_mse = float(np.mean(np.sum(reference_error**2, axis=1)))
        for width, model in models.items():
            coefficients = model.weights.T @ model.weights[:, index]
            actual_gain = float(coefficients[index])
            coefficients[index] = 0
            actual = cutoff_metrics(fit @ coefficients, probes @ coefficients, float(mean @ coefficients),
                             float(model.bias[index]), actual_gain, budget)
            forecast_coefficients = math.sqrt(v / width) * overlaps_reference
            forecast = cutoff_metrics(fit[:, :common] @ forecast_coefficients, probes[:, :common] @ forecast_coefficients,
                               float(mean[:common] @ forecast_coefficients), math.sqrt(v / width) * rare_bias, v, budget)
            actual_common = model.weights[:, :common]
            logits = probes @ (model.weights.T @ actual_common) + model.bias[:common]
            error = np.maximum(logits, 0) - probes[:, :common]
            for name in checkpoints[step]:
                row = {"seed": seed, "width": width, "stage": name, "step": step,
                       "tail_pretrain_count": tail_count, "predicted": forecast, "observed": actual,
                       "predicted_common_mse": reference_mse,
                       "observed_common_mse": float(np.mean(np.sum(error**2, axis=1))),
                       "observed_common_gains": np.linalg.eigvalsh(actual_common.T @ actual_common).tolist()}
                if name == "slow" and pulse_examples is not None:
                    row.update(pulse_check(model, late, rare_projection, rare_bias, v, pulse_examples, args.pulse_step_size))
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--widths", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--rates", type=float, nargs="+", default=[0.52, 0.75, 0.3, 0.1])
    parser.add_argument("--initial-scale", type=float, default=0.07)
    parser.add_argument("--common-initial-scale", type=float, help="optional fixed Gaussian scale for common columns")
    parser.add_argument("--tail-activity", type=float, default=1e-8)
    parser.add_argument("--fast-target", type=float, default=0.25)
    parser.add_argument("--slow-target", type=float, default=0.6)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--step-size", type=float, default=0.06)
    parser.add_argument("--pulse-step-size", type=float, help="optional pulse comparison after slow learning")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--probes", type=int, default=8192)
    parser.add_argument("--integration-draws", type=int, default=1024)
    parser.add_argument("--quadrature-order", type=int, default=4)
    parser.add_argument("--budget-coefficient", type=float, default=0.03)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--seed", type=int, default=87623)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    common = len(args.rates)
    if not 2 <= common < min(args.widths) or max(args.widths) >= args.features or any(not 0 < p < 1 for p in args.rates):
        parser.error("use intermittent common inputs, with widths between the head size and inventory")
    common_scale = args.initial_scale if args.common_initial_scale is None else args.common_initial_scale
    if (args.initial_scale <= 0 or common_scale <= 0 or not common_scale**2 < args.fast_target < args.slow_target < 1
            or not 0 < args.step_size <= 0.06):
        parser.error("use increasing gain targets below one and a positive step size at most 0.06")
    if not 0 < args.tail_activity <= args.features - common or args.budget_coefficient <= 0:
        parser.error("use positive tail activity and budget with valid tail probabilities")
    if args.pulse_step_size is not None and not 0 < args.pulse_step_size <= 0.06:
        parser.error("use a positive pulse step size at most 0.06")
    if min(args.max_steps, args.seeds, args.probes, args.integration_draws, args.quadrature_order, args.batch_size) < 1:
        parser.error("use positive counts")
    if (args.quadrature_order + 1)**common > 100_000:
        parser.error("reduce the quadrature order or common block size")
    rates = np.full(args.features, args.tail_activity / (args.features - common))
    rates[:common] = args.rates
    states, checkpoints, gated_steps = reference_path(args)
    rows = [r for seed in range(args.seed, args.seed + args.seeds) for r in run_seed(args, rates, states, checkpoints, seed)]
    configuration = {key: value for key, value in vars(args).items() if key != "output"}
    reference = {step: {"stage": names, "gains": np.linalg.eigvalsh(states[step].weights.T @ states[step].weights).tolist()}
                 for step, names in checkpoints.items()}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt") as stream:
        json.dump({"configuration": configuration, "reference": reference, "gated_reference_steps": gated_steps,
                   "rows": rows}, stream, allow_nan=False)


if __name__ == "__main__":
    main()
