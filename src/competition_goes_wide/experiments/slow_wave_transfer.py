"""Extrapolate the slow-wave readout law and test it on ordinary power-law SGD."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..protocols import exposure_examples
from ..data import bounded_input_moments, power_law_rates, sample_features
from ..model import Autoencoder
from ..metrics import MEAN_AMPLITUDE, bias_statistics, budget_threshold, common_loss
from ..reference import isolated_gains


def score_metrics(fit, evaluation, weights, bias, gain, mean, budget):
    center = mean @ weights
    score = evaluation @ weights
    cutoff = budget_threshold(fit @ weights - center, budget)
    return {
        "gain": float(gain),
        "bias": float(bias),
        "centered_sd": float(np.sqrt(np.mean((score - center)**2))),
        "centered_cutoff": cutoff,
        "supervision_at_budget": bias_statistics(score - center, gain, cutoff)["supervision"],
        "supervision": bias_statistics(score, gain, -bias)["supervision"],
    }


def replay_pulse(examples, index, scale, weights, bias, gain, step_size):
    """Extrapolate the terminal pulse formula with the reference's diagonal background kernel."""
    pulse, sham, probes = examples
    amplitudes = pulse[:, index]
    gate = gain * amplitudes + sham @ weights + bias > 0
    gated_amplitudes = amplitudes * gate
    bias_increment = 2 * step_size * gated_amplitudes.mean()
    increment = 2 * step_size * scale * (gated_amplitudes @ sham) / len(pulse)
    target = probes[:, index]
    prediction = bias_increment + (probes * scale) @ increment + np.dot(increment, increment) * target
    return float(np.mean(2 * target * prediction - prediction**2))


def forecast(args, rates):
    initial_gain = args.initial_scale**2
    gains, losses = isolated_gains(rates, args.common, initial_gain, args.step_size, args.steps)
    stages = {}
    for target in args.targets:
        hits = np.flatnonzero(losses <= target)
        if hits.size:
            stages.setdefault(int(hits[0]), []).append(f"loss={target:g}")
    for step in args.checkpoints:
        stages.setdefault(step, []).append(f"step={step}")
    if not stages:
        return []
    final_step = max(stages)
    rng = np.random.default_rng(216827)
    indices = np.array(args.ranks) - 1
    seeds = np.arange(args.seed, args.seed + args.seeds)
    slots = np.tile(indices, len(seeds))
    initial = rng.standard_normal((len(rates), len(slots)))
    initial[slots, np.arange(len(slots))] = 0
    projection = initial.copy()
    bias = np.zeros(len(slots))
    mean, _ = bounded_input_moments(rates)
    fit = sample_features(rng, args.backgrounds, rates, 0.5).astype(float)
    evaluation = sample_features(rng, args.backgrounds, rates, 0.5).astype(float)
    examples = [exposure_examples(rates, int(seed), rank, args.batch_size, args.pulse_probes)
                for seed in seeds for rank in args.ranks]
    rows = []
    for step in range(final_step + 1):
        scale = np.sqrt(gains[step])
        if step in stages:
            for col, (seed, index) in enumerate(zip(np.repeat(seeds, len(indices)), slots, strict=True)):
                budget = MEAN_AMPLITUDE * rates[index] / (1 - rates[index])
                for width in args.widths:
                    sigma = np.sqrt(initial_gain / width)
                    weights = sigma * scale * projection[:, col]
                    focal_bias = sigma * bias[col]
                    result = score_metrics(fit, evaluation, weights, focal_bias, initial_gain, mean, budget)
                    unadapted = sigma * scale * initial[:, col]
                    result["unadapted_cutoff"] = budget_threshold((fit - mean) @ unadapted, budget)
                    result["acquisition_benefit"] = replay_pulse(
                        examples[col], index, scale, weights, focal_bias, initial_gain, args.pulse_step_size,
                    )
                    for stage in stages[step]:
                        rows.append(dict(seed=int(seed), width=width, rank=int(index + 1), stage=stage, step=step,
                                         common_loss=losses[step], **result))
        if step == final_step:
            break
        hidden = sample_features(rng, args.integration_draws, rates, 0.5) * scale
        false = np.maximum(hidden @ projection + bias, 0)
        update = 2 * args.step_size / len(hidden)
        projection -= update * (hidden.T @ false)
        projection[slots, np.arange(len(slots))] = 0
        bias -= update * false.sum(axis=0)
    return rows


def observe(args, rates, seed):
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((max(args.widths), len(rates)), dtype=np.float32)
    models = {n: Autoencoder.from_standard_normal(draws, n, args.initial_scale) for n in args.widths}
    probe_rng = np.random.default_rng(np.random.SeedSequence([882911, seed]))
    matching = sample_features(probe_rng, args.match_probes, rates, 0.5)
    fit = sample_features(probe_rng, args.backgrounds, rates, 0.5).astype(float)
    evaluation = sample_features(probe_rng, args.backgrounds, rates, 0.5).astype(float)
    examples = {rank: exposure_examples(rates, seed, rank, args.batch_size, args.pulse_probes) for rank in args.ranks}
    mean, _ = bounded_input_moments(rates)
    unmatched = {width: set(args.targets) for width in args.widths}
    tail_counts = np.zeros(len(rates), dtype=int)
    rows = []
    for step in range(1, args.steps + 1):
        batch = sample_features(rng, args.batch_size, rates, 0.5)
        tail_counts += np.count_nonzero(batch, axis=0)
        for width, model in models.items():
            model.step(batch, args.step_size)
            stages = [f"step={step}"] if step in args.checkpoints else []
            if unmatched[width] and step % args.stride == 0:
                loss = common_loss(model, matching, args.common)
                passed = {target for target in unmatched[width] if loss <= target}
                unmatched[width].difference_update(passed)
                stages.extend(f"loss={target:g}" for target in sorted(passed, reverse=True))
            if not stages:
                continue
            evaluation_loss = common_loss(model, evaluation, args.common)
            for rank in args.ranks:
                index = rank - 1
                weights = (model.weights.T @ model.weights[:, index]).astype(float)
                gain, weights[index] = weights[index], 0
                budget = MEAN_AMPLITUDE * rates[index] / (1 - rates[index])
                result = score_metrics(fit, evaluation, weights, model.bias[index], gain, mean, budget)
                pulse, sham, probes = examples[rank]
                exposed, control = model.copy(), model.copy()
                exposed.step(pulse, args.pulse_step_size)
                control.step(sham, args.pulse_step_size)
                target = probes[:, index]
                errors = [target - np.maximum((probes @ arm.weights.T) @ arm.weights[:, index] + arm.bias[index], 0)
                          for arm in (control, exposed)]
                result["acquisition_benefit"] = float(np.mean(errors[0]**2 - errors[1]**2))
                for stage in stages:
                    rows.append(dict(seed=seed, width=width, rank=rank, stage=stage, step=step,
                                     common_loss=evaluation_loss, focal_exposures=int(tail_counts[index]),
                                     tail_activations=int(tail_counts[args.common:].sum()), **result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("forecast", "sgd"), required=True)
    parser.add_argument("--skew", type=float, required=True)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--widths", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--ranks", type=int, nargs="+", default=[104, 120])
    parser.add_argument("--common", type=int, default=3)
    parser.add_argument("--mean-active", type=float, default=3)
    parser.add_argument("--initial-scale", type=float, default=0.34)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--step-size", type=float, default=0.06)
    parser.add_argument("--pulse-step-size", type=float, default=0.06)
    parser.add_argument("--targets", type=float, nargs="+", default=[0.003])
    parser.add_argument("--checkpoints", type=int, nargs="*", default=[512, 2400])
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--backgrounds", type=int, default=8192)
    parser.add_argument("--match-probes", type=int, default=4096)
    parser.add_argument("--pulse-probes", type=int, default=4096)
    parser.add_argument("--integration-draws", type=int, default=512)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--seed", type=int, default=96417)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.common < min(args.widths) or max(args.widths) >= args.features:
        parser.error("use widths between the common block size and inventory")
    if not 0 < args.step_size <= 0.06 or args.pulse_step_size <= 0 or args.initial_scale <= 0:
        parser.error("use positive scales and steps, with a pretraining step at most 0.06")
    if min(args.targets) <= 0 or any(not 1 <= step <= args.steps for step in args.checkpoints):
        parser.error("use positive loss targets and checkpoints within the training schedule")
    counts = (args.stride, args.steps, args.batch_size, args.backgrounds, args.match_probes,
              args.pulse_probes, args.integration_draws, args.seeds)
    if min(counts) < 1:
        parser.error("use positive counts")
    rates = power_law_rates(args.features, args.mean_active, args.skew)
    if any(not args.common < rank <= args.features or not 0 < rates[rank - 1] < 1 for rank in args.ranks):
        parser.error("use rare ranks beyond the common block with rates in (0, 1)")
    if args.kind == "forecast":
        rows = forecast(args, rates)
    else:
        rows = [row for seed in range(args.seed, args.seed + args.seeds) for row in observe(args, rates, seed)]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    config = {name: value for name, value in vars(args).items() if name != "output"}
    with gzip.open(args.output, "wt", encoding="utf-8") as file:
        json.dump({"configuration": config, "rows": rows}, file, allow_nan=False)


if __name__ == "__main__":
    main()
