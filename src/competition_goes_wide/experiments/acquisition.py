"""Predict and test how a closed readout blocks acquisition during exposure."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from .acquisition_geometry import Spillover, hybrid_readouts
from ..data import bounded_input_moments, power_law_rates, sample_amplitudes, sample_features
from ..model import Autoencoder
from ..protocols import exposure_examples
from ..metrics import measure


GATE_TERMS = ("own_signal", "bias", "other_features")


def _initial_prediction(args: argparse.Namespace, rates: np.ndarray, rank: int) -> dict:
    rng = np.random.default_rng(815523)
    index = rank - 1
    norms = []
    for start in range(0, args.law_draws, 512):
        count = min(args.law_draws - start, 512)
        background = sample_features(rng, count, rates, 0.5)
        background[:, index] = 0
        norms.append(np.linalg.norm(background, axis=1))
    background_norm = np.concatenate(norms)
    amplitude = sample_amplitudes(rng, args.law_draws, 0.5)
    gaussian = rng.standard_normal(args.law_draws)
    prediction = {}
    for width in args.widths:
        signal = amplitude * np.sqrt(rng.chisquare(width, args.law_draws))
        opens = signal + background_norm * gaussian > 0
        prediction[width] = {
            "open_fraction": float(opens.mean()),
            "amplitude_weighted_open_fraction": float(amplitude[opens].sum() / amplitude.sum()),
            "blocked_bias_update_per_unit_step": float(2 * np.mean(amplitude * ~opens)),
        }
    return prediction


def _change_present_gradient(
    model: Autoencoder, examples: np.ndarray, step_size: float, index: int, opens: np.ndarray,
) -> None:
    """Alter only the focal gradient on present inputs, leaving prediction unchanged."""
    column = model.readout_weights[:, index].copy()
    hidden = examples @ model.weights.T
    logits = hidden @ column + model.bias[index]
    target = examples[:, index]
    open_error = np.maximum(logits, 0) - target
    correction = open_error * (opens.astype(int) - (logits > 0)) * (target > 0)
    model.step(examples, step_size)
    step = 2 * step_size / len(examples)
    model.weights -= step * np.outer(column, correction @ examples)
    model.readout_weights[:, index] -= step * (correction @ hidden)
    model.bias[index] -= step * correction.sum()


def _gate_terms(
    start: Autoencoder, background: np.ndarray, amplitudes: np.ndarray, index: int,
) -> dict[str, np.ndarray]:
    column = start.readout_weights[:, index]
    return {
        "own_signal": (column @ start.weights[:, index]) * amplitudes,
        "bias": np.full(len(amplitudes), start.bias[index]),
        "other_features": background @ (start.weights.T @ column),
    }


def _swap_gate_terms(
    start: Autoencoder, native: dict, donor: dict, pulse: np.ndarray, probes: np.ndarray,
    index: int, step_size: float,
) -> dict:
    """Use each hybrid score only to decide which focal gradients pass."""
    arms = {}
    for count in range(1, len(GATE_TERMS) + 1):
        for swapped in combinations(GATE_TERMS, count):
            opens = sum((donor if term in swapped else native)[term] for term in GATE_TERMS) > 0
            model = start.copy()
            _change_present_gradient(model, pulse, step_size, index, opens)
            scores = measure(model, probes, index, 0.5)
            arms["+".join(swapped)] = {
                "open_fraction": float(opens.mean()),
                "active_mse": scores["active_mse"],
                "absent_mse": scores["absent_mse"],
            }
    return arms


def _at_checkpoint(
    args: argparse.Namespace, rates: np.ndarray, seed: int, step: int,
    pretrained: dict[int, Autoencoder], ranks: list[int],
) -> list[dict]:
    observations = []
    for rank in ranks:
        index = rank - 1
        pulse, sham, probes = exposure_examples(rates, seed, rank, args.batch_size, args.probe_count)
        if args.checkpoints is not None and not args.geometry:
            terms = {width: _gate_terms(start, sham, pulse[:, index], index) for width, start in pretrained.items()}
        if args.geometry:
            probe_background = probes.copy()
            probe_background[:, index] = 0
            probe_mean, probe_variance = bounded_input_moments(rates)
            common = np.arange(len(rates)) < args.geometry_common
            common[index] = False
            spillovers = {width: Spillover.from_model(model, index) for width, model in pretrained.items()}
        smallest, largest = min(pretrained), max(pretrained)
        for width, start in pretrained.items():
            ordinary, forced, masked, control = [start.copy() for _ in range(4)]
            h = pulse @ start.weights.T
            column = start.readout_weights[:, index]
            opens = h @ column + start.bias[index] > 0
            ordinary.step(pulse, args.pulse_step_size)
            _change_present_gradient(forced, pulse, args.pulse_step_size, index, np.ones_like(opens))
            _change_present_gradient(masked, pulse, args.pulse_step_size, index, np.zeros_like(opens))
            control.step(sham, args.pulse_step_size)
            row = {
                "seed": seed,
                "rank": rank,
                "width": width,
                "pulse_open_fraction": float(opens.mean()),
                "model": {
                    name: measure(model, probes, index, 0.5) for name, model in
                    (("start", start), ("ordinary", ordinary), ("forced", forced), ("masked", masked), ("sham", control))
                },
            }
            if args.checkpoints is not None:
                row["checkpoint"] = step
            if args.checkpoints is not None and not args.geometry:
                row["gate_term_means"] = {term: float(value.mean()) for term, value in terms[width].items()}
                if width in (smallest, largest) and smallest != largest:
                    donor = largest if width == smallest else smallest
                    row["gate_swaps"] = _swap_gate_terms(
                        start, terms[width], terms[donor], pulse, probes, index, args.pulse_step_size,
                    )
            if args.geometry:
                native = spillovers[width]
                row["spillover"] = native.measure(start, probe_background, probe_variance, common)
                native_readout = (native.gain, native.bias, native.overlaps)
                readouts = {"ordinary": native_readout}
                if width in (smallest, largest) and smallest != largest:
                    donor = largest if width == smallest else smallest
                    readouts.update(hybrid_readouts(native, spillovers[donor], probe_mean, probe_variance, common))
                geometry_arms = {}
                for name, (gain, intercept, overlaps) in readouts.items():
                    probe_opens = gain * probes[:, index] + intercept + probe_background @ overlaps > 0
                    pulse_opens = gain * pulse[:, index] + intercept + sham @ overlaps > 0
                    arm = ordinary
                    if name != "ordinary":
                        arm = start.copy()
                        _change_present_gradient(arm, pulse, args.pulse_step_size, index, pulse_opens)
                    geometry_arms[name] = {
                        "probe_open_fraction": float(probe_opens.mean()),
                        "pulse_open_fraction": float(pulse_opens.mean()),
                        "active_mse": measure(arm, probes, index, 0.5)["active_mse"],
                    }
                row["geometry_arms"] = geometry_arms
            if args.orthogonal_pretraining:
                overlaps = start.weights.T @ column
                overlaps[index] = 0
                row["max_abs_focal_overlap"] = float(np.max(np.abs(overlaps)))
            observations.append(row)
    return observations


def _orthogonalize_background(model: Autoencoder, index: int) -> None:
    column = model.weights[:, index].copy()
    squared_norm = column @ column
    if squared_norm > 0:
        overlap = column @ model.weights / squared_norm
        overlap[index] = 0
        model.weights -= np.outer(column, overlap)


def _run_trajectory(
    args: argparse.Namespace, rates: np.ndarray, seed: int, focal_rank: int | None = None,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((max(args.widths), args.features), dtype=np.float32)
    pretrained = {
        width: Autoencoder.from_standard_normal(draws, width, args.initial_scale, untied=args.untied)
        for width in args.widths
    }
    ranks = args.ranks if focal_rank is None else [focal_rank]
    index = None if focal_rank is None else focal_rank - 1
    masked_index = index if args.mask_pretrain_false_positives else None
    orthogonal_index = index if args.orthogonal_pretraining else None
    if orthogonal_index is not None:
        for model in pretrained.values():
            _orthogonalize_background(model, orthogonal_index)
    observations = []
    previous = 0
    for checkpoint in args.checkpoints or [args.pretrain_steps]:
        for _ in range(previous, checkpoint):
            batch = sample_features(rng, args.batch_size, rates, 0.5)
            for model in pretrained.values():
                model.step(batch, args.learning_rate, mask_absent=masked_index, mask_mixed_batch=True)
                if orthogonal_index is not None:
                    _orthogonalize_background(model, orthogonal_index)
        observations.extend(_at_checkpoint(args, rates, seed, checkpoint, pretrained, ranks))
        previous = checkpoint
    return observations


def _run_seed(args: argparse.Namespace, rates: np.ndarray, seed: int) -> list[dict]:
    if args.mask_pretrain_false_positives or args.orthogonal_pretraining:
        return [row for rank in args.ranks for row in _run_trajectory(args, rates, seed, rank)]
    return _run_trajectory(args, rates, seed)


def _summarize(rows: list[dict], ranks: list[int], widths: list[int]) -> dict:
    summary = {}
    for rank in ranks:
        summary[rank] = {}
        for width in widths:
            pairs = [row for row in rows if row["rank"] == rank and row["width"] == width]
            scores = [row["model"] for row in pairs]
            metrics = {"start_active_mse": mean(m["start"]["active_mse"] for m in scores)}
            for name in ("ordinary", "forced", "masked"):
                metrics[name] = {
                    "active_benefit": mean(m["sham"]["active_mse"] - m[name]["active_mse"] for m in scores),
                    "paired_response_benefit": mean(
                        m["sham"]["paired_active_response_mse"] - m[name]["paired_active_response_mse"]
                        for m in scores
                    ),
                    "gain_increase": mean(m[name]["gain"] - m["sham"]["gain"] for m in scores),
                    "absent_mse": mean(m[name]["absent_mse"] for m in scores),
                }
            summary[rank][width] = {
                "open_fraction": mean(r["pulse_open_fraction"] for r in pairs),
                **metrics,
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--widths", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--ranks", type=int, nargs="+", default=[104, 120])
    parser.add_argument("--mean-active", type=float, default=3)
    parser.add_argument("--skew", type=float, default=0.9)
    parser.add_argument("--initial-scale", type=float, default=0.34)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--pretrain-steps", type=int, default=2400)
    parser.add_argument("--checkpoints", type=int, nargs="+", help="additional pretraining steps to probe with gate swaps")
    parser.add_argument("--geometry", action="store_true", default=None, help="test spillover scaling and use geometry gate interventions")
    parser.add_argument("--geometry-common", type=int, help="number of most frequent inputs in the common-feature intervention, default 3")
    parser.add_argument(
        "--mask-pretrain-false-positives", action="store_true", default=None,
        help="omit only the focal output's loss on absent examples during pretraining, one trajectory per rank",
    )
    parser.add_argument("--untied", action="store_true", default=None,
                        help="train encoder and decoder independently from identical initial predictions")
    parser.add_argument("--orthogonal-pretraining", action="store_true", default=None,
                        help="keep the focal column orthogonal to the other columns until the pulse")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--law-draws", type=int, default=50_000)
    parser.add_argument("--pulse-step-size", type=float, default=0.06)
    parser.add_argument("--probe-count", type=int, default=4096)
    parser.add_argument("--seeds", type=int, default=0, help="ordinary SGD comparisons, zero for prediction only")
    parser.add_argument("--seed", type=int, default=71623)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.untied and args.orthogonal_pretraining:
        parser.error("orthogonal pretraining is defined for tied weights")
    if args.geometry:
        if args.untied:
            parser.error("geometry diagnostics are defined for tied weights")
        args.geometry_common = 3 if args.geometry_common is None else args.geometry_common
        if not 0 < args.geometry_common < args.features:
            parser.error("geometry-common must be positive and below the feature count")
    elif args.geometry_common is not None:
        parser.error("geometry-common requires --geometry")
    if any(not 0 < width < args.features for width in args.widths) or len(set(args.widths)) != len(args.widths):
        parser.error("provide distinct positive widths below the feature count")
    if any(not 1 <= rank <= args.features for rank in args.ranks) or len(set(args.ranks)) != len(args.ranks):
        parser.error("provide distinct ranks within the inventory")
    if not 0 < args.initial_scale < 1 or not 0 < args.learning_rate < 0.5:
        parser.error("use an initial scale in (0,1) and a learning rate in (0,0.5)")
    if min(args.pretrain_steps, args.seeds, args.seed) < 0:
        parser.error("step and seed counts must be nonnegative")
    if args.checkpoints is not None:
        if any(not 0 <= step <= args.pretrain_steps for step in args.checkpoints):
            parser.error("checkpoints must be between zero and the pretraining step count")
        args.checkpoints = sorted({*args.checkpoints, args.pretrain_steps})
    if min(args.batch_size, args.probe_count, args.law_draws - 1) < 1 or not (0 < args.pulse_step_size < math.inf):
        parser.error("provide positive batch, probe and pulse sizes and at least two law draws")
    rates = power_law_rates(args.features, args.mean_active, args.skew)
    initial = {rank: _initial_prediction(args, rates, rank) for rank in args.ranks}
    rows = [row for seed in range(args.seed, args.seed + args.seeds) for row in _run_seed(args, rates, seed)]
    final_rows = [row for row in rows if row.get("checkpoint", args.pretrain_steps) == args.pretrain_steps]
    result = {
        "config": {k: v for k, v in vars(args).items() if k != "output" and v is not None},
        "gaussian_initialization": initial,
        "measurements": _summarize(final_rows, args.ranks, args.widths) if final_rows else {},
    }
    if args.checkpoints is not None and rows:
        result["checkpoint_measurements"] = {
            step: _summarize([row for row in rows if row["checkpoint"] == step], args.ranks, args.widths)
            for step in args.checkpoints
        }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**result, "runs": rows}, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
