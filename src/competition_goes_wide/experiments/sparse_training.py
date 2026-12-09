"""Compare the sparse SGD limit to the full autoencoder on recurring inputs."""

import argparse
import gzip
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np

from ..data import sample_features
from ..model import Autoencoder
from ..sparse_training_limit import SparseTrainingLimit


COMMON_RATES = (0.8, 0.65, 0.4)
BATCH_SIZE = 4
TRAIN_STEPS = 16
GAP_STEPS = 4
STEP_SIZE = 0.06
INITIAL_SCALE = 0.34
MATCHED_BENEFIT = 0.035
PROBE_COUNT = 1024


def _projection(model: Autoencoder | SparseTrainingLimit, index: int) -> np.ndarray:
    return model.weights.T @ model.weights[:, index]


def _active_error(model: Autoencoder | SparseTrainingLimit, probes: np.ndarray, index: int) -> float:
    logits = probes @ _projection(model, index) + model.bias[index]
    return float(np.mean((np.maximum(logits, 0) - probes[:, index])**2))


def _false_output(model: Autoencoder | SparseTrainingLimit, probes: np.ndarray, index: int) -> float:
    overlaps = _projection(model, index)
    overlaps[index] = 0
    return float(np.maximum(probes @ overlaps + model.bias[index], 0).mean())


def _pulse_pair(model, sham, pulse, step_size):
    pair = deepcopy(model), deepcopy(model)
    for arm, examples in zip(pair, (sham, pulse), strict=True):
        arm.step(examples, step_size)
    return pair


def _probe_pair(pair, probes, index):
    control, exposed = (_active_error(m, probes, index) for m in pair)
    return control - exposed


def _compare(model, train, sham, pulse, gap, fitting, holdout, index, width):
    for examples in train:
        model.step(examples, STEP_SIZE)
    gate = float(np.mean(pulse @ _projection(model, index) + model.bias[index] > 0))
    # The dormant output distribution predicts the bias of any feature that
    # remained absent during pretraining, in units of 1 / sqrt(width).
    if isinstance(model, SparseTrainingLimit):
        scaled_bias = float(model.output_bias.mean())
    else:
        dormant = ~np.any(train, axis=(0, 1))
        scaled_bias = float(np.sqrt(width) * model.bias[dormant].mean())
    pulse_pair = _pulse_pair(model, sham, pulse, STEP_SIZE)
    acquisition = _probe_pair(pulse_pair, holdout, index)
    result = {"gate": gate, "acquisition": acquisition, "scaled_pretrain_bias": scaled_bias}
    if _probe_pair(pulse_pair, fitting, index) < MATCHED_BENEFIT:
        return {**result, "retention": None}

    low, high = 0.0, STEP_SIZE
    for _ in range(12):
        step_size = (low + high) / 2
        pair = _pulse_pair(model, sham, pulse, step_size)
        if _probe_pair(pair, fitting, index) < MATCHED_BENEFIT:
            low = step_size
        else:
            high = step_size
    initial = _probe_pair(pair, holdout, index)
    false_output_increase = _false_output(pair[1], holdout, index) - _false_output(pair[0], holdout, index)
    for examples in gap:
        for arm in pair:
            arm.step(examples, STEP_SIZE)
    final = _probe_pair(pair, holdout, index)
    return {**result, "retention": {
        "initial": initial, "final": final, "pulse_step": step_size,
        "false_output_increase": false_output_increase,
    }}


def _run_seed(features: int, particles: int, seed: int) -> list[dict]:
    widths = (features // 8, features // 4, features // 2)
    focal = len(COMMON_RATES)
    rates = np.full(features, (3 - sum(COMMON_RATES)) / (features - focal - 1))
    rates[:focal] = COMMON_RATES
    rates[focal] = 0  # Conditional on the rare input being absent outside the pulse.
    rng = np.random.default_rng(seed)
    train_count = TRAIN_STEPS * BATCH_SIZE
    train = sample_features(rng, train_count, rates, 0.5).reshape(TRAIN_STEPS, BATCH_SIZE, features)
    sham = sample_features(rng, BATCH_SIZE, rates, 0.5)
    pulse = sham.copy()
    pulse[:, focal] = rng.uniform(0.5, 1, BATCH_SIZE)
    gap = sample_features(rng, GAP_STEPS * BATCH_SIZE, rates, 0.5).reshape(GAP_STEPS, BATCH_SIZE, features)
    probes = sample_features(rng, 2 * PROBE_COUNT, rates, 0.5)
    probes[:, focal] = rng.uniform(0.5, 1, len(probes))
    fitting, holdout = np.split(probes, 2)
    support = np.flatnonzero(
        np.any(train, axis=(0, 1)) | np.any(pulse, axis=0) | np.any(gap, axis=(0, 1))
        | (np.arange(features) <= focal)
    )
    train_inputs = train[..., support]
    gap_inputs = gap[..., support]
    # On a fresh probe, the diffuse tail contributions vanish in the limit.
    limit_fitting = fitting[:, support].copy()
    limit_holdout = holdout[:, support].copy()
    limit_fitting[:, support > focal] = 0
    limit_holdout[:, support > focal] = 0
    draws = rng.standard_normal((max(widths), features), dtype=np.float32)
    rows = []
    for width in widths:
        finite = Autoencoder.from_standard_normal(draws, width, INITIAL_SCALE)
        limit = SparseTrainingLimit(len(support), features / width, INITIAL_SCALE**2, particles, seed + 91733)
        rows.append({
            "seed": seed,
            "width": width,
            "used_features": len(support),
            "observed": _compare(finite, train, sham, pulse, gap, fitting, holdout, focal, width),
            "limit": _compare(limit, train_inputs, sham[:, support], pulse[:, support],
                              gap_inputs, limit_fitting, limit_holdout, focal, width),
        })
    return rows


def run(features: int, particles: int, seeds: int, seed: int) -> dict:
    rows = [row for s in range(seed, seed + seeds) for row in _run_seed(features, particles, s)]
    unmatched_seeds = {r["seed"] for r in rows
                       if any(r[a]["retention"] is None for a in ("observed", "limit"))}
    summary = {}
    for width in (features // 8, features // 4, features // 2):
        group = [r for r in rows if r["width"] == width]
        summary[width] = {"matched_pairs": seeds - len(unmatched_seeds)}
        for method in ("observed", "limit"):
            paired = [r[method]["retention"] for r in group if r["seed"] not in unmatched_seeds]
            initial = mean(d["initial"] for d in paired) if paired else None
            final = mean(d["final"] for d in paired) if paired else None
            summary[width][method] = {
                "gate": mean(r[method]["gate"] for r in group),
                "acquisition": mean(r[method]["acquisition"] for r in group),
                "scaled_pretrain_bias": mean(r[method]["scaled_pretrain_bias"] for r in group),
                "initial": initial, "final": final,
                "retained": final / initial if initial and initial > 0 else None,
                "false_output_increase": mean(d["false_output_increase"] for d in paired) if paired else None,
            }
    return {
        "features": features, "particles": particles, "seeds": seeds, "first_seed": seed,
        "common_rates": COMMON_RATES, "batch_size": BATCH_SIZE, "train_steps": TRAIN_STEPS,
        "gap_steps": GAP_STEPS, "step_size": STEP_SIZE, "initial_scale": INITIAL_SCALE,
        "matched_benefit": MATCHED_BENEFIT, "probe_count": PROBE_COUNT, "summary": summary, "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=2048)
    parser.add_argument("--particles", type=int, default=4096)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=86707)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.features < 128 or args.features % 8 or args.particles < 256 or args.seeds < 1 or args.seed < 0:
        parser.error("use an inventory divisible by eight, at least 256 particles, and positive seed count")
    result = run(args.features, args.particles, args.seeds, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
