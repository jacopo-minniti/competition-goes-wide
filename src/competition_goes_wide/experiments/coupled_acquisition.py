"""Forecast acquisition from Gaussian initialization and the input rates."""

import argparse
import gzip
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..protocols import exposure_examples
from ..data import power_law_rates, sample_amplitudes, sample_features
from ..model import Autoencoder
from ..metrics import measure
from ..reference import population_step


@dataclass
class CoupledHead:
    """Evolve common and focal directions, freezing tail angles outside their span."""

    head: np.ndarray
    tail: np.ndarray
    residual_directions: np.ndarray

    @classmethod
    def from_initialization(cls, weights: np.ndarray, head: np.ndarray) -> CoupledHead:
        tail = np.setdiff1d(np.arange(weights.shape[1]), head)
        basis, _ = np.linalg.qr(weights[:, head], mode="complete")
        residual = basis[:, len(head):].T @ weights[:, tail]
        residual /= np.linalg.norm(residual, axis=0)
        return cls(head, tail, residual)

    def project(self, model: Autoencoder) -> None:
        """Preserve the head, its overlaps with the tail, and every column norm."""
        weights = model.weights
        basis, _ = np.linalg.qr(weights[:, self.head], mode="reduced")
        projected = basis.T @ weights
        remaining_sq = (weights[:, self.tail] ** 2).sum(axis=0) - (projected[:, self.tail] ** 2).sum(axis=0)
        weights[:len(self.head)] = projected
        weights[len(self.head):, self.head] = 0
        weights[len(self.head):, self.tail] = self.residual_directions * np.sqrt(np.maximum(remaining_sq, 0))


class PopulationBatches:
    """Sample the background law and integrate the two focal masks by strata."""

    def __init__(
        self, rates: np.ndarray, focal: np.ndarray, background_draws: int, active_draws: int, seed: int,
    ):
        self.rng = np.random.default_rng(np.random.SeedSequence([401177, seed]))
        self.rates = rates.copy()
        self.rates[focal] = 0
        self.strata = []
        for mask in itertools.product((False, True), repeat=len(focal)):
            present = np.asarray(mask, dtype=bool)
            mass = np.prod(np.where(present, rates[focal], 1 - rates[focal]))
            count = active_draws if present.any() else background_draws
            if mass > 0:
                self.strata.append((focal[present], count, np.full(count, mass / count)))
        self.weights = np.concatenate([weights for _, _, weights in self.strata])

    def draw(self) -> np.ndarray:
        examples = sample_features(self.rng, len(self.weights), self.rates, 0.5).astype(float)
        offset = 0
        for present, count, _ in self.strata:
            if present.size:
                examples[offset:offset + count, present] = sample_amplitudes(self.rng, (count, len(present)), 0.5)
            offset += count
        return examples


def evaluate_pulse(
    model: Autoencoder, rank: int, pulse: np.ndarray, sham: np.ndarray, probes: np.ndarray, step: float,
) -> dict:
    index = rank - 1
    exposed, control = model.copy(), model.copy()
    exposed.step(pulse, step)
    control.step(sham, step)
    exposed_error = measure(exposed, probes, index, 0.5)["active_mse"]
    control_error = measure(control, probes, index, 0.5)["active_mse"]
    return {
        "active_benefit": control_error - exposed_error,
        "exposed_mse": exposed_error,
        "sham_mse": control_error,
        "pulse_open_fraction": float(np.mean(model.logits(pulse)[:, index] > 0)),
        "start": measure(model, probes, index, 0.5),
    }


def run_seed(args: argparse.Namespace, rates: np.ndarray, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((max(args.widths), len(rates)), dtype=np.float32)
    focal = np.asarray(args.ranks) - 1
    common = np.argsort(-rates, kind="stable")[:args.common]
    head = np.union1d(common, focal)
    integration = PopulationBatches(rates, focal, args.background_draws, args.active_draws, seed)
    evaluation = {rank: exposure_examples(rates, seed, rank, 128, args.probes) for rank in args.ranks}
    models = {}
    projections = {}
    for width in args.widths:
        initial = Autoencoder.from_standard_normal(draws, width, args.initial_scale)
        models[width] = {index: initial.copy() for index in (None, *focal)}
        if not args.full:
            projections[width] = CoupledHead.from_initialization(initial.weights, head)
    results = []
    prior = 0
    for checkpoint in args.checkpoints:
        for _ in range(prior, checkpoint, args.stride):
            examples = integration.draw()
            for width, arms in models.items():
                for index, model in arms.items():
                    population_step(model, examples, integration.weights, args.step_size * args.stride, index)
                    if not args.full:
                        projections[width].project(model)
        for width, arms in models.items():
            for rank in args.ranks:
                for name, index in (("ordinary", None), ("masked", rank - 1)):
                    record = evaluate_pulse(arms[index], rank, *evaluation[rank], args.step_size)
                    results.append({"seed": seed, "width": width, "rank": rank, "checkpoint": checkpoint,
                                    "arm": name, **record})
        prior = checkpoint
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=int, default=128)
    parser.add_argument("--widths", type=int, nargs="+", default=[24, 48, 96])
    parser.add_argument("--ranks", type=int, nargs="+", default=[104, 120])
    parser.add_argument("--skew", type=float, required=True)
    parser.add_argument("--mean-active", type=float, default=3)
    parser.add_argument("--initial-scale", type=float, default=0.34)
    parser.add_argument("--step-size", type=float, default=0.06)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[0, 48, 128, 512, 1024, 2400])
    parser.add_argument("--stride", type=int, default=4, help="ordinary SGD steps represented by one population step")
    parser.add_argument("--common", type=int, default=8, help="number of common features in the coupled head, in addition to focal ranks")
    parser.add_argument("--full", action="store_true", help="use fully coupled population updates as a reference")
    parser.add_argument("--background-draws", type=int, default=384)
    parser.add_argument("--active-draws", type=int, default=32, help="draws per stratum with a focal input present")
    parser.add_argument("--probes", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=71623)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.widths) < 1 or max(args.widths) > args.features or len(set(args.widths)) != len(args.widths):
        parser.error("widths must be distinct and between one and the feature count")
    if len(args.ranks) > 2 or len(set(args.ranks)) != len(args.ranks) or not all(1 <= r <= args.features for r in args.ranks):
        parser.error("use one or two distinct focal ranks within the inventory")
    if args.common < 1 or (not args.full and len(set(range(1, args.common + 1)) | set(args.ranks)) >= min(args.widths)):
        parser.error("the common and focal head must be smaller than the narrowest width")
    if min(args.stride, args.background_draws, args.active_draws, args.probes, args.seeds) < 1 or args.seed < 0:
        parser.error("draw counts, stride, probes, and seeds must be positive, with a nonnegative starting seed")
    if not 0 < args.step_size * args.stride < 0.5 or not 0 < args.initial_scale < 1:
        parser.error("use an integration step in (0,0.5) and an initial scale in (0,1)")
    if any(t < 0 or t % args.stride for t in args.checkpoints):
        parser.error("checkpoints must be nonnegative multiples of the stride")
    args.checkpoints = sorted(set(args.checkpoints))
    rates = power_law_rates(args.features, args.mean_active, args.skew)
    rows = [row for seed in range(args.seed, args.seed + args.seeds) for row in run_seed(args, rates, seed)]
    result = {"config": {k: v for k, v in vars(args).items() if k != "output"}, "runs": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".gz":
        with gzip.open(args.output, "wt", encoding="utf-8") as file:
            json.dump(result, file, allow_nan=False, separators=(",", ":"))
    else:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
