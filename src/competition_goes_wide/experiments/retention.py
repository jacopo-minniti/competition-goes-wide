"""Paired exposure and gap experiment, with an absence-loss intervention."""

from dataclasses import asdict, dataclass

import numpy as np

from ..data import power_law_rates, sample_amplitudes, sample_features
from ..metrics import measure
from ..model import Autoencoder


@dataclass(frozen=True)
class RetentionConfig:
    features: int = 128
    widths: tuple[int, ...] = (24, 48, 96)
    mean_active: float = 3.0
    skew: float = 0.9
    active_min: float = 0.0
    rare_rank: int = 104
    pretrain_steps: int = 2400
    exposure_steps: int = 10
    gap_steps: int = 128
    batch_size: int = 128
    probe_count: int = 4096
    seeds: int = 10
    seed: int = 57629
    learning_rate: float = 0.06
    initial_scale: float = 0.34

    def __post_init__(self) -> None:
        if not self.widths or len(set(self.widths)) != len(self.widths):
            raise ValueError("provide distinct bottleneck widths")
        if any(not 0 < width < self.features for width in self.widths):
            raise ValueError("bottleneck widths must be positive and below feature count")
        if not 1 <= self.rare_rank <= self.features:
            raise ValueError("rare rank must be between 1 and feature count")
        if not 0 <= self.active_min < 1:
            raise ValueError("minimum active amplitude must lie in [0, 1)")
        if min(self.pretrain_steps, self.gap_steps, self.seed) < 0:
            raise ValueError("pretrain steps, gap steps, and first seed must be nonnegative")
        if min(self.exposure_steps, self.batch_size, self.probe_count, self.seeds) <= 0:
            raise ValueError("exposure steps, batch size, probe count, and seeds must be positive")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if not np.isfinite(self.initial_scale) or self.initial_scale <= 0:
            raise ValueError("initial scale must be finite and positive")


def _run_seed(config: RetentionConfig, rates: np.ndarray, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    target = config.rare_rank - 1
    draws = rng.standard_normal((max(config.widths), config.features), dtype=np.float32)
    baseline = {
        width: Autoencoder.from_standard_normal(draws, width, config.initial_scale)
        for width in config.widths
    }
    for _ in range(config.pretrain_steps):
        batch = sample_features(rng, config.batch_size, rates, config.active_min)
        for model in baseline.values():
            model.step(batch, config.learning_rate)

    probes = sample_features(rng, config.probe_count, rates, config.active_min)
    probes[:, target] = sample_amplitudes(rng, len(probes), config.active_min)
    controls = {width: model.copy() for width, model in baseline.items()}
    for _ in range(config.exposure_steps):
        absent = sample_features(rng, config.batch_size, rates, config.active_min)
        absent[:, target] = 0
        present = absent.copy()
        present[:, target] = sample_amplitudes(rng, len(present), config.active_min)
        for width in config.widths:
            baseline[width].step(present, config.learning_rate)
            controls[width].step(absent, config.learning_rate)

    arms = {
        width: {
            "ordinary": (baseline[width], controls[width]),
            "masked": (baseline[width].copy(), controls[width].copy()),
        }
        for width in config.widths
    }

    def probe_width(width: int) -> dict:
        return {
            arm: {
                "exposed": measure(exposed, probes, target, config.active_min),
                "control": measure(control, probes, target, config.active_min),
            }
            for arm, (exposed, control) in arms[width].items()
        }

    post = {width: probe_width(width) for width in config.widths}
    for _ in range(config.gap_steps):
        absent = sample_features(rng, config.batch_size, rates, config.active_min)
        absent[:, target] = 0
        for width_arms in arms.values():
            for model in width_arms["ordinary"]:
                model.step(absent, config.learning_rate)
            for model in width_arms["masked"]:
                model.step(absent, config.learning_rate, mask_absent=target)

    return [
        {"seed": seed, "width": width, "post_exposure": post[width], "post_gap": probe_width(width)}
        for width in config.widths
    ]


def _summarize_width(runs: list[dict]) -> dict:
    summary = {}
    for arm in ("ordinary", "masked"):
        metrics = {}
        for metric in ("active_mse", "on_off_response_mse", "paired_active_response_mse"):
            initial, remaining = (
                float(np.mean([
                    row[stage][arm]["control"][metric] - row[stage][arm]["exposed"][metric]
                    for row in runs
                ]))
                for stage in ("post_exposure", "post_gap")
            )
            metrics[metric] = {
                "initial_benefit": initial,
                "remaining_benefit": remaining,
                "fraction_retained": remaining / initial if initial > 0 else None,
            }
        metrics["post_gap_absent_mse"] = float(np.mean([
            row["post_gap"][arm]["exposed"]["absent_mse"] for row in runs
        ]))
        summary[arm] = metrics
    return summary


def run_retention(config: RetentionConfig) -> dict:
    rates = power_law_rates(config.features, config.mean_active, config.skew)
    if rates[config.rare_rank - 1] >= 1:
        raise ValueError("the probed feature must have a nonzero chance of natural absence")
    runs = [
        row
        for seed in range(config.seed, config.seed + config.seeds)
        for row in _run_seed(config, rates, seed)
    ]
    return {
        "config": asdict(config),
        "rare_probability": float(rates[config.rare_rank - 1]),
        "summary": {
            width: _summarize_width([row for row in runs if row["width"] == width])
            for width in config.widths
        },
        "runs": runs,
    }
