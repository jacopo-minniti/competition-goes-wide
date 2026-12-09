"""Score saved acquisition forecasts against paired SGD controls."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _key(row: dict) -> tuple:
    return tuple(row[name] for name in ("checkpoint", "seed", "rank", "width"))


def _scores(row: dict) -> tuple[float, float]:
    if "arm" in row:
        return row["active_benefit"], row["pulse_open_fraction"]
    models = row["model"]
    return models["sham"]["active_mse"] - models["ordinary"]["active_mse"], row["pulse_open_fraction"]


def compare(forecast: dict, ordinary: dict, masked: dict) -> dict:
    config = forecast["config"]
    for reference in (ordinary, masked):
        for field in ("features", "mean_active", "skew", "initial_scale"):
            if config[field] != reference["config"][field]:
                raise ValueError(f"different {field} in forecast and reference")
        for field in ("learning_rate", "pulse_step_size"):
            if config["step_size"] != reference["config"][field]:
                raise ValueError(f"different {field} in forecast and reference")
        if reference["config"]["batch_size"] != 128 or reference["config"]["probe_count"] != config["probes"]:
            raise ValueError("different pulse or probe counts in forecast and reference")
    if ordinary["config"].get("mask_pretrain_false_positives") or not masked["config"].get("mask_pretrain_false_positives"):
        raise ValueError("provide the ordinary SGD archive first and the masked archive second")
    seeds = range(config["seed"], config["seed"] + config["seeds"])
    widths = sorted(config["widths"])
    ranks = config["ranks"]
    observed = {
        (_key(row), arm): _scores(row)
        for arm, dataset in (("ordinary", ordinary), ("masked", masked))
        for row in dataset["runs"]
    }
    predicted = {(_key(row), row["arm"]): _scores(row) for row in forecast["runs"]}
    arms = ("ordinary", "masked")
    boot = np.random.default_rng(20261208).integers(len(seeds), size=(10000, len(seeds)))
    results = {}
    for step in config["checkpoints"]:
        keys = [((step, seed, rank, width), arm) for seed in seeds for rank in ranks for width in widths for arm in arms]
        shape = (len(seeds), len(ranks), len(widths), len(arms), 2)
        prediction = np.array([predicted[key] for key in keys]).reshape(shape)
        measurement = np.array([observed[key] for key in keys]).reshape(shape)
        gaps = []
        for values in (prediction, measurement):
            width_gap = (values[:, :, -1, :, 0] - values[:, :, 0, :, 0]).mean(axis=1)
            gaps.append(np.column_stack((width_gap, width_gap[:, 0] - width_gap[:, 1])))
        errors = gaps[0] - gaps[1]
        results[step] = {
            "forecast_mean_by_width": prediction.mean(axis=(0, 1)).tolist(),
            "sgd_mean_by_width": measurement.mean(axis=(0, 1)).tolist(),
            "forecast_gaps": gaps[0].mean(axis=0).tolist(),
            "sgd_gaps": gaps[1].mean(axis=0).tolist(),
            "paired_gap_error_interval": np.quantile(errors[boot].mean(axis=1), [.025, .975], axis=0).T.tolist(),
        }
    return {"widths": widths, "ranks": ranks, "arms": arms, "measures": ["active_benefit", "pulse_open_fraction"],
            "gap_measures": [*arms, "ordinary_minus_masked"], "checkpoints": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--ordinary", type=Path, required=True)
    parser.add_argument("--masked", type=Path, required=True)
    args = parser.parse_args()
    result = compare(load(args.forecast), load(args.ordinary), load(args.masked))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
