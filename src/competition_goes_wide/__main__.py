"""Run the sparse-feature experiments from the command line."""

import argparse
import json
from pathlib import Path

from .experiments.retention import RetentionConfig, run_retention


def main() -> None:
    parser = argparse.ArgumentParser(description="Sparse-feature autoencoder experiments")
    subcommands = parser.add_subparsers(dest="experiment", required=True)
    retention = subcommands.add_parser(
        "retention", help="run the paired rare-feature exposure and gap experiment"
    )
    defaults = RetentionConfig()
    retention.add_argument("--features", type=int, default=defaults.features)
    retention.add_argument("--widths", type=int, nargs="+", default=defaults.widths)
    retention.add_argument("--mean-active", type=float, default=defaults.mean_active)
    retention.add_argument("--skew", type=float, default=defaults.skew)
    retention.add_argument("--active-min", type=float, default=defaults.active_min)
    retention.add_argument("--rare-rank", type=int, default=defaults.rare_rank)
    retention.add_argument("--pretrain-steps", type=int, default=defaults.pretrain_steps)
    retention.add_argument("--exposure-steps", type=int, default=defaults.exposure_steps)
    retention.add_argument("--gap-steps", type=int, default=defaults.gap_steps)
    retention.add_argument("--batch-size", type=int, default=defaults.batch_size)
    retention.add_argument("--probe-count", type=int, default=defaults.probe_count)
    retention.add_argument("--seeds", type=int, default=defaults.seeds, help="number of paired seeds")
    retention.add_argument("--seed", type=int, default=defaults.seed, help="first paired seed")
    retention.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    retention.add_argument("--initial-scale", type=float, default=defaults.initial_scale)
    retention.add_argument("--output", type=Path, help="save full configuration and results as JSON")

    options = vars(parser.parse_args())
    options.pop("experiment")
    output = options.pop("output")
    options["widths"] = tuple(options["widths"])
    try:
        result = run_retention(RetentionConfig(**options))
    except ValueError as exc:
        retention.error(str(exc))

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
