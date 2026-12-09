"""Summarize paired power-law checks and render the matched-reconstruction comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from .compare_acquisition import load


MEASURES = ("centered_cutoff", "supervision", "acquisition_benefit", "centered_sd", "bias", "gain",
            "unadapted_cutoff", "common_loss", "step", "tail_activations", "focal_exposures")


def summarize(dataset):
    config = dataset["configuration"]
    widths = sorted(config["widths"])
    ranks = config["ranks"]
    stages = {}
    for row in dataset["rows"]:
        stages.setdefault(row["stage"], {})[row["seed"], row["rank"], row["width"]] = row
    result = {}
    for stage, rows in stages.items():
        seeds = sorted({seed for seed, _, _ in rows if all((seed, rank, width) in rows
                       for rank in ranks for width in widths)})
        if not seeds:
            continue
        records = [[[rows[seed, rank, width] for width in widths] for rank in ranks] for seed in seeds]
        measures = [key for key in MEASURES if key in records[0][0][0]]
        bootstrap = np.random.default_rng(20261209).integers(len(seeds), size=(10000, len(seeds)))
        summary = {"paired_seeds": len(seeds)}
        for key in measures:
            values = np.array([[[row[key] for row in rank] for rank in seed] for seed in records]).mean(axis=1)
            gap = values[:, -1] - values[:, 0]
            summary[key] = {
                "means": values.mean(axis=0).tolist(),
                "intervals": np.quantile(values[bootstrap].mean(axis=1), [.025, .975], axis=0).tolist(),
                "wide_minus_narrow": float(gap.mean()),
                "gap_interval": np.quantile(gap[bootstrap].mean(axis=1), [.025, .975]).tolist(),
            }
        result[stage] = summary
    return result


def plot(summary, widths, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter, PercentFormatter

    actual_color, replay_color, unadapted_color = "#22666e", "#ad501e", "#535866"
    plt.rcParams.update({"font.size": 11, "text.color": "#18242f", "axes.labelcolor": "#18242f",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.color": "#384856", "ytick.color": "#384856"})
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True)
    panels = (
        ("centered_cutoff", "False-positive cutoff", "Threshold above mean score"),
        ("supervision", "Available rare supervision", "Amplitude-weighted fraction"),
        ("acquisition_benefit", "One-exposure acquisition", "Decrease in active MSE"),
    )
    for row, (profile, label) in enumerate((("steep", "Steep rates (exponent 2)"),
                                            ("standard", "Less skewed rates (exponent 0.9)"))):
        stage = "loss=0.003"
        prediction = summary[profile]["forecast"][stage]
        observation = summary[profile]["sgd"][stage]
        for col, (metric, heading, unit) in enumerate(panels):
            ax = axes[row, col]
            observed = observation[metric]
            ax.fill_between(widths, *observed["intervals"], color=actual_color, alpha=.15, linewidth=0)
            ax.plot(widths, observed["means"], "o-", color=actual_color, linewidth=2, zorder=3)
            ax.plot(widths, prediction[metric]["means"], "s--", color=replay_color, linewidth=1.8,
                    markersize=4, zorder=2)
            if metric == "centered_cutoff":
                ax.plot(widths, prediction["unadapted_cutoff"]["means"], ":", color=unadapted_color, linewidth=2)
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            elif metric == "supervision":
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_ylim(0, 1.02)
            ax.set_ylabel(unit, fontsize=9.5)
            ax.grid(axis="y", color="#e4e9ec")
            ax.set_axisbelow(True)
            ax.set_xticks(widths)
            if row == 0:
                ax.set_title(heading, loc="left", weight="bold", pad=25)
            else:
                ax.set_xlabel("Hidden width")
            if col == 0:
                ax.text(0, 1.055, label, transform=ax.transAxes, ha="left", va="bottom", weight="bold",
                        fontsize=9.5, color="#384856")
    figure.text(.068, .960, "Which width predictions survive ordinary training?", fontsize=18, weight="bold")
    figure.text(.069, .923, "Same reconstruction target for the three most frequent features", fontsize=11)
    legend = [
        Line2D([0], [0], color=actual_color, marker="o", lw=2, label="Ordinary SGD (95% intervals)"),
        Line2D([0], [0], color=replay_color, marker="s", linestyle="--", label="Absence-only forecast"),
        Line2D([0], [0], color=unadapted_color, linestyle=":", lw=2, label="Gaussian cutoff forecast"),
    ]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(.54, .017), ncol=3, frameon=False)
    figure.subplots_adjust(left=.085, right=.985, bottom=.15, top=.818, hspace=.46, wspace=.34)
    output.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/experiments/data"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    summary = {}
    widths = None
    for profile in ("steep", "standard"):
        datasets = {kind: load(args.data / f"slow-wave-transfer-{profile}-{kind}.json.gz")
                    for kind in ("forecast", "sgd")}
        configs = [{key: value for key, value in dataset["configuration"].items() if key != "kind"}
                   for dataset in datasets.values()]
        if configs[0] != configs[1]:
            raise ValueError(f"different configurations for the {profile} comparison")
        profile_widths = sorted(configs[0]["widths"])
        if widths is not None and widths != profile_widths:
            raise ValueError("different widths across the two profiles")
        widths = profile_widths
        summary[profile] = {kind: summarize(dataset) for kind, dataset in datasets.items()}
    if args.figure is not None:
        plot(summary, widths, args.figure)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
