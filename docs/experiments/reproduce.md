# Reproduce the experiments

Run from the repository root with Python 3.15 and NumPy. The commands use `uv run python`. With NumPy already installed, use `PYTHONPATH=src python3` in its place. Archives in [`data/`](data/) record the run settings and seed-level comparisons. Commands write new outputs under ignored `runs/`.

## Acquisition

Use `--skew 0.9` for the less skewed profile and append `--mask-pretrain-false-positives` to the history command for either matched control. For the untied masked control combine `--untied` and `--mask-pretrain-false-positives`. The focal orthogonality intervention runs with tied weights. Use `--skew 2` and the steep archives for the steep coupled forecast.

```sh
uv run python -m competition_goes_wide.experiments.acquisition --skew 2 --seeds 16 --output runs/acquisition-gate-steep.json
uv run python -m competition_goes_wide.experiments.acquisition --skew 2 --seeds 16 --checkpoints 0 1 4 8 16 24 32 48 64 96 128 192 256 384 512 768 1024 1536 2048 --output runs/acquisition-history-steep.json
uv run python -m competition_goes_wide.experiments.acquisition --skew 2 --seeds 16 --checkpoints 0 48 128 512 1024 --orthogonal-pretraining --output runs/acquisition-orthogonal-steep.json
uv run python -m competition_goes_wide.experiments.acquisition --skew 2 --seeds 16 --checkpoints 0 48 128 512 1024 --untied --output runs/acquisition-untied-steep.json
uv run python -m competition_goes_wide.experiments.coupled_acquisition --skew 0.9 --full --output runs/coupled-acquisition-full-standard.json.gz
uv run python -m competition_goes_wide.experiments.compare_acquisition --forecast runs/coupled-acquisition-full-standard.json.gz --ordinary docs/experiments/data/acquisition-history-standard.json.gz --masked docs/experiments/data/acquisition-history-no-false-positive-standard.json.gz
```

## Width law

The split checks use the same common scale at both inventories. The late-pulse check uses `--slow-target 0.99 --pulse-step-size 0.03`. For the larger rate spread, add `--rates 0.8 0.5 0.2 0.05` to the 128-feature command. The population certificate recomputes its enclosure from the distribution and initialization.

```sh
uv run python -m competition_goes_wide.experiments.common_basin_certificate
uv run python -m competition_goes_wide.experiments.split_initialization --common-initial-scale 0.34 --fast-target 0.5 --slow-target 0.9 --output runs/split-init-128.json.gz
uv run python -m competition_goes_wide.experiments.split_initialization --features 256 --widths 48 96 192 --initial-scale 0.04949747468305833 --common-initial-scale 0.34 --fast-target 0.5 --slow-target 0.9 --output runs/split-init-256.json.gz
```

For the transfer comparison run both `forecast` and `sgd` in place of `--kind forecast`, and name the outputs accordingly. The plotter defaults to the archived results and requires Matplotlib.

```sh
uv run python -m competition_goes_wide.experiments.slow_wave_transfer --kind forecast --skew 2 --targets 0.003 0.0006 --output runs/slow-wave-transfer-steep-forecast.json.gz
uv run python -m competition_goes_wide.experiments.slow_wave_transfer --kind forecast --skew 0.9 --stride 1 --output runs/slow-wave-transfer-standard-forecast.json.gz
PYTHONPATH=src python3 -m competition_goes_wide.experiments.plot_slow_wave_transfer --figure runs/slow-wave-transfer.png
```

## Retention

Append `--untied` for the same matched-benefit procedure with separate encoder and decoder weights.

```sh
uv run python -m competition_goes_wide.experiments.matched_retention --output runs/matched-retention.json
uv run python -m competition_goes_wide.experiments.matched_retention --skew 2 --checkpoints 1 4 8 18 24 32 64 128 --output runs/matched-retention-steep.json
```

## Sparse training

Reproduce the larger inventory by replacing `--features 1024` with `--features 4096`.

```sh
uv run python -m competition_goes_wide.experiments.sparse_training --features 1024 --particles 4096 --seeds 10 --output runs/sparse-training-limit-1024.json.gz
```
