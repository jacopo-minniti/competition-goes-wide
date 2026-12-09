# Competition Goes Wide

We study how width changes competition between sparse, co-active features during learning. The current implementation is a tied ReLU autoencoder trained with minibatch SGD.

- [Research objectives](docs/objectives.md) and [model](docs/modeling.md)
- [Theorems and proofs](docs/theory/README.md)
- [Experiments and reproduction](docs/experiments/README.md)
- [Manuscript outline](manuscript/outline.tex) · [Huang et al.](https://arxiv.org/abs/2605.29548)

## Run a smoke check

The project uses Python 3.15 and NumPy. Install with `uv sync`, then run the short paired exposure and absence check.

```sh
uv run competition-goes-wide retention --widths 24 48 --seeds 1 --pretrain-steps 64 --gap-steps 8
```

With Python 3.15 and NumPy already installed, the same check runs directly from the source tree.

```sh
PYTHONPATH=src python3 -m competition_goes_wide retention --widths 24 48 --seeds 1 --pretrain-steps 64 --gap-steps 8
```

## Build the outline

Run from `manuscript/` with TeX Live on `PATH`.

```sh
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build outline.tex
```
