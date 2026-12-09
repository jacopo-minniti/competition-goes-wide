# Research workflow

- Before proposing, analyzing, or implementing a model, read [docs/objectives.md](docs/objectives.md), [docs/modeling.md](docs/modeling.md), and [docs/checks.md](docs/checks.md).
- Explain model changes in terms of the research question. Keep multiple active features and freely evolving learned directions in the main setting. Label simplified cases and interventions with the assumptions they change.
- Record proofs in [docs/theory/](docs/theory/) and ordinary training comparisons, controls, and commands in [docs/experiments/](docs/experiments/). State which model variant, initialization, optimizer, loss normalization, and controls each result uses. Label hypotheses, local results, and pilot measurements explicitly.
- Prioritize predictions from the model, data, initialization, and training schedule. Use measured run statistics for diagnostics, with lower priority for results that require them as inputs.
- Keep the main training assumptions in theorems about ordinary training. Justify any added conditions. If no satisfying theorem follows, say so and record the strongest valid partial result and the obstacle. [Derivation standards](docs/checks.md#what-makes-a-satisfying-derivation)
- Put reusable modeling and experiment code under [src/competition_goes_wide/](src/competition_goes_wide/). When changing experiment code, run the README smoke command and update the run instructions if the interface changes. Preserve recorded pilot settings when adding variants.
