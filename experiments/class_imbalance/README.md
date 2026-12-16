# Class imbalance

This benchmark compares VarEOT, U-LightOT, and SU-VarEOT on two-component Gaussian mixtures. The published comparisons use seeds 42, 43, and 44.

## Replay saved results

Open [the plotting notebook](notebooks/04_plots.ipynb) with the project kernel and run it from the repository root or notebook directory. It reads the saved metrics and sample pairs without running training or ULA and writes regenerated figures under `runs/class_imbalance/figures/`. The [reference figures and tables](results/figures/) and [historical archive](archived_results_20261208_195324.zip) are included. Keep the per-method directories under `results/` intact because their CSVs refer to checkpoint and sample files by relative path.

## Run the training notebooks

Run this command from the repository root to preview the nine notebook and seed combinations.

```sh
uv run --locked python -m experiments.class_imbalance.run_seeds --dry-run
```

Omit `--dry-run` to execute the [three training notebooks](notebooks/) in separate processes. The runner sets `retrain = False` and reuses matching artifacts. Missing or incompatible caches can trigger training or ULA, and the notebooks write into their existing per-method result directories. Use a disposable working copy for regeneration. Run the plotting notebook after the training notebooks to regenerate summary figures.
