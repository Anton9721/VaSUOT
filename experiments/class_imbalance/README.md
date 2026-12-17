# Class imbalance

This benchmark compares VarEOT, U-LightOT, and SU-VarEOT on two-component Gaussian mixtures. The published comparisons use seeds 42, 43, and 44.

## Replay saved results

Open [the plotting notebook](notebooks/04_plots.ipynb) with the [project kernel](../../README.md#setup) and run it from the repository root or notebook directory. It reads the saved metrics and sample pairs on CPU and writes regenerated figures under `runs/class_imbalance/figures/`. This workflow requires no training or ULA. The [reference figures and tables](results/figures/) and [historical archive](archived_results_20261208_195324.zip) are included. Keep the per-method directories under `results/` intact because their CSVs refer to checkpoint and sample files by relative path.

## Run the training notebooks

Run this command from the repository root to preview the nine notebook and seed combinations.

```sh
uv run --locked python -m experiments.class_imbalance.run_seeds --dry-run
```

Omit `--dry-run` to execute the [three training notebooks](notebooks/) in separate processes. They select CUDA when available and otherwise run on CPU. The runner sets `retrain = False` and reuses matching artifacts. Missing or incompatible caches can trigger training or ULA. The notebooks write into their per-method result directories, so use a disposable working copy for regeneration. Run the plotting notebook afterward to regenerate summary figures.
