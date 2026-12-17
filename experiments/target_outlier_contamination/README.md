# Target outlier contamination

This notebook reproduces the TOC benchmark in slides 16–19 of the project presentation. It contains SU-VarEOT, VarEOT and U-LightOT training, POT reference, ULA inference, and the final visualizations and tables.

## Replay saved results

Open [the notebook](notebooks/target_outlier_contamination.ipynb) with the [project kernel](../../README.md#setup) and run its cells from the repository root or notebook directory. The default `mode = 'published'` replays the [archived presentation outputs](results/) without CUDA, training, ULA, or POT calculations. Generated CSVs and PNGs go under `runs/target_outlier_contamination/`.

## Checkpoint evaluation and training

The original CUDA weights, ULA chains, and evaluation files are absent from this checkout. If you have those files, place them in `experiments/target_outlier_contamination/target_outlier_cuda_outputs/`, set `mode = 'cache'`, and keep `train_missing = False`. Use CUDA with PyTorch `2.11.0+cu128` and the original training configuration, which both contribute to cache filenames. Some U-LightOT endpoint arrays can be recovered by direct sampling from the saved model with the original seed. Missing required files otherwise stop execution in this mode.

Set `train_missing = True` to compute missing artifacts or start a fresh CUDA run. The notebook preserves failed or interrupted checkpoints for inspection.

## Presentation experiments

- VarEOT vs. SU-VarEOT: epsilon = 1, 1.5, 2; SU-VarEOT tau = 2. Metrics are computed from the stored source-initialized ULA chains at eta = 0.002, as in the final original notebook.
- U-LightOT vs. SU-VarEOT: epsilon = 1, tau = 1, 8, 64. Table metrics use the independent evaluation samples, as in the original comparison; the SU-VarEOT panels use the saved ULA chains. Both plots use seed 43 and tables use the three seeds 17, 29, 43.
- SU-VarEOT vs. POT: epsilon = 1, tau = 0.5, 1, 2, 4, 8, 16, 32, 64. The plot displays all three seeds. The table follows the presentation: at tau = 0.5 it uses the two accepted runs, and at other tau values all three. No unreported seed values are imputed.

The archive includes presentation figures, per-seed epsilon and tau tables at the notebook's saved display precision, and the U-LightOT aggregate table transcribed from the presentation. The individual U-LightOT runs for that table require the original evaluation cache. Some panels show diagnostic ULA samples from a finite inference budget. The table footnote tau = 2 applies only to SU-VarEOT.
