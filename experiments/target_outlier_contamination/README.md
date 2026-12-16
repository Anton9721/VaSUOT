# Target outlier contamination

This notebook reproduces the TOC benchmark in slides 16–19 of the project presentation. It contains SU-VarEOT, VarEOT and U-LightOT training, POT reference, ULA inference, and the final visualizations and tables.

### Run

Open [the notebook](notebooks/target_outlier_contamination.ipynb) with a kernel from the project environment and run the cells in order. The repository root and the notebook directory are both supported as working directories. The default `mode = 'published'` replays the [archived presentation outputs](results/) without training, ULA, or POT calculations. The notebook also contains saved cell outputs.

For checkpoint-based reproduction, set `mode = 'cache'`, keep `train_missing = False`, and use the original CUDA-enabled environment (PyTorch 2.11.0+cu128). This preserves the legacy checkpoint filenames. Existing weights, ULA chains, and evaluation results are reused. If an artifact is missing, the notebook stops rather than training again. Some U-LightOT endpoint arrays may be recovered by its direct sampler from the saved model, using the original random seed; this does not train a model. Set `train_missing = True` explicitly to compute missing artifacts. This also supports a fresh experiment on CUDA. A failed or interrupted checkpoint is not overwritten automatically; inspect it before removing it to retry. Place the original cache under `experiments/target_outlier_contamination/target_outlier_cuda_outputs/`. The notebook uses the same cache directory for checkpoint, sample, and reference files. It writes generated CSVs and PNGs under `runs/target_outlier_contamination/`.

Use the [repository setup](../../README.md#setup) for the active dependency list. When replaying original caches, match the original PyTorch build and training configuration because both contribute to checkpoint filenames.

### Presentation experiments

- VarEOT vs. SU-VarEOT: epsilon = 1, 1.5, 2; SU-VarEOT tau = 2. Metrics are computed from the stored source-initialized ULA chains at eta = 0.002, as in the final original notebook.
- U-LightOT vs. SU-VarEOT: epsilon = 1, tau = 1, 8, 64. Table metrics use the independent evaluation samples, as in the original comparison; the SU-VarEOT panels use the saved ULA chains. Both plots use seed 43 and tables use the three seeds 17, 29, 43.
- SU-VarEOT vs. POT: epsilon = 1, tau = 0.5, 1, 2, 4, 8, 16, 32, 64. The plot displays all three seeds. The table follows the presentation: at tau = 0.5 it uses the two accepted runs, and at other tau values all three. No unreported seed values are imputed.

The published archive contains original notebook figures (with standardized presentation labels), per-seed epsilon and tau tables extracted from the notebook outputs at their saved display precision, and the U-LightOT aggregate table transcribed from the supplied presentation. The supplied notebook does not embed the individual U-LightOT runs for the three tau settings; recover them from the original local checkpoint/evaluation files in cache mode. Source-target image is the original slide asset. Model weights and raw samples from the user's local CUDA machine were not attached and are not included. Some comparison results are diagnostic ULA samples; they are retained to match the actual presentation, not claimed as fully converged solutions. The table footnote tau = 2 applies only to SU-VarEOT. The default published mode was executed and checked; the cache path was smoke-tested with synthetic artifacts, not with the original CUDA weights.
