# VaSUOT: Variational Semi-Unbalanced Entropic Optimal Transport

VaSUOT is a research implementation of **semi-unbalanced entropic optimal
transport**. It learns a stochastic conditional transport plan from independent
samples of a source distribution $p_0$ and a reference target distribution
$p_1$.

Unlike balanced OT, VaSUOT fixes only the source marginal. The transported
target marginal is softly matched to $p_1$ through a KL penalty. This is useful
when target matching should tolerate missing modes, population shifts, or
imperfect reference data.

## Problem

For quadratic cost $c(x,y)=\tfrac12\lVert x-y\rVert^2$, entropic strength
$\varepsilon>0$, and target-relaxation weight $\tau>0$, VaSUOT solves

$$\min_{\pi:\,\pi_0=p_0}\mathbb{E}_{(x,y)\sim\pi}[c(x,y)]-\varepsilon H(\pi)+\tau\,\mathrm{KL}(\pi_1\Vert p_1).$$

The parameter $\tau$ controls the trade-off between transport cost and
agreement with the reference target marginal. Larger $\tau$ enforces closer
matching to $p_1$.

## Variational objective

The method parameterizes a dual potential $g_\theta$ and an auxiliary
normalizer $\xi_\phi$. With $z\sim\mathcal N(0,I)$, training maximizes

$$\mathcal L(\theta,\phi)=-\tau\,\mathbb E_{y\sim p_1}[e^{g_\theta(y)}]-\varepsilon\,\mathbb E_{x\sim p_0}[\xi_\phi(x)]-\varepsilon\,\mathbb E_{x\sim p_0,z}\left[\exp\left(-\frac{\tau}{\varepsilon}g_\theta(x+\sqrt{\varepsilon}z)-\xi_\phi(x)\right)\right].$$

Training uses minibatches from $p_0$, $p_1$, and Gaussian noise; it does not
require MCMC samples from the learned transport plan. The auxiliary network
$\xi_\phi$ is used only during training.

## Conditional inference

After learning $g_\theta$, VaSUOT samples

$$q_\theta(y\mid x)\propto\exp\left(-\frac{\tfrac12\lVert x-y\rVert^2+\tau g_\theta(y)}{\varepsilon}\right).$$

with unadjusted Langevin dynamics (ULA):

$$y_{s+1}=y_s+\frac{\eta}{\varepsilon}\left(x-y_s-\tau\nabla g_\theta(y_s)\right)+\sqrt{2\eta}\,z_s,\qquad z_s\sim\mathcal N(0,I).$$

ULA is approximate: its step size and number of steps must be evaluated for
each dataset and potential geometry.

## Swiss roll

The active experiment compares SU-VarEOT, balanced VarEOT and Light Unbalanced
Optimal Transport on Gaussian-to-noisy-Swiss-roll transport. The study measures
energy distance to the target and the mean trace of the conditional covariance.
Main results use three seeds. Controlled one-factor ablations use seed 42. The SU-VarEOT target-penalty sweep also covers all three training seeds.
See the [English report](experiments/synthetic_report/report.pdf),
[standalone LaTeX source](experiments/synthetic_report/report-source.zip) and
[executed notebook](experiments/gaussian_to_swiss_roll/gaussian_to_swiss_roll.ipynb).

The [per-seed results](experiments/gaussian_to_swiss_roll/results/study/comparison.csv),
[regularization, proposal and width ablations](experiments/gaussian_to_swiss_roll/results/study/protocol_ablation.csv)
and [frozen-model ULA ablations](experiments/gaussian_to_swiss_roll/results/study/protocol_ula.csv)
contain machine-readable measurements. Numerical transport references serve
the internal optimization checks. U-LightOT uses the authors' diagonal
Gaussian mixtures and draws conditionals directly on the same input points.

### Reproduce

From the repository root, the following commands reproduce the benchmark.
The neural variational fits require CUDA. The archived potentials can be
used directly for evaluation. The standalone LaTeX bundle also builds
independently of Python.

```sh
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked python experiments/synthetic_suite.py gaussian_to_swiss_roll
uv run --locked python experiments/synthetic_evaluation.py gaussian_to_swiss_roll
uv run --locked python experiments/transport_optimality.py assess
uv run --locked python experiments/transport_optimality.py replay
uv run --locked python experiments/transport_validation.py tune
uv run --locked python experiments/transport_validation.py test
uv run --locked python experiments/light_benchmark.py
uv run --locked python experiments/four_ablation.py
uv run --locked python experiments/swiss_study.py train
uv run --locked python experiments/swiss_study.py measure
uv run --locked python experiments/swiss_study.py ula
uv run --locked python experiments/swiss_region_mass.py sample
uv run --locked python experiments/swiss_region_mass.py integrate
```

[Project protocol](docs/vaSUOT_Project.pdf)

### Confirmatory between-turn comparison

The primary score is the absolute error in the fraction of outputs lying between two turns and at least 0.16 from the noiseless curve, in percentage points. The held-out target fraction is estimated separately for each seed. The three historical seeds form a pilot; the fixed confirmation set uses eight new training seeds. SU-VarEOT uses target penalty four, balanced VarEOT uses the unit-entropy main configuration, and U-LightOT uses 20 components and 20,000 updates. A secondary U-LightOT fit fixes its source penalty at one and raises its target penalty to four. Neural ULA is held at 3200 steps of 0.0025. All methods receive the same Gaussian sources per seed. The two primary superiority tests use paired, one-sided exact sign tests with Holm correction at 0.05. Alternative band widths and conditional-law integrations are sensitivity checks.

```sh
set -- 1009 1013 1019 1021 1031 1033 1039 1049
for method in SU-VarEOT VarEOT U-LightOT U-LightOT-tau4; do
    uv run --locked python experiments/swiss_gap_comparison.py train "$method" "$@"
    uv run --locked python experiments/swiss_gap_comparison.py evaluate "$method" "$@"
done
for method in SU-VarEOT VarEOT U-LightOT; do
    uv run --locked python experiments/swiss_gap_comparison.py evaluate "$method" 42 137 271
done
uv run --locked python experiments/swiss_gap_comparison.py summarize
uv run --locked python experiments/swiss_gap_formulations.py reference
uv run --locked python experiments/swiss_gap_formulations.py learned
uv run --locked python experiments/swiss_gap_formulations.py budget
for method in SU-VarEOT VarEOT U-LightOT; do
    uv run --locked python experiments/swiss_normal_noise.py "$method" 42 137 271
    uv run --locked python experiments/swiss_normal_noise.py "$method" 42 137 271 --evaluate
    uv run --locked python experiments/swiss_normal_noise.py "$method" 42 137 271 --law
done
uv run --locked python experiments/swiss_normal_noise.py validate-clean-ula
uv run --locked python experiments/swiss_normal_noise.py summarize
for stage in small default validation half aggregate; do
    uv run --locked python experiments/swiss_noise_ula.py "$stage"
done
uv run --locked python experiments/synthetic_report/prepare.py
uv run --locked python experiments/common/execute.py
(cd experiments/synthetic_report && pdflatex -halt-on-error report.tex && pdflatex -halt-on-error report.tex)
```

### Normal-direction noise on the spiral

The paired experiment uses a clean spiral and the same spiral perturbed by Gaussian noise of standard deviation 0.14 along its normal. Three matched training seeds per method give six checkpoints each. At test time SU-VarEOT, VarEOT and U-LightOT all use ULA from the same 2048 Gaussian sources per seed. The primary step is 0.000025 for 320,000 updates. Step halving uses 1024 separate validation sources at seed 42. Every method runs to Langevin times 2, 4 and 8. U-LightOT uses the score of its tilted mixture conditional. The primary variance requires at least two interior endpoints in each of 24 angular bins.

[ULA responses by seed](experiments/gaussian_to_swiss_roll/results/normal_noise/ula_test/primary.csv) · [Paired sensitivity results](experiments/gaussian_to_swiss_roll/results/normal_noise/ula_test/paired.csv) · [ULA endpoints, coverage and sensitivity metrics](experiments/gaussian_to_swiss_roll/results/normal_noise/ula_test/runs.csv) · [Normal curvature at the curve](experiments/gaussian_to_swiss_roll/results/normal_noise/ula_test/normal_curvature.csv) · [ULA report](experiments/synthetic_report/normal-noise-ula.pdf) · [LaTeX source](experiments/synthetic_report/normal-noise-ula-source.zip)

## Target outlier contamination experiment

This notebook reproduces the TOC benchmark in slides 16тАУ19 of the project presentation. It contains SU-VarEOT, VarEOT and U-LightOT training, POT reference, ULA inference, and the final visualizations and tables.

### Run

Open [the notebook](notebooks/target_outlier_contamination.ipynb) with the kernel working directory set to `notebooks/` and run the cells in order. The default `mode = 'published'` reproduces the archived presentation outputs without training, ULA, or POT calculations. The `published/` directory must accompany the notebook. The notebook also contains saved cell outputs.

For checkpoint-based reproduction, set `mode = 'cache'`, keep `train_missing = False`, and use the original CUDA-enabled environment (PyTorch 2.11.0+cu128). This preserves the legacy checkpoint filenames. Existing weights, ULA chains, and evaluation results are reused. If an artifact is missing, the notebook stops rather than training again. Some U-LightOT endpoint arrays may be recovered by its direct sampler from the saved model, using the original random seed; this does not train a model. Set `train_missing = True` explicitly to compute missing artifacts. This also supports a fresh experiment on CUDA. A failed or interrupted checkpoint is not overwritten automatically; inspect it before removing it to retry. Checkpoints, sampled pairs, metrics, and POT references are saved atomically to `target_outlier_cuda_outputs/`; CSVs and PNGs are written to `results/` and `results/slides/`.

From the repository root, run `python -m pip install -r requirements.txt` in the same environment as the original CUDA notebook. Install the CUDA-enabled PyTorch build separately if necessary. Model checkpoint names include the original PyTorch version and training configuration, so a different version or changed training settings can require a new run.

### Presentation experiments

- VarEOT vs. SU-VarEOT: epsilon = 1, 1.5, 2; SU-VarEOT tau = 2. Metrics are computed from the stored source-initialized ULA chains at eta = 0.002, as in the final original notebook.
- U-LightOT vs. SU-VarEOT: epsilon = 1, tau = 1, 8, 64. Table metrics use the independent evaluation samples, as in the original comparison; the SU-VarEOT panels use the saved ULA chains. Both plots use seed 43 and tables use the three seeds 17, 29, 43.
- SU-VarEOT vs. POT: epsilon = 1, tau = 0.5, 1, 2, 4, 8, 16, 32, 64. The plot displays all three seeds. The table follows the presentation: at tau = 0.5 it uses the two accepted runs, and at other tau values all three. No unreported seed values are imputed.

The published archive contains original notebook figures (with standardized presentation labels), per-seed epsilon and tau tables extracted from the notebook outputs at their saved display precision, and the U-LightOT aggregate table transcribed from the supplied presentation. The supplied notebook does not embed the individual U-LightOT runs for the three tau settings; recover them from the original local checkpoint/evaluation files in cache mode. Source-target image is the original slide asset. Model weights and raw samples from the user's local CUDA machine were not attached and are not included. Some comparison results are diagnostic ULA samples; they are retained to match the actual presentation, not claimed as fully converged solutions. The table footnote tau = 2 applies only to SU-VarEOT. The default published mode was executed and checked; the cache path was smoke-tested with synthetic artifacts, not with the original CUDA weights.
