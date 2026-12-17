# Gaussian to Swiss roll

This benchmark compares SU-VarEOT, balanced VarEOT and Light Unbalanced
Optimal Transport on Gaussian-to-noisy-Swiss-roll transport. The study measures
energy distance to the target and the mean trace of the conditional covariance.
Main results use three seeds. Controlled one-factor ablations use seed 42. The SU-VarEOT target-penalty sweep also covers all three training seeds.
See the [English report](report/report.pdf),
[standalone LaTeX source](report/report-source.zip) and
[executed notebook](notebooks/gaussian_to_swiss_roll.ipynb).

The [per-seed results](results/study/comparison.csv),
[regularization, proposal and width ablations](results/study/protocol_ablation.csv)
and [frozen-model ULA ablations](results/study/protocol_ula.csv)
contain machine-readable measurements. Numerical transport references serve
the internal optimization checks. U-LightOT uses the authors' diagonal
Gaussian mixtures and draws conditionals directly on the same input points.

## Replay saved results

The notebook replays saved tables and figures without CUDA or training. Install the [project environment](../../README.md#setup) and put Poppler's `pdftoppm` on your PATH. Run from the repository root to save a fresh executed copy under `runs/`.

```sh
uv run --locked python -m experiments.gaussian_to_swiss_roll.execute --output runs/swiss_roll.ipynb
```

## Training and evaluation

The commands below regenerate benchmark outputs in their existing locations. Use a disposable working copy to preserve the tracked results. The neural fits require CUDA. Evaluation can use the saved potentials in [`models/`](models/). The standalone LaTeX bundles build independently of Python with a TeX installation that provides the packages declared in the report source.

```sh
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
swiss() {
    module=$1
    shift
    uv run --locked python -m "experiments.gaussian_to_swiss_roll.$module" "$@"
}
swiss synthetic_suite gaussian_to_swiss_roll
swiss synthetic_evaluation gaussian_to_swiss_roll
swiss transport_optimality assess
swiss transport_optimality replay
swiss transport_validation tune
swiss transport_validation test
swiss light_benchmark
swiss four_ablation
swiss swiss_study train
swiss swiss_study measure
swiss swiss_study ula
swiss swiss_region_mass sample
swiss swiss_region_mass integrate
```

[Project protocol](../../docs/vaSUOT_Project.pdf)

### Confirmatory between-turn comparison

Run these commands in the same root shell so the `swiss` function is available.

The primary score is the absolute error in the fraction of outputs lying between two turns and at least 0.16 from the noiseless curve, in percentage points. The held-out target fraction is estimated separately for each seed. The three historical seeds form a pilot; the fixed confirmation set uses eight new training seeds. SU-VarEOT uses target penalty four, balanced VarEOT uses the unit-entropy main configuration, and U-LightOT uses 20 components and 20,000 updates. A secondary U-LightOT fit fixes its source penalty at one and raises its target penalty to four. Neural ULA is held at 3200 steps of 0.0025. All methods receive the same Gaussian sources per seed. The two primary superiority tests use paired, one-sided exact sign tests with Holm correction at 0.05. Alternative band widths and conditional-law integrations are sensitivity checks.

```sh
set -- 1009 1013 1019 1021 1031 1033 1039 1049
for method in SU-VarEOT VarEOT U-LightOT U-LightOT-tau4; do
    swiss swiss_gap_comparison train "$method" "$@"
    swiss swiss_gap_comparison evaluate "$method" "$@"
done
for method in SU-VarEOT VarEOT U-LightOT; do
    swiss swiss_gap_comparison evaluate "$method" 42 137 271
done
swiss swiss_gap_comparison summarize
swiss swiss_gap_formulations reference
swiss swiss_gap_formulations learned
swiss swiss_gap_formulations budget
for method in SU-VarEOT VarEOT U-LightOT; do
    swiss swiss_normal_noise "$method" 42 137 271
    swiss swiss_normal_noise "$method" 42 137 271 --evaluate
    swiss swiss_normal_noise "$method" 42 137 271 --law
done
swiss swiss_normal_noise validate-clean-ula
swiss swiss_normal_noise summarize
for stage in small default validation half aggregate; do
    swiss swiss_noise_ula "$stage"
done
swiss report.prepare
swiss execute --output runs/swiss_roll.ipynb
(cd experiments/gaussian_to_swiss_roll/report && pdflatex -halt-on-error report.tex && pdflatex -halt-on-error report.tex)
```

### Normal-direction noise on the spiral

The paired experiment uses a clean spiral and the same spiral perturbed by Gaussian noise of standard deviation 0.14 along its normal. Three matched training seeds per method give six checkpoints each. At test time SU-VarEOT, VarEOT and U-LightOT all use ULA from the same 2048 Gaussian sources per seed. The primary step is 0.000025 for 320,000 updates. Step halving uses 1024 separate validation sources at seed 42. Every method runs to Langevin times 2, 4 and 8. U-LightOT uses the score of its tilted mixture conditional. The primary variance requires at least two interior endpoints in each of 24 angular bins.

[ULA responses by seed](results/normal_noise/ula_test/primary.csv) · [Paired sensitivity results](results/normal_noise/ula_test/paired.csv) · [ULA endpoints, coverage and sensitivity metrics](results/normal_noise/ula_test/runs.csv) · [Normal curvature at the curve](results/normal_noise/ula_test/normal_curvature.csv) · [ULA report](report/normal-noise-ula.pdf) · [LaTeX source](report/normal-noise-ula-source.zip).
