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

## Benchmarks and evaluation

VaSUOT is evaluated on three two-dimensional synthetic settings and one latent
image-translation setting:

- **Class-imbalanced Gaussian mixtures:** tests how the target KL relaxation
  changes transported component masses.
- **Target outlier contamination:** tests whether the solver avoids assigning
  excessive mass to a distant target outlier.
- **Gaussian to Swiss Roll:** tests complex transport geometry and conditional
  stochasticity.
- **FFHQ ALAE latent translation:** evaluates unpaired attributes such as
  Male to Female and Adult to Child after decoding transported latents.

Common metrics are paired transport cost, empirical target $W_2$, barycentric
projection error against a numerical reference, solver/inference runtime, and
peak memory. Synthetic experiments additionally report component mass, outlier
mass, Energy Distance, and conditional variance. Latent image translation uses
FID and LPIPS alongside runtime.

The primary baselines are semi-unbalanced Sinkhorn, implemented with POT as a
discrete numerical reference, and SU-EgNOT, an MCMC-trained neural solver for
the same semi-unbalanced objective. Image translation also compares against
the original balanced VarEOT setup. Main results are aggregated over independent
random seeds; ablations vary $\tau$, $\varepsilon$, the Monte Carlo count $K$,
network width, and ULA hyperparameters.

## Code layout

- src/config.py - typed experiment configuration.
- src/models.py - scalar networks for $g_\theta$ and $\xi_\phi$.
- src/samplers.py - independent empirical and synthetic samplers.
- src/objectives.py - SU-VarEOT variational objective and diagnostics.
- src/trainer.py - optimization, safeguards, and EMA potential.
- src/inference.py - ULA conditional sampling and diagnostics.
- notebooks/ - original Swiss Roll, MSCI, and ALAE experiments.

The source modules form a shared solver layer; experiment-specific preprocessing
and evaluation remain outside this core.

## Target outlier contamination experiment

This notebook reproduces the TOC benchmark in slides 16–19 of the project presentation. It contains SU-VarEOT, VarEOT and U-LightOT training, POT reference, ULA inference, and the final visualizations and tables.

### Run

Open [the notebook](notebooks/target_outlier_contamination.ipynb) with the kernel working directory set to `notebooks/` and run the cells in order. The default `mode = 'published'` reproduces the archived presentation outputs without training, ULA, or POT calculations. The `published/` directory must accompany the notebook. The notebook also contains saved cell outputs.

For checkpoint-based reproduction, set `mode = 'cache'`, keep `train_missing = False`, and use the original CUDA-enabled environment (PyTorch 2.11.0+cu128). This preserves the legacy checkpoint filenames. Existing weights, ULA chains, and evaluation results are reused. If an artifact is missing, the notebook stops rather than training again. Some U-LightOT endpoint arrays may be recovered by its direct sampler from the saved model, using the original random seed; this does not train a model. Set `train_missing = True` explicitly to compute missing artifacts. This also supports a fresh experiment on CUDA. A failed or interrupted checkpoint is not overwritten automatically; inspect it before removing it to retry. Checkpoints, sampled pairs, metrics, and POT references are saved atomically to `target_outlier_cuda_outputs/`; CSVs and PNGs are written to `results/` and `results/slides/`.

From the repository root, run `python -m pip install -r requirements.txt` in the same environment as the original CUDA notebook. Install the CUDA-enabled PyTorch build separately if necessary. Model checkpoint names include the original PyTorch version and training configuration, so a different version or changed training settings can require a new run.

### Presentation experiments

- VarEOT vs. SU-VarEOT: epsilon = 1, 1.5, 2; SU-VarEOT tau = 2. Metrics are computed from the stored source-initialized ULA chains at eta = 0.002, as in the final original notebook.
- U-LightOT vs. SU-VarEOT: epsilon = 1, tau = 1, 8, 64. Table metrics use the independent evaluation samples, as in the original comparison; the SU-VarEOT panels use the saved ULA chains. Both plots use seed 43 and tables use the three seeds 17, 29, 43.
- SU-VarEOT vs. POT: epsilon = 1, tau = 0.5, 1, 2, 4, 8, 16, 32, 64. The plot displays all three seeds. The table follows the presentation: at tau = 0.5 it uses the two accepted runs, and at other tau values all three. No unreported seed values are imputed.

The published archive contains original notebook figures (with standardized presentation labels), per-seed epsilon and tau tables extracted from the notebook outputs at their saved display precision, and the U-LightOT aggregate table transcribed from the supplied presentation. The supplied notebook does not embed the individual U-LightOT runs for the three tau settings; recover them from the original local checkpoint/evaluation files in cache mode. Source-target image is the original slide asset. Model weights and raw samples from the user's local CUDA machine were not attached and are not included. Some comparison results are diagnostic ULA samples; they are retained to match the actual presentation, not claimed as fully converged solutions. The table footnote tau = 2 applies only to SU-VarEOT. The default published mode was executed and checked; the cache path was smoke-tested with synthetic artifacts, not with the original CUDA weights.
