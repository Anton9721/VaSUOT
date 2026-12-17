# VaSUOT: Variational Semi-Unbalanced Entropic Optimal Transport

**Anton Losev, Maksim Kononykhin, Artem Zykov, and Nikita Mitroshin**

Skolkovo Institute of Science and Technology (Skoltech)

VaSUOT learns stochastic transport plans from unpaired samples under a quadratic transport cost. The plan preserves the source marginal and penalizes deviations from the reference target marginal with a Kullback–Leibler divergence. The target penalty controls how strongly the plan matches the reference target distribution.

## Method

- Adapts the balanced VarEOT objective to a fixed source marginal and a KL-relaxed target marginal.
- Fits a neural potential and an auxiliary log-normalizer using only source and target minibatches and Gaussian proposals.
- Uses the learned potential at inference to draw approximate conditional samples with unadjusted Langevin dynamics (ULA). The benchmarks measure sensitivity to the target penalty and, where applicable, the ULA budget.

See the [method and sampling equations](docs/method.md) and the [project derivation](docs/vaSUOT_Project.pdf).

## Benchmarks

| Benchmark | Representative result | Replay from the checkout |
| --- | --- | --- |
| [Class imbalance](experiments/class_imbalance/README.md) | [Transport comparison](experiments/class_imbalance/results/figures/02_vareot_vs_su/02_vareot_vs_su_seed43.pdf) | Replot archived metrics and transport pairs. |
| [Target outlier contamination](experiments/target_outlier_contamination/README.md) | [Entropy sweep](experiments/target_outlier_contamination/results/vareot_epsilon.png) | Run the notebook in its default published mode. |
| [Gaussian to Swiss roll](experiments/gaussian_to_swiss_roll/README.md) | [Energy distance and conditional variance](experiments/gaussian_to_swiss_roll/report/figures/main_metrics.pdf) | Replay the report notebook using saved tables and figures. |
| [FFHQ image translation](experiments/image_translation/README.md) | [Four-direction attribute accuracy](experiments/image_translation/results/paper/alae-accuracy.pdf) | Regenerate the accuracy plots and table from archived CSVs. |

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The environment in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) targets Linux x86-64, Python 3.12, and PyTorch 2.11 with CUDA 12.8. Run from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

For FFHQ, install the evaluation dependencies with `uv sync --locked --extra image-translation`. For notebooks, use a Jupyter-capable editor and select the project's `.venv` as the kernel. Swiss roll notebook replay also requires Poppler's `pdftoppm`.

## Reproduction

The replay workflows above use checked-in outputs and run without a GPU or external datasets. Follow each benchmark guide for training and checkpoint-based evaluation. The original target-contamination cache is absent. Swiss roll neural fitting and FFHQ training and decoding require CUDA. Full FFHQ reproduction also requires external latents, labels, photographs, and pretrained ALAE weights. Some FFHQ baseline and sweep checkpoints are absent.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/vasuot/`](src/vasuot/) | Solver, conditional sampler, and shared metrics |
| [`experiments/`](experiments/) | Benchmark code, notebooks, and saved results |
| [`ALAE/`](ALAE/) | Upstream code for the FFHQ decoder |
| [`docs/`](docs/) | Method notes and report assets |
| [`tests/`](tests/) | Solver and benchmark checks |

## Acknowledgements

The method builds on [VarEOT](https://github.com/DrEternity/VarEOT). The experiments use [Light Unbalanced OT](https://github.com/milenagazdieva/LightUnbalancedOptimalTransport) for baseline comparisons, [POT](https://pythonot.github.io/) for numerical references, and [ALAE](https://github.com/podgorskiy/ALAE) and [FFHQ](https://github.com/NVlabs/ffhq-dataset) for image translation.
