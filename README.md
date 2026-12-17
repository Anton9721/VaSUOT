# VaSUOT

VaSUOT learns stochastic transport plans from independent samples using variational semi-unbalanced entropic optimal transport. The solver lives in `src/vasuot/`. See the [method](docs/method.md) and [project protocol](docs/vaSUOT_Project.pdf).

## Setup

The locked research environment targets Linux x86-64, Python 3.12, and PyTorch with CUDA 12.8. Run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

For notebooks, select the project's `.venv` as the Jupyter kernel. The benchmark guides identify which workflows can use saved results and which require CUDA.

## Benchmarks

- [Class imbalance](experiments/class_imbalance/README.md)
- [Target outlier contamination](experiments/target_outlier_contamination/README.md)
- [Gaussian to Swiss roll](experiments/gaussian_to_swiss_roll/README.md)
- [FFHQ image translation](experiments/image_translation/README.md) in the frozen ALAE latent space
