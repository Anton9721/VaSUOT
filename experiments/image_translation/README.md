# FFHQ image translation with ALAE

The experiment uses the [VarEOT FFHQ protocol](https://arxiv.org/html/2602.02241v1#S5.SS2). The solver trains on independent male and female batches from the first 60,000 ALAE latents. Test sources and target references come from the remaining 10,000. Empty labels are excluded. Both domains include all ages, following the [VarEOT notebook](https://github.com/DrEternity/VarEOT/blob/main/notebooks/VarEOT_alae.ipynb). The [Light Unbalanced OT study](https://arxiv.org/html/2303.07988v4#A2.SS3) also uses FFHQ and ALAE, with age restrictions for its separate attribute-retention benchmark.

## Setup

From the repository root, install the locked Linux x86-64, Python 3.12 environment. The image-translation extra pairs PyTorch 2.11 with torchvision 0.26 from the CUDA 12.8 index.

```sh
uv sync --locked --extra image-translation
```

Training and image decoding require CUDA. Install DejaVu Sans for the image panels. Full evaluation may fetch AlexNet and Inception weights on first use. Figure 3 evaluation downloads the pinned Light UOT classifiers when absent and verifies their SHA-256 checksums.

Download these external assets and save them at the repository-relative paths shown. Google Drive may ask you to confirm large downloads. Keep the original FFHQ ordering so latent codes, labels, and photographs stay aligned.

| Asset | Local path |
|---|---|
| [FFHQ latent codes](https://drive.google.com/file/d/1ENhiTRsHtSjIjoRu1xYprcpNd8M9aVu8/view) | data/latents.npy |
| [Gender labels](https://drive.google.com/file/d/1SEdsmQGL3mOok1CPTBEfc_O1750fGRtf/view) | data/gender.npy |
| [Age annotations](https://drive.google.com/file/d/1Vi6NzxCsS23GBNq48E-97Z9UuIuNaxPJ/view) | data/age.npy |
| [First 300 test photographs](https://drive.google.com/file/d/1SjBWWlPjq-dxX4kxzW-Zn3iUR3po8Z0i/view) | data/test_images.npy |
| [Frozen ALAE decoder](https://alaeweights.s3.us-east-2.amazonaws.com/ffhq/model_157.pth) | ALAE/training_artifacts/ffhq/model_157.pth |

## Replay saved results

Browse the [pilot outputs](results/pilot/), [selection and three refits](results/quality/README.md), [matched Man-to-Woman comparison](results/comparison/README.md), [four-direction sweep](results/figure3/README.md), or [paper figures and metrics](results/paper/). The [Overleaf fragment and graphics](../../docs/overleaf/README.md) can be copied into the parent report.

Regenerate the paper accuracy plots and table from the archived sweep and refit CSVs. This requires neither the external assets nor a GPU once the Python environment is installed. It writes to `runs/image_translation/paper/`.

```sh
uv run --locked --extra image-translation python -m experiments.image_translation.paper_assets --curves-only
```

## Pilot training and evaluation

Run the commands from the repository root. Full workflows write into the benchmark result directories and the ignored `checkpoints/alae_*/` caches. Use a disposable working copy to retain the published files. To evaluate the included pilot checkpoint, define the shell function and run `ffhq evaluate` and `ffhq fid`. Run `ffhq train` first only when regenerating the pilot fit.

```sh
ffhq() {
    module=$1
    shift
    uv run --locked --extra image-translation python -m "experiments.image_translation.$module" "$@"
}
ffhq evaluate
OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=2 ffhq fid
```

The run fixes ε = 1, τ = 16 and training seed 42. The 5,000 updates, batch size 256, K = 256, three hidden SiLU layers of width 256 and AdamW settings follow the public VarEOT notebook. SU-VarEOT uses the repository objective and the EMA transport potential. The value of τ is a choice specific to this experiment. Each ULA chain starts at its source latent. The three step budgets and step sizes follow Appendix B.1 in VarEOT.

## Reading the outputs

- [Translation panel](results/pilot/man_woman.png) shows the seven lowest reconstruction LPIPS values among the 130 eligible source images in the first 300 test photographs. Source selection depends only on the frozen ALAE reconstruction. [Conditional draws](results/pilot/conditional.png) shows three independent transport draws per selected face, with decoder noise fixed within each column.
- [LPIPS](results/pilot/summary.json) averages over all 130 eligible source photographs. LPIPS uses AlexNet v0.1 at native 1024 × 1024 resolution. The reference is the original photograph for both ALAE reconstruction and translation. [Per-source scores](results/pilot/per_source.csv) contain the FFHQ indices.
- [FID](results/pilot/fid.json) compares one translation for every labeled test source with all ALAE-decoded test target latents using the reference Inception pool3 features. The full-test run uses independent ULA draws from the image panel run.
- [Training log](results/pilot/training.jsonl) records the dual terms and clipping fractions. Every 500 updates a fixed held-out batch is evaluated with the EMA potential and current normalizer. The final checkpoint is prespecified. These loss traces do not establish convergence.

## Selection, baseline comparisons, and paper assets

After the pilot, run the [selection protocol](results/quality/protocol.md) and complete-data refits with `bash experiments/image_translation/run_quality.sh`. This script can train models. The additional age annotations support its evaluation-only probe. The [saved test checkpoints and metrics](results/quality/test/) are included. Full evaluation also expects the ignored FID feature and classifier caches produced by the earlier steps.

With the shell function above, regenerate the matched comparison by fitting `ffhq baseline_fit VarEOT` and `ffhq baseline_fit U-LightOT`, then running `ffhq baseline_compare` and `ffhq qualitative_grid`. The latter two stages use the fitting and evaluation artifacts and external assets. Baseline training weights and most non-reused sweep checkpoints were stored in local caches and are absent from this checkout.

Follow the [Figure 3 guide](results/figure3/README.md) for the four-direction sweep, diagnostic refit, and paper accuracy refit. The full `ffhq paper_assets` command regenerates both the accuracy plots and decoded examples after the sweep and refit.
