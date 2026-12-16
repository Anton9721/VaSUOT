# FFHQ Man → Woman with SU-VarEOT

The experiment uses the [VarEOT FFHQ protocol](https://arxiv.org/html/2602.02241v1#S5.SS2). The solver trains on independent male and female batches from the first 60,000 ALAE latents. Test sources and target references come from the remaining 10,000. Empty labels are excluded. Both domains include all ages, following the [VarEOT notebook](https://github.com/DrEternity/VarEOT/blob/main/notebooks/VarEOT_alae.ipynb). The [Light Unbalanced OT study](https://arxiv.org/html/2303.07988v4#A2.SS3) also uses FFHQ and ALAE, with age restrictions for its separate attribute-retention benchmark.

## Reproduce

Use the repository's CUDA environment with torchvision matching torch, lpips 0.1.4 and pytorch-fid 0.3.0. The official assets go in the paths below.

| Asset | Local path |
|---|---|
| [FFHQ latent codes](https://drive.google.com/uc?id=1ENhiTRsHtSjIjoRu1xYprcpNd8M9aVu8) | data/latents.npy |
| [Attribute labels](https://drive.google.com/uc?id=1SEdsmQGL3mOok1CPTBEfc_O1750fGRtf) | data/gender.npy |
| [First 300 test photographs](https://drive.google.com/uc?id=1SjBWWlPjq-dxX4kxzW-Zn3iUR3po8Z0i) | data/test_images.npy |
| [Frozen ALAE decoder](https://alaeweights.s3.us-east-2.amazonaws.com/ffhq/model_157.pth) | ALAE/training_artifacts/ffhq/model_157.pth |

From the repository root, run the three commands in order.

```sh
.venv/bin/python experiments/alae_man_woman/train.py
.venv/bin/python experiments/alae_man_woman/evaluate.py
OPENBLAS_NUM_THREADS=5 OMP_NUM_THREADS=2 .venv/bin/python experiments/alae_man_woman/fid.py
```

The run fixes ε = 1, τ = 16 and training seed 42. The 5,000 updates, batch size 256, K = 256, three hidden SiLU layers of width 256 and AdamW settings follow the public VarEOT notebook. SU-VarEOT uses the repository objective and the EMA transport potential. The value of τ is a choice specific to this experiment. Each ULA chain starts at its source latent. The three step budgets and step sizes follow Appendix B.1 in VarEOT.

## Reading the outputs

- [Translation panel](results/man_woman.png) shows the seven lowest reconstruction LPIPS values among the 130 eligible source images in the first 300 test photographs. Source selection depends only on the frozen ALAE reconstruction. [Conditional draws](results/conditional.png) shows three independent transport draws per selected face, with decoder noise fixed within each column.
- [LPIPS](results/summary.json) averages over all 130 eligible source photographs. LPIPS uses AlexNet v0.1 at native 1024 × 1024 resolution. The reference is the original photograph for both ALAE reconstruction and translation. [Per-source scores](results/per_source.csv) contain the FFHQ indices.
- [FID](results/fid.json) compares one translation for every labeled test source with all ALAE-decoded test target latents using the reference Inception pool3 features. The full-test run uses independent ULA draws from the image panel run.
- [Training log](results/training.jsonl) records the dual terms and clipping fractions. Every 500 updates a fixed held-out batch is evaluated with the EMA potential and current normalizer. The final checkpoint is prespecified. These loss traces do not establish convergence.

## Validation, model selection and refits

The [independent selection protocol](quality/protocol.md) specifies how penalties, training duration and ULA settings are compared. After the pilot commands above, place the [FFHQ age annotations](https://drive.google.com/uc?id=1Vi6NzxCsS23GBNq48E-97Z9UuIuNaxPJ) at `data/age.npy` for the evaluation-only age probe. Then run `experiments/alae_man_woman/run_quality.sh` from the repository root. Features and resumable training checkpoints are cached in `checkpoints/alae_quality/`. The final comparison and figures are written under `experiments/alae_man_woman/quality/`.

## Four-direction attribute comparison

[Figure 3 and numerical results](figure3/README.md) compare SU-VarEOT, VarEOT and U-LightOT on both gender and age translations using the published Light UOT classifiers. This comparison uses seed 42, three penalties and the fixed 20,000-update budget.
