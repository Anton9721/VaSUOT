# FFHQ Man → Woman: matched ULA comparison

Mean ± sample SD across training seeds 42, 137 and 271.

| Method | FID ↓ | LPIPS (original input → translation) ↓ |
|---|---:|---:|
| SU-VarEOT | 23.11 ± 7.51 | 0.604 ± 0.005 |
| VarEOT | 15.78 ± 5.30 | 0.611 ± 0.009 |
| U-LightOT | 28.04 ± 0.34 | 0.626 ± 0.000 |

[Conditional translations](man_woman_grid.png) · [Per-seed scores](by_seed.csv)

Every fit uses the labeled examples in the first 60,000 FFHQ entries and 20,000 optimizer updates. All three methods use ε = 1 and ULA initialized at the input, with η = 0.001 and 1,000 steps. The target penalty for SU-VarEOT is 256. Balanced VarEOT enforces both marginals. U-LightOT uses KL penalties of 256 on both marginals throughout training. Its conditional mixture score is checked against the authors’ log-density gradient. The reported U-LightOT scores measure fixed-budget ULA.

FID uses all 4,351 labeled test sources and the common set of 5,572 ALAE-reconstructed target faces. AlexNet LPIPS v0.1 uses all 130 available original test source photographs. All models share the split, chains’ starting points, random-number seeds, decoder noise, and metric implementations. The table uses the three complete-data SU-VarEOT refits. Its separately selected validation-fit checkpoint is documented in the earlier report.

VarEOT and SU-VarEOT use two MLPs with three 256-wide hidden layers, batch size 256, K = 256 and an EMA potential. U-LightOT uses the authors’ 10-component diagonal parameterization, a matched batch size of 256, and the authors’ ALAE optimizer schedule. The shared ULA settings were selected for SU-VarEOT. This is a fixed-protocol comparison.

The grid fixes training seed 42 and uses the first three sources from the earlier reconstruction-LPIPS ranking. Each row shows an original source followed by three draws for each method. Within a row the decoder noise is fixed and ULA draws use common innovations across methods.

[VarEOT notebook](https://github.com/DrEternity/VarEOT/blob/main/notebooks/VarEOT_alae.ipynb) · [Light Unbalanced OT](https://arxiv.org/abs/2303.07988)

## Training budget

Each fit consumed 5,120,000 source and 5,120,000 target draws on the same RTX 2060 SUPER. SU-VarEOT and VarEOT each used 256 Monte Carlo samples per source. U-LightOT evaluated its analytic mixture objective.

Observed mean training wall time per seed was 11.2 minutes for SU-VarEOT, 11.7 for VarEOT and 2.5 for U-LightOT. Training and evaluation jobs shared the GPU for part of the run. [Per-seed budget and times](budget.csv)
