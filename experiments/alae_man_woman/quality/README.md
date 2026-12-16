# SU-VarEOT on FFHQ Man → Woman

The selected configuration uses the constant training recipe, ε = 1, τ = 256, 20,000 optimizer updates, and 1000 ULA steps with η = 0.001. The mean test FID over three independent training seeds is **23.11** (range 14.66–29.03). The original τ = 16 pilot gives **31.72** at the same inference budget.

[Frozen validation-selected checkpoint](test/frozen_checkpoint.png) · [Selected configuration after refitting](test/man_woman.png) · [Pilot and three refits](test/comparison.png) · [Three conditional draws](test/conditional.png)

## Fixed test set

The first 60,000 FFHQ entries supplied the training split. The last 10,000 entries contain 4,351 labeled sources, 5,572 labeled targets and 77 entries with missing attributes. FID compares all translated sources to the reconstructed target set. Original photographs were distributed for the first 300 test IDs. All 130 labeled sources in those files contribute to input–translation LPIPS. The seven displayed examples were selected by ALAE reconstruction quality alone. Their IDs and the full source cohort are fixed across runs.

| Fit | ULA steps | FID ↓ | Original→translation LPIPS ↓ | Predicted target | Source age group kept |
|---|---:|---:|---:|---:|---:|
| pilot | 1000 | 31.72 | 0.594 | 57.8% | 83.4% |
| validationfit | 1000 | 9.89 | 0.634 | 87.1% | 84.6% |
| s137 | 1000 | 29.03 | 0.602 | 55.9% | 83.8% |
| s271 | 1000 | 25.65 | 0.600 | 66.1% | 83.8% |
| s42 | 1000 | 14.66 | 0.609 | 70.1% | 84.8% |
| s42 | 2 | 10.60 | 0.628 | 79.1% | 83.2% |
| s42 | 10 | 14.38 | 0.610 | 71.2% | 84.9% |

The original-to-reconstruction LPIPS of the frozen ALAE alone is 0.547 on those 130 photographs. LPIPS measures visual change and cannot establish successful translation by itself. The validationfit row evaluates the exact frozen selection checkpoint before full-data refits. The target and age columns use evaluation-only latent classifiers trained on official annotations. Their held-out test balanced accuracies are 94.4% and 92.2%. Age preservation compares the predicted output age group with source annotations among 3,662 eligible sources (16–44 and >44). These classifiers are an independent diagnostic and differ from the classifiers used in Light UOT.

## Selection and training

Screening covered 57 checkpoint, penalty and sampler combinations with 512 validation examples in each domain. Confirmation compared 12 finalists with a disjoint 1,024 examples per domain. The selected candidate had confirmation FID 28.88 and reconstruction-to-translation LPIPS 0.527. Small-sample validation FID has a different finite-sample bias from full-test FID. All final refits used the complete labeled training split and the configuration frozen in [selection.json](selection.json).

Final refit times were 9.8, 13.2, 10.7 minutes for seeds 42, 137 and 271. Each fit used batch size 256, K = 256 and the same two 256-wide, three-hidden-layer MLPs. The calibrated effective-potential parameterization, the training budget and the target penalty can all differ from the pilot, so the pilot comparison alone does not isolate a causal effect of τ.

In the constant-rate τ = 256 fit, continuing from 20,000 to 30,000 updates destabilized the learned potential. The mean two-step displacement in latent space rose from about 24 to 1,253. The 40,000-update checkpoint saturated the validation partition exponential. The additional validation arm lowered the learning rate and clipped the gradient norm. A final late-cooldown arm preserved the original optimizer to update 20,000 before lowering its learning rate. All training recipes used the same disjoint confirmation rule.

[Training diagnostics](training.png) · [Paired KID uncertainty](paired_kid.csv) · [Validation curves](validation.png) · [Screening values](screen.csv) · [Confirmation values](confirmation.csv) · [Per-run test metrics](test/metrics.csv) · [Selection protocol](protocol.md)

The benchmark uses a frozen FFHQ ALAE encoder and decoder. SU-VarEOT is the only trained transport model. The observed performance covers one direction and three refits. [VarEOT §5.2](https://arxiv.org/html/2602.02241v1#S5.SS2) · [Light Unbalanced OT §5.2](https://arxiv.org/html/2303.07988v4#S5.SS2)
