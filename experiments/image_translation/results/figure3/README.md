# FFHQ latent translations · Keep and target accuracy

## Paper results

The [paper figure](../paper/alae-accuracy.pdf) and [paper scores](../paper/metrics.csv) replace the divergent Woman → Man VarEOT fit with a [refit](refit.csv). The other 27 points are unchanged. The refit uses seed 42, 20,000 updates and cosine decay from 8 × 10⁻⁷ to 8 × 10⁻⁸. The gradient norm limit of 1,000 per network never activated. The largest observed norm was 12.77.

The [stability check](stability.csv) uses the same 512 training inputs and ULA noise at 16,000, 18,000 and 20,000 updates. Relative displacement is the mean distance between successive outputs divided by the previous mean output norm. It fell from 0.38% to 0.27%. The column `clipped` counts capped exponentials. The other two clipping counters track gradient clipping per network. These checks assess numerical stability only. The low Target score (23.71%) alongside high Keep (92.50%) may reflect undertraining.

After the original sweep below, run these commands from the repository root to reproduce the paper results.

```sh
uv run --locked --extra image-translation python -m experiments.image_translation.figure3_stability
uv run --locked --extra image-translation python -m experiments.image_translation.paper_assets
```

## Original sweep

[Four panels (PNG)](figure3.png) · [Vector PDF](figure3.pdf) · [Scores and counts](metrics.csv) · [Training logs and checkpoint index](budget.csv) · [Classifier diagnostics](classifiers.csv)

This comparison uses the [Man → Woman training and inference budget](../comparison/README.md) with the accuracy definitions from [Light Unbalanced Optimal Transport, Figure 3](https://arxiv.org/html/2303.07988v4#S5.F3). The four panels use the same test examples for every method within each direction. Higher values on both axes are better. The axis ranges adapt to each panel.

| Direction | Source count | X · Target | Y · Keep |
|---|---:|---|---|
| Young → Adult | 6,544 | Predicted adult | Original gender retained |
| Adult → Young | 1,651 | Predicted young | Original gender retained |
| Man → Woman | 4,351 | Predicted female | Original age group retained |
| Woman → Man | 5,572 | Predicted male | Original age group retained |

Each score is a percentage of all test sources, including failed translations. Keep compares the predicted attribute of the transported latent with the **source annotation**. Target compares the other predicted attribute with the desired class. The scores are separate marginal accuracies. Neither conditions on the other.

The [authors' notebook](https://github.com/milenagazdieva/LightUnbalancedOptimalTransport/blob/16be317eef00431dd6c118ab5511940199fd5010/notebooks/ULightOT_alae.ipynb) specifies the masks and [two MLPs](https://github.com/milenagazdieva/LightUnbalancedOptimalTransport/tree/16be317eef00431dd6c118ab5511940199fd5010/checkpoints). We use the executable age cutoffs where the appendix is ambiguous. For age translations, Young is 17–44 inclusive and Adult is 45+. Gender translations use all gender-labeled faces, including children, with age retention measured by the binary threshold age > 44. FFHQ IDs 0–59,999 supply training latents and 60,000–69,999 supply test latents. Frozen classifiers operate directly on 512-D ALAE latents with rounded sigmoid probabilities. Their accuracies on original test codes are in [classifiers.csv](classifiers.csv). These are proxy measurements of attributes. They do not measure identity preservation or visual quality.

## Matched budget

- One training seed (42). SU-VarEOT relaxes the target marginal at τ = 16, 64, 256. U-LightOT uses the same τ on both marginals. VarEOT is balanced and has no τ. Lines connect points in increasing τ order. They do not indicate variability across seeds.
- Each fit uses 20,000 updates with 256 examples per domain per update and ε = 1. SU-VarEOT and VarEOT use the same 256-sample Monte Carlo estimator budget, 3 × 256 hidden SiLU networks and EMA. U-LightOT uses ten diagonal components and the existing optimizer schedule. At τ = 16 the initial U-LightOT gradients can exceed 10¹⁷⁰. To prevent overflow when squaring them, the clipping norm is evaluated after rescaling, and the scalar mass optimizer scales its gradient and Adam epsilon by the same constant.
- One conditional draw per source via 1,000 ULA steps, η = 0.001, initialized at the source, common innovations across methods and τ. This includes U-LightOT, which the paper instead samples directly. The methods, budgets, ε and penalty grid are specific to this repository. Only the metric protocol and panel layout come from Figure 3.
- Three points reuse the complete-data seed-42 Man → Woman models and corresponding saved test samples (τ = 256 and balanced VarEOT). The other 25 are new fits, including full-data Man → Woman at τ = 16 and 64.

## Failed fit and diagnostic refit

The original Woman → Man VarEOT fit fully saturated its partition exponential by update 13,250. Its final translated codes had mean norm 136 million versus about 21 at input. We keep the raw accuracies in the CSV, mark the point with a cross on a broken vertical axis and exclude it from performance conclusions. Predicting male and adult on every input gives a meaningless 100% target and 10.43% keep on this cohort.

A [separate diagnostic refit](retry.csv) used 20,000 updates with the same seed and learning rate reduced from 0.0003 to 0.0001. The final partition clipping fraction was zero and mean output norm 39.62. Its 87.22% target and 11.74% keep indicate very poor age retention. This extra fit does not replace the original observation. To reproduce it, run `uv run --locked --extra image-translation python -m experiments.image_translation.figure3_retry` after the main sweep.

The U-LightOT losses and pre-clipping gradients at τ = 16 remained very large at update 20,000. Interpret measurements as fixed-budget results. Convergence is not established by finite output codes.

## Reproduction

Use the [local CUDA environment and FFHQ assets](../../README.md#setup), including age.npy and the original seed-42 comparison checkpoints. Run from the repository root. The evaluator downloads the two pinned classifier state dictionaries if absent, verifies SHA-256 and caches them under checkpoints/alae_figure3/attributes. Generated models, training traces and translated latents stay under checkpoints/alae_figure3. Use a fresh cache if changing the protocol.

```sh
uv run --locked --extra image-translation python -m experiments.image_translation.figure3_train
uv run --locked --extra image-translation python -m experiments.image_translation.figure3_eval
uv run --locked --extra image-translation python -m experiments.image_translation.figure3_report
```

The evaluator also supports `--watch` during training. The report checks all 28 results, checkpoint metadata, training traces, test indices and counts before rendering.

The archived budget CSV retains the original path of the [seed-42 SU-VarEOT checkpoint](../quality/test/model_s42.pt) for provenance.
