"""Write the benchmark summary from the frozen decision and per-run results."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .tune import STUDY, run_dir
from .train import OUT as PILOT
from .validation import read_rows


def main():
    chosen = json.loads((STUDY / "selection.json").read_text())
    w = chosen["winner"]
    tau, steps, nfe = w["tau"], w["updates"], w["nfe"]
    screen = pd.DataFrame(
        read_rows("screen")
        + read_rows("screen", "decay")
        + read_rows("screen", "cooldown")
    ).sort_values(["tau", "updates", "nfe"])
    confirm = pd.DataFrame(
        read_rows("confirmation")
        + read_rows("confirmation", "decay")
        + read_rows("confirmation", "cooldown")
    ).sort_values("fid")
    screen.to_csv(STUDY / "screen.csv", index=False)
    confirm.to_csv(STUDY / "confirmation.csv", index=False)
    test = pd.read_csv(STUDY / "test/metrics.csv")
    primary = test[(test.fit.isin(["s42", "s137", "s271"])) & (test.nfe == nfe)]
    direct = test[test.fit == "pilot"].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    colors = dict(
        zip(
            sorted(screen.tau.unique()),
            plt.get_cmap("viridis")(np.linspace(0.12, 0.85, screen.tau.nunique())),
        )
    )
    for (t, recipe), sub in screen.groupby(["tau", "recipe"]):
        sub = sub[sub.nfe == nfe].sort_values("updates")
        ax[0].plot(
            sub.updates / 1000,
            sub.kid * 1000,
            {"decay": "o--", "cooldown": "s:"}.get(recipe, "o-"),
            color=colors[t],
            label=f"τ = {t}" + (f" · {recipe}" if recipe != "constant" else ""),
        )
    ax[0].set_yscale("symlog", linthresh=10)
    ax[0].set(
        xlabel="Training updates (thousands)",
        ylabel="Validation KID × 1000",
        title=f"Screening at {nfe} ULA steps",
    )
    ax[0].legend(frameon=False, fontsize=9)
    for (t, recipe), sub in confirm.groupby(["tau", "recipe"]):
        ax[1].scatter(
            sub.lpips,
            sub.fid,
            s=48,
            marker={"decay": "D", "cooldown": "s"}.get(recipe, "o"),
            color=colors[t],
            label=f"τ = {t}" + (f" · {recipe}" if recipe != "constant" else ""),
        )
    ax[1].scatter(
        [w["lpips"]],
        [w["fid"]],
        s=185,
        marker="*",
        edgecolor="black",
        color="#ffbd36",
        label="Selected",
        zorder=4,
    )
    ax[1].set(
        xlabel="LPIPS to reconstructed input",
        ylabel="Validation FID",
        title="Confirmation on 1,024 held-out sources",
    )
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.18)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(STUDY / "validation.png", dpi=165)
    plt.close(fig)
    diagnostics = []
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    for recipe, color in [
        ("constant", "#226d87"),
        ("decay", "#a65c29"),
        ("cooldown", "#607936"),
    ]:
        d = pd.read_json(run_dir(256, 42, False, recipe) / "trace.jsonl", lines=True)
        d["recipe"] = recipe
        diagnostics.append(d)
        val = d.dropna(subset=["target_log_mass"])
        axes[0].plot(val.step / 1000, val.target_log_mass, color=color, label=recipe)
        axes[1].plot(
            val.step / 1000, 100 * val.validation_clip, color=color, label=recipe
        )
    axes[0].set_yscale("symlog", linthresh=0.1)
    axes[0].set(
        ylabel="Log mean target mass ratio", title="EMA potential on held-out targets"
    )
    axes[1].set(
        ylabel="Partition logits clipped (%)",
        title="Numerical clipping on held-out pairs",
    )
    for axis in axes:
        axis.axvline(20, color="grey", ls=":", lw=1)
        axis.set_xlabel("Training updates (thousands)")
        axis.grid(alpha=0.15)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(STUDY / "training.png", dpi=165)
    plt.close(fig)
    pd.concat(diagnostics, ignore_index=True).to_csv(
        STUDY / "training_diagnostics.csv", index=False
    )
    summary = primary[
        [
            "fid",
            "original_lpips_mean",
            "predicted_target_fraction",
            "source_age_group_preservation",
        ]
    ].agg(["mean", "std", "min", "max"])
    summary.to_csv(
        STUDY / "test/primary_summary.csv", index_label="across_training_seeds"
    )
    raw = json.loads((STUDY / "test/attribute_test.json").read_text())
    ref = json.loads((PILOT / "summary.json").read_text())
    duration = [
        pd.read_json(run_dir(tau, s, True) / "trace.jsonl", lines=True).elapsed_s.iloc[
            -1
        ]
        for s in [42, 137, 271]
    ]
    lines = [
        "# SU-VarEOT on FFHQ Man → Woman",
        "",
        f"The selected configuration uses the {w['recipe']} training recipe, ε = 1, τ = {tau}, {steps:,} optimizer updates, and {nfe} ULA steps with η = {w['eta']:g}. The mean test FID over three independent training seeds is **{primary.fid.mean():.2f}** (range {primary.fid.min():.2f}–{primary.fid.max():.2f}). The original τ = 16 pilot gives **{direct.fid:.2f}** at the same inference budget.",
        "",
        "[Frozen validation-selected checkpoint](test/frozen_checkpoint.png) · [Selected configuration after refitting](test/man_woman.png) · [Pilot and three refits](test/comparison.png) · [Three conditional draws](test/conditional.png)",
        "",
        "## Fixed test set",
        "",
        "The first 60,000 FFHQ entries supplied the training split. The last 10,000 entries contain 4,351 labeled sources, 5,572 labeled targets and 77 entries with missing attributes. FID compares all translated sources to the reconstructed target set. Original photographs were distributed for the first 300 test IDs. All 130 labeled sources in those files contribute to input–translation LPIPS. The seven displayed examples were selected by ALAE reconstruction quality alone. Their IDs and the full source cohort are fixed across runs.",
        "",
        "| Fit | ULA steps | FID ↓ | Original→translation LPIPS ↓ | Predicted target | Source age group kept |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pd.concat(
        [
            test[test.fit.isin(["pilot", "validationfit"])],
            primary,
            test[(test.fit == "s42") & (test.nfe != nfe)],
        ]
    ).itertuples():
        lines.append(
            f"| {row.fit} | {row.nfe} | {row.fid:.2f} | {row.original_lpips_mean:.3f} | {100 * row.predicted_target_fraction:.1f}% | {100 * row.source_age_group_preservation:.1f}% |"
        )
    lines += [
        "",
        f"The original-to-reconstruction LPIPS of the frozen ALAE alone is {ref['means']['reconstruction_lpips']:.3f} on those 130 photographs. LPIPS measures visual change and cannot establish successful translation by itself. The validationfit row evaluates the exact frozen selection checkpoint before full-data refits. The target and age columns use evaluation-only latent classifiers trained on official annotations. Their held-out test balanced accuracies are {raw['gender']['balanced_accuracy']:.1%} and {raw['age']['balanced_accuracy']:.1%}. Age preservation compares the predicted output age group with source annotations among {int(direct.age_eligible_sources):,} eligible sources (16–44 and >44). These classifiers are an independent diagnostic and differ from the classifiers used in Light UOT.",
        "",
        "## Selection and training",
        "",
        f"Screening covered {len(screen)} checkpoint, penalty and sampler combinations with 512 validation examples in each domain. Confirmation compared {len(confirm)} finalists with a disjoint 1,024 examples per domain. The selected candidate had confirmation FID {w['fid']:.2f} and reconstruction-to-translation LPIPS {w['lpips']:.3f}. Small-sample validation FID has a different finite-sample bias from full-test FID. All final refits used the complete labeled training split and the configuration frozen in [selection.json](selection.json).",
        "",
        f"Final refit times were {', '.join(f'{v / 60:.1f}' for v in duration)} minutes for seeds 42, 137 and 271. Each fit used batch size 256, K = 256 and the same two 256-wide, three-hidden-layer MLPs. The calibrated effective-potential parameterization, the training budget and the target penalty can all differ from the pilot, so the pilot comparison alone does not isolate a causal effect of τ.",
        "",
        "In the constant-rate τ = 256 fit, continuing from 20,000 to 30,000 updates destabilized the learned potential. The mean two-step displacement in latent space rose from about 24 to 1,253. The 40,000-update checkpoint saturated the validation partition exponential. The additional validation arm lowered the learning rate and clipped the gradient norm. A final late-cooldown arm preserved the original optimizer to update 20,000 before lowering its learning rate. All training recipes used the same disjoint confirmation rule.",
        "",
        "[Training diagnostics](training.png) · [Paired KID uncertainty](paired_kid.csv) · [Validation curves](validation.png) · [Screening values](screen.csv) · [Confirmation values](confirmation.csv) · [Per-run test metrics](test/metrics.csv) · [Selection protocol](protocol.md)",
        "",
        "The benchmark uses a frozen FFHQ ALAE encoder and decoder. SU-VarEOT is the only trained transport model. The observed performance covers one direction and three refits. [VarEOT §5.2](https://arxiv.org/html/2602.02241v1#S5.SS2) · [Light Unbalanced OT §5.2](https://arxiv.org/html/2303.07988v4#S5.SS2)",
    ]
    (STUDY / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
