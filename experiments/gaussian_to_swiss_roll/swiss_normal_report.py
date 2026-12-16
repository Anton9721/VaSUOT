"""Swiss-roll normal-noise tables and figures from finite ULA chains."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.gaussian_to_swiss_roll.swiss_noise_ula import MAIN, METHODS, RESULTS, N
from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import BINS, FIRST, LAST, profile, project
from experiments.gaussian_to_swiss_roll.swiss_normal_noise import BAL, DATA, LEVELS, NORMAL_SPIRAL, SEEDS, SU
from experiments.gaussian_to_swiss_roll.swiss_plan_figures import FIG, illustrate
from experiments.gaussian_to_swiss_roll.swiss_variance_figure import variance_figure
from experiments.gaussian_to_swiss_roll.report.prepare import COLORS, TAB, table
from experiments.gaussian_to_swiss_roll.synthetic_suite import samplers


def profiles_and_plans():
    angles = (FIRST + (np.arange(BINS) + 0.5) * (LAST - FIRST) / BINS) / np.pi
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.8), layout="constrained")
    for ax, sigma, condition in zip(axes, LEVELS, ("clean", "noisy"), strict=True):
        target_profiles = []
        for seed in SEEDS:
            _, target = samplers(NORMAL_SPIRAL, sigma, 91_000_000 + seed, "cpu")
            target_profiles.append(
                profile(project(target.sample(131072).numpy()))[1]["variance"]
            )
        ax.plot(angles, np.mean(target_profiles, axis=0), "k--", lw=1.5, label="Target")
        panels = []
        x = y = None
        for method in METHODS:
            data = [
                pd.read_csv(RESULTS / f"small_{method}_{seed}_{condition}_profile.csv")
                for seed in SEEDS
            ]
            for d in data:
                np.testing.assert_array_equal(d.bin, np.arange(BINS))
            ax.plot(
                angles,
                np.mean([d.variance for d in data], axis=0),
                color=COLORS[method],
                label=method,
            )
            with np.load(RESULTS / f"small_{method}_{SEEDS[0]}_{condition}.npz") as f:
                if panels:
                    np.testing.assert_array_equal(x, f["source"])
                    np.testing.assert_array_equal(y, f["target"])
                x, y = f["source"], f["target"]
                panels.append((method, f["cloud"], f["conditional"]))
        label = f"{condition.capitalize()} target"
        illustrate(f"ula_plan_{condition}", x, y, panels, label)
        ax.set(
            title=label,
            xlabel=r"Projected angle $t/\pi$",
            ylabel="Local normal variance",
            ylim=(0, None),
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_yscale("symlog", linthresh=1e-5)
    axes[0].set_yticks([0, 1e-4, 1e-3, 1e-2], labels=["0", "0.0001", "0.001", "0.01"])
    axes[0].legend(fontsize=7, ncol=2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"ula_noise_profile.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)
    variance_figure()


def assets():
    d = pd.read_csv(RESULTS / "runs.csv")
    pairs = pd.read_csv(RESULTS / "paired.csv")
    primary = pairs.query("setting == 'small' and time == 8")
    outputs = d.query("setting == 'small' and time == 8")
    assert len(outputs) == len(METHODS) * len(LEVELS) * len(SEEDS)
    assert (outputs.n == N).all() and (outputs.bins_evaluable == BINS).all()
    assert primary[["clean", "noisy", "response"]].notna().all().all()
    fine = pairs.query(
        "setting == 'small' or (setting in ['validation', 'half'] and time == 8)"
    )
    assert fine[["clean", "noisy", "response"]].notna().all().all()
    rows, seeds, diag, sensitivity, timing, densities = [], [], [], [], [], []
    target = outputs[outputs.method == SU].groupby("sigma").mean(numeric_only=True)
    target_noise = target.loc[LEVELS[-1], "target_variance"]
    np.testing.assert_allclose(
        target_noise - target.loc[0.0, "target_variance"], primary.target_delta.mean()
    )
    densities.append(
        ["Held-out target", *(f"{100 * k:.1f}" for k in target.target_low_density)]
    )
    for m in METHODS:
        p = primary[primary.method == m].sort_values("seed")
        v = outputs[outputs.method == m]
        rows.append(
            [
                m,
                f"{p.clean.mean():.5f}",
                f"{p.noisy.mean():.5f}",
                f"{p.delta.mean():+.5f}",
                f"{p.response.mean() * 100:.1f}",
            ]
        )
        seeds.append([m, *(f"{100 * r:.1f}" for r in p.response)])
        by_sig = v.groupby("sigma")
        diag.append(
            [
                m,
                int(v.min_bin_count.min()),
                *(f"{100 * k:.1f}" for k in by_sig.coverage_tv.mean()),
                *(f"{100 * k:.1f}" for k in by_sig.endpoint_fraction.mean()),
            ]
        )
        densities.append([m, *(f"{100 * k:.1f}" for k in by_sig.low_density.mean())])
        for setting in ("validation", "half"):
            val = pairs.query(
                "method == @m and setting == @setting and time == 8"
            ).iloc[0]
            sensitivity.append(
                [
                    m,
                    "25" if setting == "validation" else "12.5",
                    f"{val.clean:.5f}",
                    f"{val.noisy:.5f}",
                    f"{val.response * 100:.1f}",
                ]
            )
        t = (
            pairs.query("method == @m and setting == 'small'")
            .groupby("time")
            .mean(numeric_only=True)
        )
        timing.append([m, *(f"{r.clean:.5f} / {r.noisy:.5f}" for r in t.itertuples())])
    table(
        "normal_metrics",
        [
            "Method",
            r"$V_\perp$ clean",
            r"$V_\perp$ noisy",
            r"$\Delta V_\perp$",
            r"$100R$ (\%)",
        ],
        rows,
    )
    table("normal_seeds", ["Method", *(f"Seed {s}" for s in SEEDS)], seeds)
    table(
        "ula_noise_coverage",
        ["Method", "Min. count", "TV clean", "TV noisy", "Ends clean", "Ends noisy"],
        diag,
    )
    table(
        "ula_noise_step",
        [
            "Method",
            r"$10^6\eta$",
            r"$V_\perp$ clean",
            r"$V_\perp$ noisy",
            r"$100R$ (\%)",
        ],
        sensitivity,
    )
    steps = pairs.query("time == 8 and setting in ['validation', 'half']").pivot(
        index="method", columns="setting", values="response"
    )
    differences = 100 * (steps["half"] - steps["validation"]).abs()
    refinement = " and ".join(
        f"{100 * steps.loc[SU, key]:.1f}" for key in ("validation", "half")
    )
    (TAB / "ula_noise_refinement.tex").write_text(
        f"SU's paired responses at the two resolutions are {refinement} percent. "
        f"The largest absolute response change across the three methods is {differences.max():.1f} percentage points. "
        "These checks measure the sensitivity of the thickness estimate at the tested resolutions."
    )
    table("ula_noise_time", ["Method", "Time 2", "Time 4", "Time 8"], timing)
    table("normal_density", ["Distribution", r"Clean (\%)", r"Noisy (\%)"], densities)
    (TAB / "normal_target.tex").write_text(f"{target_noise:.5f}")
    old = pd.read_csv(DATA / "retention.csv").query(
        "estimator == 'inference' and method == @SU"
    )
    coarse = pairs.query(
        "setting == 'default' and method == @SU and seed == 42 and time == 8"
    ).iloc[0]
    small = primary.query("method == @SU and seed == 42").iloc[0]
    curvatures = pd.read_csv(RESULTS / "normal_curvature.csv")
    k = (
        curvatures.query("method == @SU")
        .groupby("sigma")
        .fraction_over_euler_limit.mean()
    )
    max_multiplier = MAIN * curvatures.query("sigma == 0").maximum.max()
    (TAB / "ula_noise_sign.tex").write_text(
        f"The earlier 8192-chain run gave SU-VarEOT clean {old.clean_variance.mean():.4f} and noisy "
        f"{old.noisy_variance.mean():.4f}, hence $100R={100 * old.response.mean():.1f}\\%$. "
        f"On the same new seed-42 test inputs the coarse step gave {coarse.clean:.4f} and {coarse.noisy:.4f}. "
        f"Reducing the step 100-fold at fixed time moved the clean variance to {small.clean:.5f} and "
        f"the noisy variance to {small.noisy:.5f}. The inflated clean control reversed the sign.\n\n"
        "The clean fit confines points to a thin spiral. Its transverse drift changes rapidly over a short distance. "
        "Writing $\\kappa$ for the normal curvature of the negative log conditional at the curve, "
        "a local quadratic approximation multiplies a normal offset by $1-\\eta\\kappa$ per deterministic Euler update. "
        f"At the coarse step, $\\eta\\kappa>2$ at {100 * k.loc[0.0]:.1f}\\% of the 1500 angles evaluated "
        f"on average across the three clean SU fits and {100 * k.loc[LEVELS[-1]]:.1f}\\% for the noisy fits. "
        f"At the primary step, the largest measured product on either neural clean fit was {max_multiplier:.2f}."
    )
    old_measurements = pd.read_csv(DATA / "measurements.csv")
    old_balanced = old_measurements[
        (old_measurements.method == BAL)
        & (old_measurements.estimator == "inference")
        & (old_measurements.sigma == 0)
    ].sort_values("seed")
    counts = ", ".join(str(n) for n in old_balanced.bins_evaluable)
    balanced_min = int(
        outputs.query("method == @BAL and sigma == 0").min_bin_count.min()
    )
    (TAB / "ula_noise_missing.tex").write_text(
        f"The earlier clean VarEOT run supplied sample variances for {counts} of 24 bins at seeds "
        f"42, 137 and 271. The across-seed score was therefore undefined. "
        f"The revised clean VarEOT test covers all 24 bins on each seed with at least {balanced_min} interior endpoints per bin."
    )
    # Report both distance to the noisy target and thickness above the clean curve.
    means = primary.groupby("method").mean(numeric_only=True)
    most_faithful = (means.noisy - target_noise).abs().idxmin()
    (TAB / "ula_noise_comparison.tex").write_text(
        f"{most_faithful} has the smallest absolute error in noisy-target thickness "
        f"({abs(means.loc[most_faithful, 'noisy'] - target_noise):.5f}). "
        f"SU's noisy output has {means.loc[SU, 'noisy'] / target_noise:.2f} times the transverse "
        "variance of the noisy target. U-LightOT starts from a broader clean output, so its "
        "paired response can be close to 100 percent even when the noisy output is too thick. "
        "Three training seeds give a descriptive comparison at these settings."
    )
    profiles_and_plans()


if __name__ == "__main__":
    assets()
