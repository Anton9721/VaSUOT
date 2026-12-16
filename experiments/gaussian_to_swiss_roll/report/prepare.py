"""Build Swiss-roll figures and tables for the three studied solvers."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from experiments.gaussian_to_swiss_roll.transport_validation import (
    SWISS,
    SU,
    BAL,
)
from experiments.gaussian_to_swiss_roll.synthetic_suite import artifact_dir, Run, SEEDS
from experiments.gaussian_to_swiss_roll.light_benchmark import LIGHT

METHODS = (SU, BAL)
ALL_METHODS = (*METHODS, LIGHT)

TAG = {SWISS: "swiss"}
COLORS = {SU: "#176d82", LIGHT: "#c75c27", BAL: "#766194"}
FIG = HERE / "figures"
TAB = HERE / "tables"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#233b46",
        "axes.titleweight": "semibold",
        "font.family": "DejaVu Sans",
        "savefig.bbox": "tight",
    }
)


def read(task, file, new=True):
    path = artifact_dir(task) / "results"
    if new:
        path = path / "postfit"
    return pd.read_csv(path / (file + ".csv"))


def study_data(task, name):
    return pd.read_csv(artifact_dir(task) / "results/study" / (name + ".csv"))


def endpoints(task):
    p = artifact_dir(task) / "results"
    with (
        np.load(p / "postfit/samples.npz") as original,
        np.load(p / "study/light_samples.npz") as light,
    ):
        np.testing.assert_array_equal(original["source"], light["source"])
        return {
            **{k: original[k] for k in ("source", "target", SU, BAL)},
            LIGHT: light["endpoints"],
        }


def table(name, headers, rows):
    fmt = "l" + "r" * (len(headers) - 1)
    txt = [
        r"\begin{tabular}{@{}" + fmt + r"@{}}\toprule",
        " & ".join(headers) + r" \\ \midrule",
    ]
    for row in rows:
        txt.append(" & ".join(map(str, row)) + r" \\")
    txt.append(r"\bottomrule\end{tabular}")
    (TAB / (name + ".tex")).write_text("\n".join(txt) + "\n")


def pm(values, d=3, mul=1):
    arr = np.array(values) * mul
    return f"${arr.mean():.{d}f}\\pm{arr.std(ddof=1):.{d}f}$"


def figout(fig, name):
    fig.savefig(FIG / (name + ".pdf"), pad_inches=0.05, dpi=150)
    plt.close(fig)


def draw_background(task, ax, lim):
    t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 512)
    ax.plot(
        t * np.cos(t) / 7.5, t * np.sin(t) / 7.5, color="#849599", lw=0.85, zorder=0
    )
    ax.set(xlim=lim[:2], ylim=lim[2:], aspect="equal")
    ax.tick_params(labelsize=7)


def movement(task):
    p = artifact_dir(task) / "results" / "postfit"
    paths = np.load(p / "paths.npz")
    samples = endpoints(task)
    lim = (-3.4, 3.4, -3.4, 3.4)
    colors = np.where(samples["source"][:, 0] < 0, "#2c8296", "#c7713b")
    fig, axes = plt.subplots(1, 4, figsize=(10.1, 2.6), layout="constrained")
    for ax, frame, step in zip(axes, paths[SU + "_frames"], paths[SU + "_frame_steps"]):
        draw_background(task, ax, lim)
        ax.scatter(
            frame[:, 0],
            frame[:, 1],
            c=colors,
            s=3,
            alpha=0.5,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(f"Step {step}", fontsize=10)
    figout(fig, TAG[task] + "_frames")
    idx = 0
    tracks = [paths[m + "_illustrated"] for m in METHODS]
    assert all(int(paths[m + "_index"]) == idx for m in METHODS)
    # One common window contains every recorded state of the illustrated path.
    xy = np.concatenate(tracks)
    path_lim = (
        min(lim[0], xy[:, 0].min() - 0.15),
        max(lim[1], xy[:, 0].max() + 0.15),
        min(lim[2], xy[:, 1].min() - 0.15),
        max(lim[3], xy[:, 1].max() + 0.15),
    )
    pf, axes = plt.subplots(1, 2, figsize=(7.4, 2.75), layout="constrained")
    for ax, m, track in zip(axes, METHODS, tracks):
        draw_background(task, ax, path_lim)
        times = np.arange(len(track))
        lc = LineCollection(
            np.stack((track[:-1], track[1:]), axis=1),
            cmap="viridis",
            norm=plt.Normalize(0, 1),
            linewidths=0.55,
            alpha=0.55,
            rasterized=True,
        )
        lc.set_array(times[1:] / times[-1])
        ax.add_collection(lc)
        ax.scatter(*track[0], facecolors="white", edgecolors="black", s=37, zorder=4)
        ax.scatter(
            *track[-1],
            c="#d64829",
            marker="X",
            s=48,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
        )
        ax.set_title(f"{m} · {times[-1]} steps", fontsize=9)
        np.testing.assert_array_equal(track[-1], samples[m][idx])
    pf.colorbar(lc, ax=axes, shrink=0.72, label="Fraction of chain")
    figout(pf, TAG[task] + "_paths")
    mf, axes = plt.subplots(1, 4, figsize=(10.1, 2.35), layout="constrained")
    for ax, m in zip(axes, ["target", *ALL_METHODS]):
        draw_background(task, ax, lim)
        arr = samples[m]
        ax.scatter(
            *arr.T,
            c=("#558a67" if m == "target" else colors),
            s=2.3,
            alpha=0.5,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(m.capitalize() if m == "target" else m, fontsize=9)
    figout(mf, TAG[task] + "_endpoints")
    return idx


def main_results():
    from experiments.gaussian_to_swiss_roll.transport_validation import split
    from vasuot.metrics import energy_distance

    base = read(SWISS, "test_metrics")
    main = pd.concat(
        [
            base[
                base.method.isin(ALL_METHODS) & base.setting.isin(["selected", "grid"])
            ],
            study_data(SWISS, "light_metrics"),
        ],
        ignore_index=True,
    )
    assert len(main) == 9 and not main.duplicated(["method", "seed"]).any()
    assert main.groupby("method").seed.nunique().to_dict() == {
        m: 3 for m in ALL_METHODS
    }
    folder = artifact_dir(SWISS) / "results/study"
    main.to_csv(folder / "comparison.csv", index=False)
    rows = []
    for m in ALL_METHODS:
        d = main[main.method == m]
        rows.append([m, pm(d.energy), pm(d.vcond), pm(d.cost), pm(d.w2)])
    table(
        "comparison",
        ["Method", "Energy distance", r"$V_{\rm cond}$", "Cost", r"$W_2$"],
        rows,
    )
    detail = []
    for seed in SEEDS:
        _, y = split(SWISS, seed, 12_000_000, 1024)
        _, independent = split(SWISS, seed, 35_000_000, 1024)
        detail.append(dict(seed=seed, target_vs_target=energy_distance(independent, y)))
    pd.DataFrame(detail).to_csv(folder / "target_control.csv", index=False)
    trial = main.set_index(["seed", "method"])
    table(
        "seeds",
        ["Seed", *ALL_METHODS, "Target control"],
        [
            [
                s,
                *[f"{trial.loc[(s, m), 'energy']:.3f}" for m in ALL_METHODS],
                f"{val['target_vs_target']:.3f}",
            ]
            for s, val in zip(SEEDS, detail)
        ],
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.4), layout="constrained")
    for ax, field, title in zip(
        axes, ("energy", "vcond"), ("Energy distance", "Conditional variance")
    ):
        for i, m in enumerate(ALL_METHODS):
            v = main[main.method == m].sort_values("seed")[field]
            ax.scatter(i + np.array([-0.10, 0, 0.10]), v, color=COLORS[m], s=20)
            ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=COLORS[m], lw=2)
        ax.set(xticks=range(len(ALL_METHODS)), xticklabels=ALL_METHODS, title=title)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
    figout(fig, "main_metrics")


def fit_diagnostics():
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.45), layout="constrained")
    hist = read(SWISS, "training_history", False)
    for ax, m in zip(axes, (*METHODS, LIGHT)):
        for seed in SEEDS:
            if m == LIGHT:
                d = study_data(SWISS, "light_history").query("seed == @seed")
            else:
                key = Run(method=m, seed=seed).key
                d = hist[(hist.key == key) & (hist.noise == 0.8)]
            ax.plot(
                d.step / 1000,
                d.loss.rolling(5, min_periods=1).mean(),
                lw=0.95,
                label=str(seed),
            )
        ax.set(title=m, xlabel="Updates (thousands)")
        if m == LIGHT:
            ax.set_yscale("log")
            ax.axvline(2, color="grey", ls=":", lw=0.8)
    axes[0].set_ylabel("Training loss")
    axes[-1].legend(fontsize=7)
    figout(fig, "training")
    gaps = read(SWISS, "grid_optimality").query("grid == 72 and main")
    choices = read(SWISS, "ula_choice").set_index("method")
    test = read(SWISS, "test_sampler")
    rows = []
    for m in METHODS:
        d = gaps[gaps.method == m]
        mod = test[test.method == m]
        c = choices.loc[m]
        rows.append(
            [
                m,
                pm(d[d.stage == "early_potential"].dual_gap),
                pm(d[d.stage == "potential"].dual_gap),
                f"{c.eta:g}",
                int(c.steps),
                pm(mod[mod.setting == "default"].score, 2, 1000),
                pm(mod[mod.setting == "selected"].score, 2, 1000),
            ]
        )
    table(
        "optimization",
        [
            "Method",
            "Gap at 2.2k",
            "Final gap",
            r"$\eta$",
            "Steps",
            "Default",
            "Selected",
        ],
        rows,
    )
    l = study_data(SWISS, "light_metrics").set_index("seed")
    rows = []
    for seed in SEEDS:
        h = study_data(SWISS, f"light_extended_history_{seed}").set_index("step")
        ext = study_data(SWISS, f"light_extended_test_{seed}").iloc[0]
        rows.append(
            [
                seed,
                f"{h.loc[20000, 'excess']:.2f}",
                f"{h.loc[40000, 'excess']:.3f}",
                f"{l.loc[seed, 'energy']:.3f}",
                f"{ext.energy:.3f}",
                f"{l.loc[seed, 'vcond']:.3f}",
                f"{ext.vcond:.3f}",
            ]
        )
    table(
        "continuation",
        [
            "Seed",
            "Excess 20k",
            "Excess 40k",
            "ED 20k",
            "ED 40k",
            r"$V$ 20k",
            r"$V$ 40k",
        ],
        rows,
    )


def sweep_tables():
    data = study_data(SWISS, "protocol_ablation")
    for field in ("eps", "tau", "k", "g_width", "xi_width", "components"):
        block = data[data.parameter == field]
        rows = []
        for m in ALL_METHODS:
            b = block[block.method == m]
            for i, (_, r) in enumerate(b.iterrows()):
                row = [
                    m if i == 0 else "",
                    f"{r.value:g}",
                    f"{r.energy:.3f}",
                    f"{r.vcond:.3f}",
                    f"{r.cost:.3f}",
                ]
                if field in ("k", "g_width", "xi_width"):
                    row += [f"{r.gap:.4f}", f"{r.loss_sd:.3f}", f"{r.fit_s:.1f}"]
                rows.append(row)
        name = {
            "eps": r"$\varepsilon$",
            "tau": r"$\tau$",
            "k": "K",
            "g_width": r"$w_g$",
            "xi_width": r"$w_\xi$",
            "grid": "Cells per axis",
            "components": "Components",
        }[field]
        table(
            field,
            ["Method", name, "Energy distance", r"$V_{\rm cond}$", "Cost"]
            + (
                ["Dual gap", "Loss SD", "Fit (s)"]
                if field in ("k", "g_width", "xi_width")
                else []
            ),
            rows,
        )
    replicated = study_data(SWISS, "replicated_penalty")
    table(
        "replicated",
        [r"$\tau$", "Energy distance", r"$V_{\rm cond}$", "Cost"],
        [
            [f"{tau:g}", pm(group.energy), pm(group.vcond), pm(group.cost)]
            for tau, group in replicated.groupby("tau")
        ],
    )
    u = study_data(SWISS, "protocol_ula").set_index(["eta", "steps", "method"])
    rows = []
    for eta, steps in sorted(set((e, n) for e, n, _ in u.index)):
        row = [f"{eta:g}", int(steps)]
        for m in METHODS:
            z = u.loc[(eta, steps, m)]
            row += [f"{z.energy:.3f}", f"{z.vcond:.3f}", f"{z.infer_s:.2f}"]
        rows.append(row)
    table(
        "ula",
        [
            r"$\eta$",
            "Steps",
            "SU ED",
            r"SU $V$",
            "SU (s)",
            "VarEOT ED",
            r"VarEOT $V$",
            "VarEOT (s)",
        ],
        rows,
    )

    heat, axes = plt.subplots(1, 2, figsize=(8, 2.4), layout="constrained")
    arrays = [u.xs(m, level="method").vcond.unstack("steps") for m in METHODS]
    lower = min(a.min().min() for a in arrays)
    upper = max(a.max().max() for a in arrays)
    for ax, m, a in zip(axes, METHODS, arrays):
        img = ax.imshow(a, cmap="viridis", vmin=lower, vmax=upper, aspect="auto")
        ax.set(
            xticks=range(len(a.columns)),
            xticklabels=a.columns,
            yticks=range(len(a.index)),
            yticklabels=[f"{v:g}" for v in a.index],
            xlabel="ULA steps",
            ylabel="Step size",
            title=m,
        )
        for ii in range(a.shape[0]):
            for jj in range(a.shape[1]):
                value = a.iloc[ii, jj]
                ax.text(
                    jj,
                    ii,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black" if value > (upper + lower) * 0.5 else "white",
                )
    heat.colorbar(img, ax=axes, label="Conditional variance", shrink=0.8)
    figout(heat, "ula_spread")

    def at(method, field, value, column):
        return data[
            (data.method == method) & (data.parameter == field) & (data.value == value)
        ][column].item()

    means = replicated.groupby("tau").mean()
    (TAB / "regularization_note.tex").write_text(
        f"Across three SU-VarEOT seeds, increasing the target penalty from 0.25 to one reduced mean ED "
        f"from {means.loc[0.25, 'energy']:.3f} to {means.loc[1.0, 'energy']:.3f}. The change from one to four was smaller. "
        f"At seed 42, U-LightOT had a lower ED at unit penalty than at either extreme. Its native objective excess "
        f"reached {at(LIGHT, 'eps', 1.5, 'native_excess'):.1e} at entropy 1.5; its high-entropy row describes an imperfect fit.\n"
    )
    (TAB / "capacity_note.tex").write_text(
        f"For SU-VarEOT the final dual gap at $K=32$ and $K=256$ was "
        f"{at(SU, 'k', 32, 'gap'):.4f} and {at(SU, 'k', 256, 'gap'):.4f}. "
        f"For VarEOT it was {at(BAL, 'k', 32, 'gap'):.4f} and {at(BAL, 'k', 256, 'gap'):.4f}. "
        "Width and proposal comparisons use one training seed; small differences may depend on initialization.\n"
    )
    (TAB / "ula_note.tex").write_text(
        "At step size 0.0025, increasing the chain length from 40 to 640 increased "
        f"SU-VarEOT conditional variance from {u.loc[(0.0025, 40, SU), 'vcond']:.3f} to "
        f"{u.loc[(0.0025, 640, SU), 'vcond']:.3f}. The shorter chains show less conditional spread. "
        "The main models use 3200 steps, chosen using a separate conditional sampling criterion.\n"
    )


def region_assets():
    from experiments.gaussian_to_swiss_roll.swiss_region_mass import (
        FIRST,
        LAST,
        OUTPUT,
        PRIMARY,
        TAUS,
        centerline,
        regions,
        target_corner,
    )

    observations = pd.read_csv(OUTPUT / "region_counts.csv")
    diagnostics = pd.read_csv(OUTPUT / "region_quadrature.csv")
    numerical = diagnostics.query("cells == 480 and extent == 6 and order == 72")
    ula = observations.query('method == "ULA"')
    target = observations.query('method == "target"')
    rows = []
    for tau in TAUS:
        sample = ula[ula.tau == tau]
        law = numerical[numerical.tau == tau]
        rows.append(
            [
                f"{tau:g}",
                *[
                    pm(sample[sample.region == name].probability, 2, 100)
                    for name in PRIMARY
                ],
                *[
                    f"{100 * law[law.region == name].probability.mean():.{5 if name == 'upper_right' else 2}f}"
                    for name in PRIMARY
                ],
            ]
        )
    table(
        "regions",
        [r"$\tau$", "Off-band", "Between", "Corner", "Off-band", "Between", "Corner"],
        rows,
    )

    targets = target.groupby("region")[["count", "n"]].sum()
    targets["pct"] = 100 * targets["count"] / targets.n
    corner_counts = ula[ula.region == "upper_right"].groupby("tau")["count"].sum()
    main = numerical.set_index(["seed", "tau", "region"]).probability
    max_change = 0.0
    for _, block in diagnostics.groupby(["cells", "extent", "order"]):
        other = block.set_index(["seed", "tau", "region"]).probability
        max_change = max(max_change, 100 * (main - other).abs().max())
    (TAB / "regions_note.tex").write_text(
        f"The noisy target puts {targets.loc['off_band', 'pct']:.2f}\\% outside the band and "
        f"{targets.loc['between_turns', 'pct']:.2f}\\% strictly between turns, estimated with {targets.loc['off_band', 'n']:,} independent draws. "
        f"The corner contains {targets.loc['upper_right', 'count']} target draws; integrating the Gaussian tails along the target curve gives "
        f"{100 * target_corner():.9f}\\%. The corresponding ULA counts are "
        f"{corner_counts.loc[0.25]}, {corner_counts.loc[1.0]} and {corner_counts.loc[4.0]} out of {int(ula[(ula.tau == 1) & (ula.region == 'upper_right')].n.sum()):,} at each penalty. "
        f"Changing mesh resolution, source quadrature order or integration extent changed any numerical regional probability in the sweep by at most {max_change:.2f} percentage points.\n"
    )
    fig, axes = plt.subplots(
        1, 4, figsize=(10.2, 2.65), sharex=True, sharey=True, layout="constrained"
    )
    curve = centerline(np.linspace(FIRST, LAST, 1600))
    axis = np.linspace(-2.8, 2.8, 280)
    xx, yy = np.meshgrid(axis, axis)
    gap = regions(np.column_stack([xx.ravel(), yy.ravel()]))["between_turns"].reshape(
        xx.shape
    )
    with np.load(OUTPUT / "region_examples.npz") as ex:
        for ax, key, title in zip(
            axes,
            ["target", *[f"tau{t:g}" for t in TAUS]],
            ["Target", *[f"SU-VarEOT · τ = {t:g}" for t in TAUS]],
        ):
            ax.contourf(xx, yy, gap, levels=[0.5, 1.5], colors=["#eae2bc"])
            ax.plot(*curve.T, color="#888888", lw=0.8)
            points = ex[key]
            off = regions(points)["off_band"]
            for mask, color in [(~off, "#176676"), (off, "#bd512e")]:
                ax.scatter(
                    *points[mask].T,
                    s=2.1,
                    linewidths=0,
                    color=color,
                    alpha=0.52,
                    rasterized=True,
                )
            ax.plot([2.0, 2.0, 2.8], [2.8, 1.0, 1.0], lw=1, ls="--", color="#242426")
            ax.set(
                aspect="equal",
                title=title,
                xlim=(-2.8, 2.8),
                ylim=(-2.8, 2.8),
                xlabel="First coordinate",
            )
    axes[0].set_ylabel("Second coordinate")
    figout(fig, "region_endpoints")


def gap_comparison_assets():
    from experiments.gaussian_to_swiss_roll.swiss_gap_comparison import CONFIRM, MATCHED, WIDTH

    d = study_data(SWISS, "gap_comparison_runs")
    fits = study_data(SWISS, "gap_comparison_fit")
    pairs = study_data(SWISS, "gap_comparison_pairs").set_index("baseline")
    rows = []

    def label(m):
        return r"U-LightOT ($\tau_y=4$)" if m == MATCHED else m

    methods = (*ALL_METHODS, MATCHED)
    for m in methods:
        block = d[(d.method == m) & (d.cohort == "confirm") & (d.width == WIDTH)]
        end = block[block.estimator == "inference"]
        law = block[block.estimator == "law"]
        rows.append(
            [
                label(m),
                pm(end.probability, 2, 100),
                pm(end.absolute_error_pp, 2),
                pm(law.absolute_error_pp, 2),
                pm(end.energy, 3),
                pm(end.cost, 3),
            ]
        )
    table(
        "gap_methods",
        ["Method", r"Gap mass (\%)", "Gap error (pp)", "Law error (pp)", "ED", "Cost"],
        rows,
    )
    rows = []
    for base, r in pairs.iterrows():
        rows.append(
            [
                label(base),
                f"{int(r.wins)}/{int(r.n)}",
                f"{r.mean_difference_pp:+.2f}",
                f"{r.median_difference_pp:+.2f}",
                f"[{r.min_difference_pp:+.2f}, {r.max_difference_pp:+.2f}]",
                f"{r.holm_p:.4f}" if np.isfinite(r.holm_p) else "exploratory",
            ]
        )
    table(
        "gap_pairs",
        [
            "Baseline",
            "SU wins",
            r"Mean $\Delta$",
            r"Median $\Delta$",
            "Seed range",
            r"Holm $p$",
        ],
        rows,
    )
    rows = []
    for m in methods:
        check = fits[fits.method == m]
        update = (
            f"{int(check.steps.min())}--{int(check.steps.max())}"
            if check.steps.min() != check.steps.max()
            else str(int(check.steps.min()))
        )
        vals = check.native_gap
        rows.append(
            [
                label(m),
                update,
                f"{vals.median():.3g}",
                f"{vals.min():.3g} to {vals.max():.3g}",
            ]
        )
    table("gap_fit", ["Method", "Fit updates", "Median native gap", "Seed range"], rows)
    d = d[(d.cohort == "confirm") & (d.estimator == "inference")]
    gap = d[d.width == WIDTH]
    byseed = gap.pivot(
        index="training_seed", columns="method", values="absolute_error_pp"
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), layout="constrained")
    for seed, row in byseed.iterrows():
        axes[0].plot(
            range(3),
            row.loc[list(ALL_METHODS)],
            "-o",
            ms=2.8,
            lw=0.8,
            alpha=0.58,
            color="#536e83",
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=ALL_METHODS,
        ylabel="Absolute error (percentage points)",
        title="One line per new training seed",
    )
    for m in methods:
        a = d[d.method == m].groupby("width").absolute_error_pp.mean()
        axes[1].plot(
            a.index,
            a.values,
            "o-",
            label=label(m).replace(r"$\tau_y=4$", "τy = 4"),
            lw=1.3,
            ms=3,
            color=COLORS.get(m, "#427746"),
        )
    axes[1].set(
        xticks=[0.10, 0.16, 0.24],
        xlabel="Minimum distance from the spiral",
        title="Sensitivity to the region boundary",
    )
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    figout(fig, "gap_head_to_head")
    target = gap[gap.method == SU].target_probability.mean()
    (TAB / "gap_target.tex").write_text(f"{target * 100:.3f}" + r"\%")
    sensitive = []
    for w in (0.10, 0.24):
        alt = d[d.width == w].pivot(
            index="training_seed", columns="method", values="absolute_error_pp"
        )
        sensitive.append(
            f"At width {w:.2f} the mean SU-minus-baseline error differences were "
            f"{(alt[SU] - alt[BAL]).mean():+.2f} pp for VarEOT and {(alt[SU] - alt[LIGHT]).mean():+.2f} pp for U-LightOT."
        )
    (TAB / "gap_sensitivity.tex").write_text(" ".join(sensitive) + "\n")
    (TAB / "gap_result.tex").write_text(
        f"SU-VarEOT gave a smaller between-turn error than balanced VarEOT in {int(pairs.loc[BAL, 'wins'])} of 8 seeds "
        f"and than unit-penalty U-LightOT in {int(pairs.loc[LIGHT, 'wins'])} of 8. "
        f"Mean paired transport costs were {gap[gap.method == SU].cost.mean():.3f} for SU-VarEOT "
        f"and {gap[gap.method == BAL].cost.mean():.3f} for balanced VarEOT. "
        "These results describe a single region on this noisy spiral.\n"
    )
    ref = study_data(SWISS, "gap_formulations_reference")
    finest = ref[ref.cells == ref.cells.max()].set_index("method")
    native = study_data(SWISS, "gap_formulations_learned")
    law = study_data(SWISS, "gap_comparison_runs").query(
        'cohort=="confirm" and estimator=="law" and width==@WIDTH'
    )
    rows = []
    for m in methods:
        fitted_native = (
            law.loc[law.method == m, "probability"]
            if m in (SU, BAL)
            else native.loc[native.method == m, "native"]
        )
        r = finest.loc[m]
        rows.append(
            [
                label(m),
                f"{100 * r.common:.2f}",
                f"{100 * r.native:.2f}",
                pm(fitted_native, 2, 100),
                f"{r.mass:.2f}",
            ]
        )
    table(
        "gap_formulations",
        [
            "Method",
            r"Ref., common (\%)",
            r"Ref., native (\%)",
            r"Fit, native (\%)",
            "Ref. mass",
        ],
        rows,
    )
    max_change = (
        (
            ref.query("cells==480").set_index("method")[["common", "native"]]
            - finest[["common", "native"]]
        )
        .abs()
        .to_numpy()
        .max()
    )
    (TAB / "gap_mesh.tex").write_text(f"{100 * max_change:.3f}")
    budgets = study_data(SWISS, "gap_formulations_budget")
    rows = []
    for (m, step), subset in budgets.groupby(["method", "step"]):
        r = subset.set_index("training_seed")
        np.testing.assert_array_equal(r.sort_index().index, byseed.sort_index().index)
        if step == 20000:
            np.testing.assert_allclose(
                r.absolute_error_pp.sort_index(), byseed[m].sort_index(), atol=1e-10
            )
        if step in (20000, 40000):
            rows.append(
                [
                    label(m),
                    str(step),
                    pm(r.absolute_error_pp, 2),
                    str(int((byseed[SU] < r.absolute_error_pp).sum())),
                    f"{r.native_gap.median():.3g}",
                    f"{r.native_gap.min():.3g} to {r.native_gap.max():.3g}",
                ]
            )
    table(
        "gap_budget",
        [
            "Method",
            "Updates",
            "Gap error (pp)",
            "SU wins / 8",
            "Median excess",
            "Excess range",
        ],
        rows,
    )
    first = budgets.query("step==20000 and method==@MATCHED")
    last = budgets.query("step==40000 and method==@MATCHED")
    diff40 = last.set_index("training_seed").absolute_error_pp - byseed[SU]
    (TAB / "gap_budget_note.tex").write_text(
        f"At target penalty four, longer training reduced the mixture's mean error from "
        f"{first.absolute_error_pp.mean():.2f} to {last.absolute_error_pp.mean():.2f} pp. "
        f"SU-VarEOT's remaining advantage was {diff40.mean():.2f} pp on average "
        f"with smaller error on {int((diff40 > 0).sum())} of eight seeds. "
        "This exploratory difference concerns the fitted samplers. The near-equal reference frequencies "
        "provide little basis for an intrinsic advantage of either relaxed objective on this metric.\n"
    )


if __name__ == "__main__":
    from experiments.gaussian_to_swiss_roll.swiss_normal_report import assets as normal_noise_assets

    main_results()
    fit_diagnostics()
    movement(SWISS)
    sweep_tables()
    region_assets()
    gap_comparison_assets()
    normal_noise_assets()
