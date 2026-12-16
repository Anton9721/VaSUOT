"""Illustrate the normal-variance estimator using archived Swiss-roll endpoints."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import BINS, FIRST, LAST, frame, profile, project
from experiments.gaussian_to_swiss_roll.swiss_normal_noise import DATA
from experiments.gaussian_to_swiss_roll.swiss_plan_figures import FIG


def variance_figure():
    run = "small_SU-VarEOT_42_noisy"
    results = DATA / "ula_test"
    with np.load(results / f"{run}.npz") as archive:
        y = archive["cloud"]
    coords = project(y)
    t, r, _ = coords
    result, local = profile(coords)

    # The figure must reproduce the archived profile before any points are thinned for display.
    saved = pd.read_csv(results / f"{run}_profile.csv").sort_values("bin")
    np.testing.assert_allclose(local["variance"], saved.variance, atol=1e-12)
    total = pd.read_csv(results / f"{run}.csv").query("time == 8").iloc[0]
    np.testing.assert_allclose(result["variance"], total.variance, atol=1e-12)

    b = 11
    edges = np.linspace(FIRST, LAST, BINS + 1)
    lo, hi = edges[b : b + 2]
    selected = np.flatnonzero((t >= lo) & (t < hi))
    segment = frame(np.linspace(lo, hi, 120))[0]
    curve = frame(np.linspace(FIRST, LAST, 1600))[0]
    feet = frame(t)[0]
    ink, teal, orange, blue = "#203948", "#007f78", "#b74b13", "#246397"
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.2), layout="constrained")
    whole, detail, hist, angular = axes.flat

    whole.scatter(
        *y[::8].T, s=4, c="#a7b6be", alpha=0.55, linewidths=0, rasterized=True
    )
    whole.plot(*curve.T, color=ink, lw=1.1)
    whole.scatter(*y[selected[::4]].T, s=6, c=teal, alpha=0.55, linewidths=0)
    whole.plot(*segment.T, color=teal, lw=3)
    whole.annotate(
        "Bin 12",
        xy=segment[len(segment) // 2],
        xytext=(-1.95, 1.65),
        color=teal,
        arrowprops={"arrowstyle": "->", "color": teal},
    )
    whole.set(
        title="A   Locate a segment",
        aspect="equal",
        xlabel="First coordinate",
        ylabel="Second coordinate",
        xticks=[-2, 0, 2],
        yticks=[-2, 0, 2],
    )

    # Rotate the zoom only. Both plotted distances retain the original coordinate scale.
    origin, velocity, _ = frame(np.array([(lo + hi) / 2]))
    tangent = velocity[0] / np.linalg.norm(velocity[0])
    basis = np.array([tangent, [tangent[1], -tangent[0]]]).T

    def rotate(points):
        return (points - origin[0]) @ basis

    detail.scatter(*rotate(y[selected]).T, s=4, c="#a7b6be", alpha=0.28, linewidths=0)
    detail.plot(*rotate(segment).T, color=ink, lw=1.5)
    for position, offset, color in ((0.25, 0.18, orange), (0.75, -0.16, blue)):
        # Select two observed endpoints on opposite sides within the same bin.
        j = selected[
            np.argmin(
                ((t[selected] - lo) / (hi - lo) - position) ** 2
                + ((r[selected] - offset) / 0.2) ** 2
            )
        ]
        foot, point = rotate(np.array([feet[j], y[j]]))
        detail.annotate(
            "",
            xy=point,
            xytext=foot,
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "lw": 2,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        detail.scatter(*foot, s=22, facecolor="white", edgecolor=color, zorder=4)
        detail.scatter(*point, s=22, color=color, zorder=4)
        detail.annotate(
            f"$r={r[j]:+.2f}$",
            point,
            xytext=(3, 5 if r[j] > 0 else -13),
            textcoords="offset points",
            color=color,
            fontsize=9,
        )
    detail.set(
        title="B   Measure signed offsets",
        xlabel="Local tangent coordinate",
        ylabel="Local normal coordinate",
        aspect="equal",
        ylim=(-0.36, 0.36),
    )

    hist.hist(r[selected], bins=21, color="#a6d4ce", edgecolor="white", linewidth=0.5)
    hist.axvline(local["mean"][b], ls="--", lw=1.5, color=ink, label="Bin mean")
    hist.set(
        title="C   Center within bin 12",
        xlabel="Signed normal offset",
        ylabel="Endpoints",
    )
    hist.legend(loc="upper left", frameon=False, fontsize=8)
    hist.text(
        0.98,
        0.96,
        f"$N={len(selected)}$\n" + rf"$s^2={local['variance'][b]:.5f}$",
        ha="right",
        va="top",
        transform=hist.transAxes,
        fontsize=9,
    )

    variances = local["variance"]
    numbers = np.arange(1, BINS + 1)
    angular.plot(numbers, variances, ".-", color="#879ca5", lw=1, ms=5)
    angular.axhline(
        result["variance"],
        ls="--",
        lw=1.5,
        color=ink,
        label=rf"$V_\perp={result['variance']:.5f}$",
    )
    angular.scatter(b + 1, variances[b], s=38, color=teal, zorder=4)
    angular.set(
        title="D   Average the 24 variances",
        xlabel="Angular bin (inner to outer)",
        ylabel="Normal variance",
        xticks=[1, 6, 12, 18, 24],
        ylim=(0, 1.3 * max(variances)),
    )
    angular.legend(loc="upper left", fontsize=9, frameon=False)
    for ax in axes.flat:
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"ula_variance_algorithm.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    variance_figure()
