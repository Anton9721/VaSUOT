"""Swiss-roll plan illustrations with true conditional draws at five shared sources."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from experiments.gaussian_to_swiss_roll.swiss_normal_noise import DATA, METHODS

FIG = Path(__file__).parent / "report/figures"


def anchor_indices(x):
    anchors = [[-1.6, 1.3], [1.65, 1.55], [-1.45, -1.45], [1.55, -1.60], [0.0, 0.0]]
    ids = np.array([np.linalg.norm(x - p, axis=1).argmin() for p in anchors])
    assert len(set(ids)) == len(ids)
    return ids


def illustrate(name, x, target, panels, target_label):
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.55), sharex=True, sharey=True)
    colors = {
        "source": "#166346",
        "target": "#eb851d",
        "fit": "#e3b72f",
        "cond": "#ad2849",
    }

    def scatter(ax, a, color, size, alpha=1, marker="o", edge="none", z=2):
        return ax.scatter(
            *a.T,
            s=size,
            c=color,
            alpha=alpha,
            marker=marker,
            edgecolors=edge,
            linewidths=0.35,
            zorder=z,
        )

    scatter(axes[0], x[:1000], colors["source"], 6, 0.34)
    scatter(axes[0], target[:1000], colors["target"], 6, 0.78)
    axes[0].set_title(target_label)
    anchors = x[anchor_indices(x)]
    for ax, (title, cloud, conditional) in zip(axes[1:], panels, strict=True):
        scatter(ax, cloud[:1000], colors["fit"], 6, 0.81, edge="#8a6c1a")
        segments = np.stack(
            [np.broadcast_to(anchors[:, None, :], conditional.shape), conditional],
            axis=2,
        )
        ax.add_collection(
            LineCollection(
                segments.reshape(-1, 2, 2),
                colors="#283236",
                linewidths=0.60,
                alpha=0.61,
                zorder=3,
            )
        )
        scatter(
            ax, conditional.reshape(-1, 2), colors["cond"], 11, 0.95, edge="white", z=4
        )
        scatter(ax, anchors, colors["source"], 34, marker="D", edge="white", z=5)
        ax.set_title(title)
    # Include every displayed fitted endpoint and every conditional link.
    reach = max(
        max(np.abs(cloud[:1000]).max(), np.abs(cond).max()) for _, cloud, cond in panels
    )
    limit = max(2.65, np.ceil((reach + 0.08) * 10) / 10)
    ticks = np.arange(-int(limit), int(limit) + 1)
    for ax in axes:
        ax.set(
            aspect="equal",
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            xticks=ticks,
            yticks=ticks,
            xlabel="First coordinate",
        )
        ax.grid(color="#e4e6e5", lw=0.4, zorder=0)
        ax.tick_params(labelsize=8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Second coordinate")
    legend = [
        ("Source", "source", "o"),
        ("Target", "target", "o"),
        ("Generated", "fit", "o"),
        ("Selected source", "source", "D"),
        ("Conditional draw", "cond", "o"),
    ]
    handles = [
        Line2D([], [], marker=m, linestyle="", color=colors[k], markersize=5, label=t)
        for t, k, m in legend
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.055, right=0.993, bottom=0.22, top=0.89, wspace=0.10)
    FIG.mkdir(exist_ok=True, parents=True)
    for suffix in ("pdf", "png"):
        fig.savefig(
            FIG / f"{name}.{suffix}", dpi=190, bbox_inches="tight", pad_inches=0.05
        )
    plt.close(fig)


def entropy():
    import torch
    from scipy.spatial.distance import cdist
    from scipy.special import softmax
    from experiments.gaussian_to_swiss_roll.synthetic_suite import BAL, NOISE, SWISS, Run, samplers
    from experiments.gaussian_to_swiss_roll.transport_validation import grid, load

    torch.set_num_threads(2)
    src, tgt = samplers(SWISS, NOISE, 83_100_042, "cpu")
    x = src.sample(1200).numpy()
    target = tgt.sample(1200).numpy()
    anchors = x[anchor_indices(x)]
    nodes = grid(320, 5.0)
    panels = []
    for eps in (0.5, 1.0, 1.5):
        net, _ = load(SWISS, Run(method=BAL, seed=42, eps=eps))
        with torch.no_grad():
            g = (
                torch.cat(
                    [
                        net(piece)
                        for piece in torch.from_numpy(nodes).float().split(2048)
                    ]
                )
                .numpy()
                .ravel()
            )
        rng = np.random.default_rng(83_200_042)

        def draws(inputs, repeats, g=g, eps=eps, rng=rng):
            result = []
            for start in range(0, len(inputs), 20):
                logits = (
                    g - cdist(inputs[start : start + 20], nodes, "sqeuclidean") * 0.5
                ) / eps
                cdf = softmax(logits, axis=1).cumsum(axis=1)
                cdf[:, -1] = 1.0
                for row in cdf:
                    result.append(nodes[row.searchsorted(rng.random(repeats))])
            return np.stack(result)

        panels.append(
            (
                rf"VarEOT, $\varepsilon={eps:g}$",
                draws(x[:1000], 1)[:, 0],
                draws(anchors, 10),
            )
        )
    illustrate("swiss_plan_entropy", x, target, panels, "Gaussian source and target")


def normal():
    for regime in ("clean", "noisy"):
        for suffix in ("", "_law"):
            panels = []
            x = target = None
            for m in METHODS:
                with np.load(DATA / f"{regime}_{m}_42{suffix}_examples.npz") as f:
                    if panels:
                        np.testing.assert_array_equal(x, f["source"])
                        np.testing.assert_array_equal(target, f["target"])
                    x, target = f["source"], f["target"]
                    panels.append((m, f["cloud"], f["conditional"]))
            title = (
                "Clean training target"
                if regime == "clean"
                else "Noisy training target"
            )
            illustrate(f"normal_plan_{regime}{suffix}", x, target, panels, title)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["entropy"]:
        entropy()
    else:
        normal()
