"""Render the four accuracy panels and check the complete fixed-budget sweep."""

import json
import math

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .figure3_eval import samples_file
from .figure3_train import (
    ALL,
    DIRECTIONS,
    OUT,
    ROOT,
    SEED,
    STEPS,
    TAUS,
    checkpoint,
    indices,
    reuse,
    runs,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from .tune import run_dir

COLORS = {"SU-VarEOT": "#00776D", "U-LightOT": "#B94C09", "VarEOT": "#5040A6"}
MARKERS = {16: "o", 64: "s", 256: "^"}


def audit(df):
    expected = list(runs())
    assert len(expected) == len(df) == 28
    assert (df.seed == SEED).all() and (df.updates == STEPS).all()
    assert (df.epsilon == 1).all() and (df.batch == 256).all()
    assert (df.ula_steps == 1000).all() and (df.eta == 0.001).all()
    budget = []
    for direction, method, tau in expected:
        subset = df[(df.direction == direction) & (df.method == method)]
        r = subset[subset.tau.fillna(0) == (tau or 0)]
        assert len(r) == 1
        path = checkpoint(direction, method, tau)
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["seed"] == SEED and state["eps"] == 1
        assert state.get("tau") == tau
        assert state.get("steps", state.get("step")) == STEPS
        if method == ALL[0]:
            assert state["full"] and state["recipe"] == "constant"
            folder = run_dir(tau, SEED, True) if reuse(direction, tau) else path.parent
            trace = folder / "trace.jsonl"
        else:
            assert state["method"] == method
            folder = OUT.parent / "comparison" if reuse(direction, tau) else path.parent
            trace = folder / f"training_{method}_s{SEED}.jsonl"
        history = [json.loads(line) for line in trace.read_text().splitlines()]
        assert history[-1]["step"] == STEPS
        assert all(math.isfinite(v) for row in history for v in row.values())
        train_x, train_y = indices(direction)
        test_x, _ = indices(direction, test=True)
        assert not np.intersect1d(train_x, train_y).size
        assert len(test_x) == r.n.item()
        with np.load(samples_file(direction, method, tau)) as f:
            np.testing.assert_array_equal(test_x, f["ffhq_index"])
            y = f["latent"]
            assert np.isfinite(y).all()
            norm = np.linalg.norm(y, axis=1).mean()
        clip = history[-1].get("exp_clip_fraction", history[-1].get("partition_clip"))
        divergent = clip == 1
        assert divergent or norm < 100
        for metric in ("target", "keep"):
            count = r[f"{metric}_count"].item()
            assert 0 <= count <= len(test_x)
            np.testing.assert_allclose(
                r[f"{metric}_pct"].item(), 100 * count / len(test_x)
            )
        budget.append(
            {
                "direction": direction,
                "method": method,
                "tau": tau,
                "seed": SEED,
                "train_source": len(train_x),
                "train_target": len(train_y),
                "test_source": len(test_x),
                "reused": reuse(direction, tau),
                "updates": history[-1]["step"],
                "seconds": history[-1]["elapsed_s"],
                "mean_output_norm": norm,
                "final_partition_clip": clip,
                "status": "diverged" if divergent else "completed",
                "checkpoint": path.relative_to(ROOT),
            }
        )
    budget = pd.DataFrame(budget)
    budget["tau"] = budget.tau.astype("Int64")
    budget.to_csv(OUT / "budget.csv", index=False)
    return df.merge(
        budget[["direction", "method", "tau", "status"]], how="left", validate="1:1"
    )


def plot(df):
    plt.rcParams.update(
        {
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#A1ACB7",
            "axes.labelcolor": "#233342",
            "text.color": "#142332",
            "xtick.color": "#465668",
            "ytick.color": "#465668",
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.65))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.255, top=0.85, wspace=0.25)
    for ax, direction in zip(axes, DIRECTIONS):
        rows = df[df.direction == direction]
        panel = rows[rows.status == "completed"]
        failed = rows[rows.status == "diverged"]
        ax.set_title(direction.replace("_", " → "), fontsize=14, weight="bold", pad=15)
        ax.set_axisbelow(True)
        ax.grid(True, color="#E5EBEF", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Acc. (target), %")
        ax.tick_params(length=0, pad=5)
        for label, setter, axis in (
            ("target_pct", ax.set_xlim, ax.xaxis),
            ("keep_pct", ax.set_ylim, ax.yaxis),
        ):
            lo, hi = panel[label].min(), panel[label].max()
            pad = max(1.0, (hi - lo) * 0.14)
            setter(max(0, math.floor(lo - pad)), min(100, math.ceil(hi + pad)))
            axis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if len(failed):
            # Keep the failed raw observation visible without compressing both curves.
            pos = ax.get_position()
            ax.set_position(
                [pos.x0, pos.y0 + pos.height * 0.26, pos.width, pos.height * 0.74]
            )
            ax.set_xlim(ax.get_xlim()[0], 100)
            low = fig.add_axes(
                [pos.x0, pos.y0, pos.width, pos.height * 0.16], sharex=ax
            )
            ax.tick_params(labelbottom=False)
            ax.set_xlabel("")
            low.set_xlabel("Acc. (target), %")
            low.spines[["top", "right"]].set_visible(False)
            low.set_ylim(8, 13)
            low.set_yticks([10])
            low.tick_params(length=0, pad=5)
            low.grid(True, color="#E5EBEF", linewidth=0.8)
            low.set_axisbelow(True)
            low.scatter(
                failed.target_pct,
                failed.keep_pct,
                color=COLORS["VarEOT"],
                marker="x",
                s=76,
                clip_on=False,
                zorder=5,
                linewidths=2.2,
            )
            low.text(
                0.93,
                0.49,
                "VarEOT diverged",
                transform=low.transAxes,
                ha="right",
                va="center",
                color=COLORS["VarEOT"],
                fontsize=10,
            )
            for box, edge in [(ax, 0), (low, 1)]:
                box.plot(
                    [0, 0],
                    [edge, edge],
                    marker=[(-1, -0.5), (1, 0.5)],
                    ms=11,
                    transform=box.transAxes,
                    color="#465668",
                    clip_on=False,
                    ls="",
                )
        for method in ALL:
            series = panel[panel.method == method].sort_values("tau")
            color = COLORS[method]
            ax.plot(series.target_pct, series.keep_pct, color=color, lw=1.6)
            for row in series.itertuples():
                marker = "D" if method == "VarEOT" else MARKERS[row.tau]
                ax.scatter(
                    row.target_pct,
                    row.keep_pct,
                    s=87,
                    marker=marker,
                    color=color,
                    edgecolors="white",
                    linewidths=1.1,
                    zorder=4,
                )
    axes[0].set_ylabel("Acc. (keep), %")
    handles = [
        Line2D([], [], lw=2.5, color=COLORS[m], label=m)
        for m in ("SU-VarEOT", "U-LightOT")
    ]
    handles.append(
        Line2D([], [], marker="D", color=COLORS["VarEOT"], ls="", label="VarEOT")
    )
    handles.extend(
        Line2D(
            [],
            [],
            marker=MARKERS[t],
            color="#445464",
            ls="",
            markersize=7,
            label=f"τ = {t}",
        )
        for t in TAUS
    )
    fig.legend(
        handles=handles,
        ncol=6,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        handletextpad=0.6,
        columnspacing=2,
    )
    for fmt in ("pdf", "png"):
        fig.savefig(OUT / f"figure3.{fmt}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    metrics = pd.read_csv(OUT / "metrics.csv")
    audited = audit(metrics.drop(columns="status", errors="ignore"))
    audited.to_csv(OUT / "metrics.csv", index=False)
    plot(audited)
