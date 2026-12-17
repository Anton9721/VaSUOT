"""Generate the four FFHQ panels and paired examples used in the paper."""

import argparse
from pathlib import Path

import lpips
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .evaluate import SEED, decode, image, load_decoder
from .figure3_eval import samples_file
from .figure3_report import COLORS, MARKERS
from .figure3_stability import DIRECTION, FILE, METHOD
from .figure3_train import ALL, DATA, DIRECTIONS, RESULTS, OUT, ROOT, indices
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageFont

DEST = RESULTS / "paper"
TASKS = DIRECTIONS


def paper_metrics(destination):
    # Keep the original sweep intact. Only the divergent cell gets a new fit.
    df = pd.read_csv(OUT / "metrics.csv")
    retry = pd.read_csv(OUT / "refit.csv")
    cell = (df.direction == DIRECTION) & (df.method == METHOD)
    assert (
        len(retry) == 1
        and cell.sum() == 1
        and df.loc[cell, "status"].item() == "diverged"
    )
    assert ROOT / retry.checkpoint.item() == FILE
    for field in (
        "direction",
        "method",
        "seed",
        "n",
        "updates",
        "batch",
        "epsilon",
        "ula_steps",
        "eta",
    ):
        assert retry[field].item() == df.loc[cell, field].item()
    assert pd.isna(retry.tau.item())
    for name in ("target", "keep"):
        count = retry[name + "_count"].item()
        np.testing.assert_allclose(
            100 * count / retry.n.item(), retry[name + "_pct"].item()
        )
        for suffix in ("_count", "_pct"):
            df.loc[cell, name + suffix] = retry[name + suffix].item()
    df.loc[cell, "status"] = "refit"
    df["tau"] = df.tau.astype("Int64")
    df.to_csv(destination / "metrics.csv", index=False)
    return df


def curves(destination):
    df = paper_metrics(destination)
    fig, axes = plt.subplots(1, len(TASKS), figsize=(12.5, 3.7))
    fig.subplots_adjust(left=0.052, right=0.985, top=0.87, bottom=0.31, wspace=0.25)
    for ax, task in zip(axes, TASKS):
        panel = df[df.direction == task]
        assert len(panel) == 7 and panel.status.isin(["completed", "refit"]).all()
        ax.set_title(task.replace("_", " → "), fontsize=13)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e6e9", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Target (%)", fontsize=12)
        ax.tick_params(length=0, pad=4, labelsize=10)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for m in ALL:
            s = panel[panel.method == m].sort_values("tau")
            ax.plot(s.target_pct, s.keep_pct, color=COLORS[m], lw=1.5)
            for r in s.itertuples():
                marker = "D" if m == "VarEOT" else MARKERS[r.tau]
                ax.scatter(
                    r.target_pct,
                    r.keep_pct,
                    marker=marker,
                    s=74,
                    color=COLORS[m],
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=4,
                )
        ax.margins(0.12, 0.14)
    axes[0].set_ylabel("Keep (%)", fontsize=12)
    handles = [
        Line2D([], [], lw=2.5, color=COLORS[m], label=m)
        for m in ("SU-VarEOT", "U-LightOT")
    ]
    handles.append(
        Line2D([], [], ls="", marker="D", color=COLORS["VarEOT"], label="VarEOT")
    )
    handles += [
        Line2D([], [], ls="", marker=marker, color="#394755", label=f"τ = {t}")
        for t, marker in MARKERS.items()
    ]
    fig.legend(
        handles=handles,
        ncol=6,
        frameon=False,
        loc="lower center",
        columnspacing=1.4,
        handletextpad=0.45,
        fontsize=11,
    )
    fig.savefig(destination / "alae-accuracy.pdf")
    fig.savefig(destination / "alae-accuracy.png", dpi=200)
    plt.close(fig)


@torch.no_grad()
def examples(destination):
    # Use two low-reconstruction-error inputs per task. Never rank translated images.
    decoder = load_decoder()
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).cuda().eval()
    photos = np.load(DATA / "test_images.npy", mmap_mode="r")
    latent = np.load(DATA / "latents.npy", mmap_mode="r")

    def render(idx, z):
        return decode(decoder, torch.tensor(z, device="cuda"), SEED + int(idx) - 60000)

    def score(i):
        orig = torch.tensor(photos[i - 60000], device="cuda").permute(2, 0, 1)[None]
        rec = render(i, latent[i])
        return metric(orig.float() / 127.5 - 1, rec.float() / 127.5 - 1).item()

    groups = {t: indices(t, test=True)[0] for t in TASKS}
    ids = np.unique(np.concatenate(list(groups.values())))
    scores = {i: score(i) for i in ids if i < 60300}
    tile, pad, left, top = 324, 5, 245, 76
    width = left + 2 * len(TASKS) * (tile + pad) + 20 * (len(TASKS) - 1)
    canvas = Image.new("RGB", (width, top + 5 * (tile + pad)), "white")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 40)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 44)
    for j, label in enumerate(["Input", "ALAE", *ALL]):
        pen.text(
            (left - 18, top + j * (tile + pad) + tile // 2),
            label,
            anchor="rm",
            fill="#182634",
            font=font,
        )
    used = set()
    for col, t in enumerate(TASKS):
        src = groups[t]
        best = sorted(
            [i for i in src if i in scores and i not in used], key=scores.get
        )[:2]
        used.update(best)
        print(t, best, flush=True)
        x = left + col * (2 * (tile + pad) + 20)
        pen.text(
            (x + tile, top // 2),
            t.replace("_", " → "),
            anchor="mm",
            fill="#182634",
            font=bold,
        )
        rows = [
            [Image.fromarray(photos[i - 60000]) for i in best],
            [image(render(i, latent[i])) for i in best],
        ]
        for m in ALL:
            path = (
                FILE.with_suffix(".npz")
                if (t, m) == (DIRECTION, METHOD)
                else samples_file(t, m, None if m == "VarEOT" else 256)
            )
            with np.load(path) as f:
                np.testing.assert_array_equal(f["ffhq_index"], src)
                ys = f["latent"][np.searchsorted(src, best)]
                rows.append(
                    [image(render(i, z)) for i, z in zip(best, ys, strict=True)]
                )
        for j, row in enumerate(rows):
            for k, frame in enumerate(row):
                canvas.paste(
                    frame.resize((tile, tile), Image.Resampling.LANCZOS),
                    (x + k * (tile + pad), top + j * (tile + pad)),
                )
    canvas.save(destination / "alae-translations.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curves-only", action="store_true", help="Render from saved CSVs without decoding images."
    )
    parser.add_argument("--output", type=Path, help="Directory for regenerated assets.")
    args = parser.parse_args()
    default_output = ROOT / "runs/image_translation/paper" if args.curves_only else DEST
    destination = args.output or default_output
    destination.mkdir(parents=True, exist_ok=True)
    curves(destination)
    if not args.curves_only:
        examples(destination)
