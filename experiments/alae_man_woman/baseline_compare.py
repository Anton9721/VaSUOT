"""Common fixed-budget ULA on held-out FFHQ, and paired Man→Woman image panels."""

import json
import time

import numpy as np
import pandas as pd
import torch
from baseline_fit import (
    EPS,
    METHODS,
    OUT,
    SEEDS,
    STEPS,
    TAU,
    mixture,
    mixture_logits,
    weights,
)
from evaluate import SEED, decode, image
from final_test import Test
from PIL import Image, ImageDraw, ImageFont
from train import network
from tune import STUDY, run_dir
from validation import atomic

# isort: split
from inference import ULASampler

ALL = ("SU-VarEOT", *METHODS)
NFE = 1000
ETA = 0.001


class LightULA(ULASampler):
    """Gradient of log V(y) + x·y/epsilon for the conditional U-LightOT plan."""

    def __init__(self, m, tau=TAU):
        super().__init__(eps=EPS, tau=tau, step_size=ETA, num_steps=NFE)
        self.r = m.get_r().float().cuda()
        self.prec = (1 / (m.epsilon * m.get_S())).float().cuda()
        self.log_w = (
            (m.get_log_alpha() - 0.5 * (m.epsilon * m.get_S()).log().sum(-1))
            .float()
            .cuda()
        )

    def score(self, current, source, potential):
        resp = mixture_logits(current, self.r, self.prec, self.log_w).softmax(-1)
        return (
            source[:, None, :] / self.eps
            + resp @ (self.r * self.prec)
            - current * (resp @ self.prec)
        )


def sampler_for(method, seed, *, file=None, tau=TAU):
    if file is None:
        file = (
            STUDY / "test" / f"model_s{seed}.pt"
            if method == "SU-VarEOT"
            else weights(method, seed)
        )
    st = torch.load(file, map_location="cpu", weights_only=True)
    assert (
        st.get("steps", st.get("step")) == STEPS
        and st["seed"] == seed
        and st["eps"] == EPS
    )
    if method == "U-LightOT":
        assert (
            st["tau"] == tau
            and st["batch_size"] == 256
            and st["examples_per_domain"] == 5120000
        )
        m = mixture().double().eval().requires_grad_(False)
        m.load_state_dict(st["model"])
        ula = LightULA(m, tau)
        # Compare our vectorized score to autograd through the original normalized density.
        x = torch.randn(
            8, 512, generator=torch.Generator().manual_seed(74), dtype=torch.float64
        )
        y = (x + 0.1).requires_grad_(True)
        grad = torch.autograd.grad(m.get_potential(y).sum(), y)[0] + x / EPS
        torch.testing.assert_close(
            ula.score(y.detach().float().cuda()[:, None], x.float().cuda(), None)[
                :, 0
            ].cpu(),
            grad.float(),
            rtol=2e-3,
            atol=0.003,
        )
        return ula, None
    m = network().cuda().eval().requires_grad_(False)
    m.load_state_dict(st["potential"])
    if method == "SU-VarEOT":
        assert st["tau"] == tau
        return ULASampler(eps=EPS, tau=tau, num_steps=NFE, step_size=ETA), m
    # The balanced conditional log density uses +f(y)/epsilon. No marginal penalty enters it.
    return ULASampler(eps=EPS, tau=1.0, num_steps=NFE, step_size=ETA), lambda y: -m(y)


def evaluate(ev, method, seed):
    dst = OUT / f"{method}_s{seed}.json"
    ula, g = sampler_for(method, seed)
    rng = torch.Generator(device="cuda").manual_seed(SEED + 2)
    y = torch.cat(
        [ula.sample_conditional(b, g, generator=rng)[:, 0] for b in ev.x.split(256)]
    )
    assert torch.isfinite(y).all() and y.shape == (4351, 512)
    fid, lp = ev.image_metrics(y, f"{method} seed {seed}")
    assert np.isfinite(fid) and len(lp) == 130 and np.isfinite(lp).all()
    np.savez_compressed(
        dst.with_suffix(".npz"), ffhq_index=ev.ids, latent=y.cpu().numpy(), lpips=lp
    )
    atomic(
        dst,
        {
            "method": method,
            "seed": seed,
            "updates": STEPS,
            "ula_steps": NFE,
            "eta": ETA,
            "eps": EPS,
            "tau": TAU if method == "U-LightOT" else None,
            "fid": fid,
            "lpips": float(np.mean(lp)),
        },
    )
    print(method, seed, "FID", fid, "LPIPS", np.mean(lp), flush=True)


def grid(ev):
    ids = ev.top[:3]
    x = ev.x[ev.index[:3]]
    tile = 150
    gap = 5
    blockgap = 19
    left = 21
    top = 113
    col = [left]
    for j in range(9):
        col.append(col[-1] + tile + (blockgap if j % 3 == 0 else gap))
    canvas = Image.new(
        "RGB", (col[-1] + tile + left, top + 3 * (tile + 26) + 8), "#ffffff"
    )
    draw = ImageDraw.Draw(canvas)
    font = lambda n, b=False: ImageFont.truetype(
        "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf", n
    )
    draw.text((left, 12), "FFHQ · Man → Woman", font=font(30, True), fill="#20323D")
    draw.text(
        (left, 52),
        "Three draws per source and method   ·   Training seed 42   ·   ε = 1   ·   1,000 ULA steps, η = 0.001",
        font=font(18),
        fill="#435765",
    )
    draw.text(
        (col[0] + tile / 2, 96),
        "Input",
        anchor="mm",
        font=font(20, True),
        fill="#20323D",
    )
    for row, k in enumerate(ids):
        y = top + row * (tile + 26)
        src = Image.fromarray(ev.photos[int(k) - 60000])
        canvas.paste(src.resize((tile, tile), Image.Resampling.LANCZOS), (col[0], y))
        draw.text(
            (col[0] + tile / 2, y + tile + 10),
            f"FFHQ {k}",
            font=font(13),
            anchor="mm",
            fill="#435765",
        )
    panel_codes = {}
    for i, method in enumerate(ALL):
        center = (col[1 + i * 3] + col[3 + i * 3] + tile) / 2
        draw.text(
            (center, 96), method, anchor="mm", font=font(20, True), fill="#20323D"
        )
        ula, g = sampler_for(method, 42)
        ys = ula.sample_conditional(
            x,
            g,
            num_samples=3,
            generator=torch.Generator(device="cuda").manual_seed(SEED + 45),
        )
        assert torch.isfinite(ys).all() and ys.shape == (3, 3, 512)
        panel_codes[method] = ys.cpu().numpy()
        for row, k in enumerate(ids):
            for d in range(3):
                im = image(decode(ev.dec, ys[row, d], SEED + int(k) - 60000))
                canvas.paste(
                    im.resize((tile, tile), Image.Resampling.LANCZOS),
                    (col[1 + i * 3 + d], top + row * (tile + 26)),
                )
    np.savez_compressed(OUT / "grid_latents.npz", ffhq_index=ids, **panel_codes)
    canvas.save(OUT / "man_woman_grid.png")


def report():
    rows = []
    for seed in SEEDS:
        su = json.loads((STUDY / "test" / f"s{seed}_nfe1000.json").read_text())
        rows.append(
            {
                "method": ALL[0],
                "seed": seed,
                "fid": su["fid"],
                "lpips": su["original_lpips_mean"],
            }
        )
        for method in METHODS:
            r = json.loads((OUT / f"{method}_s{seed}.json").read_text())
            rows.append({k: r[k] for k in ("method", "seed", "fid", "lpips")})
    budgets = []
    for seed in SEEDS:
        for method in ALL:
            path = (
                run_dir(int(TAU), seed, True) / "trace.jsonl"
                if method == ALL[0]
                else OUT / f"training_{method}_s{seed}.jsonl"
            )
            last = json.loads(path.read_text().splitlines()[-1])
            assert last["step"] == STEPS
            budgets.append(
                {
                    "method": method,
                    "seed": seed,
                    "updates": STEPS,
                    "batch_source": 256,
                    "batch_target": 256,
                    "training_source_draws": 256 * STEPS,
                    "training_target_draws": 256 * STEPS,
                    "training_seconds": last["elapsed_s"],
                    "device": "NVIDIA GeForce RTX 2060 SUPER",
                }
            )
    budget = pd.DataFrame(budgets)
    budget.to_csv(OUT / "budget.csv", index=False)
    minutes = budget.groupby("method").training_seconds.mean() / 60
    q = pd.DataFrame(rows)
    q.to_csv(OUT / "by_seed.csv", index=False)
    s = q.groupby("method", sort=False)[["fid", "lpips"]].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    s.to_csv(OUT / "metrics.csv")
    lines = [
        "# FFHQ Man → Woman: matched ULA comparison",
        "",
        "Mean ± sample SD across training seeds 42, 137 and 271.",
        "",
        "| Method | FID ↓ | LPIPS (original input → translation) ↓ |",
        "|---|---:|---:|",
    ]
    for method in ALL:
        r = s.loc[method]
        lines.append(
            f"| {method} | {r.fid_mean:.2f} ± {r.fid_std:.2f} | {r.lpips_mean:.3f} ± {r.lpips_std:.3f} |"
        )
    lines += [
        "",
        "[Conditional translations](man_woman_grid.png) · [Per-seed scores](by_seed.csv)",
        "",
        "Every fit uses the labeled examples in the first 60,000 FFHQ entries and 20,000 optimizer updates. All three methods use ε = 1 and ULA initialized at the input, with η = 0.001 and 1,000 steps. The target penalty for SU-VarEOT is 256. Balanced VarEOT enforces both marginals. U-LightOT uses KL penalties of 256 on both marginals throughout training. Its conditional mixture score is checked against the authors’ log-density gradient. The reported U-LightOT scores measure fixed-budget ULA.",
        "",
        "FID uses all 4,351 labeled test sources and the common set of 5,572 ALAE-reconstructed target faces. AlexNet LPIPS v0.1 uses all 130 available original test source photographs. All models share the split, chains’ starting points, random-number seeds, decoder noise, and metric implementations. The table uses the three complete-data SU-VarEOT refits. Its separately selected validation-fit checkpoint is documented in the earlier report.",
        "",
        "VarEOT and SU-VarEOT use two MLPs with three 256-wide hidden layers, batch size 256, K = 256 and an EMA potential. U-LightOT uses the authors’ 10-component diagonal parameterization, a matched batch size of 256, and the authors’ ALAE optimizer schedule. The shared ULA settings were selected for SU-VarEOT. This is a fixed-protocol comparison.",
        "",
        "The grid fixes training seed 42 and uses the first three sources from the earlier reconstruction-LPIPS ranking. Each row shows an original source followed by three draws for each method. Within a row the decoder noise is fixed and ULA draws use common innovations across methods.",
        "",
        "[VarEOT notebook](https://github.com/DrEternity/VarEOT/blob/main/notebooks/VarEOT_alae.ipynb) · [Light Unbalanced OT](https://arxiv.org/abs/2303.07988)",
    ]
    lines.extend(
        [
            "",
            "## Training budget",
            "",
            "Each fit consumed 5,120,000 source and 5,120,000 target draws on the same RTX 2060 SUPER. SU-VarEOT and VarEOT each used 256 Monte Carlo samples per source. U-LightOT evaluated its analytic mixture objective.",
            "",
            f"Observed mean training wall time per seed was {minutes['SU-VarEOT']:.1f} minutes for SU-VarEOT, {minutes['VarEOT']:.1f} for VarEOT and {minutes['U-LightOT']:.1f} for U-LightOT. Training and evaluation jobs shared the GPU for part of the run. [Per-seed budget and times](budget.csv)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(s.to_string(), flush=True)


def main():
    ev = Test()
    remaining = {
        (m, s) for s in SEEDS for m in METHODS if not (OUT / f"{m}_s{s}.json").exists()
    }
    while remaining:
        if (
            all(weights(m, 42).exists() for m in METHODS)
            and not (OUT / "man_woman_grid.png").exists()
        ):
            grid(ev)
        for method, seed in sorted(remaining, key=lambda p: (p[1], p[0])):
            if weights(method, seed).exists():
                evaluate(ev, method, seed)
                remaining.remove((method, seed))
                break
        else:
            time.sleep(5)
    if not (OUT / "man_woman_grid.png").exists():
        grid(ev)
    report()


if __name__ == "__main__":
    main()
