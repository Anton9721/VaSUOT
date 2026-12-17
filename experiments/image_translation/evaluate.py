"""Reproduce the FFHQ source selection and Langevin budgets of VarEOT Figure 2."""

import csv
import json
import sys
import time

import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from .train import DATA, EPS, OUT, ROOT, TAU, UPDATES, data, network

from vasuot.inference import ULASampler

SETTINGS = [(2, 0.5), (10, 0.1), (1000, 0.001)]
SEED = 0xBADBEEF


def load_decoder():
    # ALAE uses flat imports and the upstream checkpoint refers to tracker.RunningMeanTorch.
    alae = str(ROOT / "ALAE")
    if alae not in sys.path:
        sys.path.insert(0, alae)
    import lreq
    from net import Generator
    from tracker import RunningMeanTorch

    lreq.use_implicit_lreq.set(True)
    with torch.serialization.safe_globals([RunningMeanTorch]):
        weights = torch.load(
            ROOT / "ALAE/training_artifacts/ffhq/model_157.pth",
            weights_only=True,
            map_location="cpu",
        )["models"]["generator_s"]
    decoder = Generator(startf=16, maxf=512, layer_count=9, latent_size=512)
    decoder.load_state_dict(weights, strict=True)
    return decoder.eval().requires_grad_(False).cuda()


@torch.no_grad()
def decode(decoder, z, seed):
    # Share the ALAE noise realization within a column to isolate transport variability.
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(seed)
        y = decoder(z.reshape(1, 1, 512).expand(1, 18, 512), 8, 1, noise=True)
    return ((y + 1) * 127.5).clamp(0, 255).byte()


def image(t):
    return Image.fromarray(t[0].permute(1, 2, 0).cpu().numpy())


def panel(rows, labels, indices, title, filename, *, tau=TAU):
    tile = 202
    left = 218
    canvas = Image.new(
        "RGB",
        (left + len(indices) * (tile + 4) + 18, 99 + len(rows) * (tile + 5) + 14),
        "white",
    )
    pen = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 27)
    regular = ImageFont.truetype("DejaVuSans.ttf", 19)
    small = ImageFont.truetype("DejaVuSans.ttf", 15)
    pen.text((17, 12), title, font=bold, fill="#192d3a")
    pen.text(
        (18, 52),
        f"FFHQ  ·  SU-VarEOT  ·  ε = 1, τ = {tau:g}  ·  7 test sources selected by ALAE reconstruction LPIPS",
        font=regular,
        fill="#384e5a",
    )
    for j, k in enumerate(indices):
        pen.text(
            (left + j * (tile + 4) + tile // 2, 84),
            f"FFHQ {k + 60000:05d}",
            font=small,
            fill="#384e5a",
            anchor="mm",
        )
    for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
        y = 99 + i * (tile + 5)
        pen.multiline_text(
            (16, y + tile // 2 - 16), label, font=regular, fill="#203845", spacing=8
        )
        for j, im in enumerate(row):
            canvas.paste(
                im.resize((tile, tile), Image.Resampling.LANCZOS),
                (left + j * (tile + 4), y),
            )
    canvas.save(OUT / filename)


def main():
    torch.manual_seed(SEED)
    z, labels = data()
    photos = np.load(DATA / "test_images.npy", mmap_mode="r")
    assert photos.shape == (300, 1024, 1024, 3) and photos.dtype == np.uint8
    indices = np.flatnonzero(labels[60000:60300] == "male")
    ids = indices.tolist()
    x = torch.from_numpy(z[60000 + indices]).cuda()
    checkpoint = torch.load(OUT / "model.pt", weights_only=True)
    assert (checkpoint["step"], checkpoint["eps"], checkpoint["tau"]) == (
        UPDATES,
        EPS,
        TAU,
    )
    g = network().cuda().eval().requires_grad_(False)
    g.load_state_dict(checkpoint["potential"])
    decoder = load_decoder()
    metric = (
        lpips.LPIPS(net="alex", version="0.1", verbose=False)
        .eval()
        .requires_grad_(False)
        .cuda()
    )

    def distance(a, b):
        with torch.no_grad():
            return metric(a.float() / 127.5 - 1, b.float() / 127.5 - 1).item()

    sampled = {}
    timings = {}
    for steps, eta in SETTINGS:
        sampler = ULASampler(eps=EPS, tau=TAU, num_steps=steps, step_size=eta)
        torch.cuda.synchronize()
        start = time.perf_counter()
        values = sampler.sample_conditional(
            x,
            g,
            num_samples=1,
            generator=torch.Generator(device="cuda").manual_seed(SEED),
        )
        torch.cuda.synchronize()
        timings[str(steps)] = time.perf_counter() - start
        assert torch.isfinite(values).all()
        sampled[steps] = values[:, 0]
    scores = []
    # Rank by the reconstruction alone. All eligible sources enter the perceptual summaries.
    thumbs = {}
    for j, k in enumerate(ids):
        src = torch.from_numpy(photos[k].copy()).permute(2, 0, 1).unsqueeze(0).cuda()
        rec = decode(decoder, x[j], SEED + k)
        row = {"ffhq_index": 60000 + k, "reconstruction_lpips": distance(src, rec)}
        images = [image(src), image(rec)]
        for steps, _ in SETTINGS:
            gen = decode(decoder, sampled[steps][j], SEED + k)
            row[f"nfe{steps}_lpips"] = distance(src, gen)
            images.append(image(gen))
        scores.append(row)
        thumbs[k] = [im.resize((350, 350), Image.Resampling.LANCZOS) for im in images]
        if (j + 1) % 25 == 0:
            print("evaluated", j + 1, len(ids), flush=True)
    selected = np.argsort([r["reconstruction_lpips"] for r in scores], kind="stable")[
        :7
    ]
    top = indices[selected]
    rows = list(zip(*(thumbs[k] for k in top)))
    panel(
        rows,
        [
            "Input",
            "ALAE reconstruction",
            "SU-VarEOT\n2 steps\nη = 0.5",
            "SU-VarEOT\n10 steps\nη = 0.1",
            "SU-VarEOT\n1000 steps\nη = 0.001",
        ],
        top,
        "Man → Woman · Langevin inference",
        "man_woman.png",
    )
    # Keep the primary 1000-step draw; generate two additional independent draws for each source.
    sampler = ULASampler(eps=EPS, tau=TAU, num_steps=1000, step_size=0.001)
    extra = sampler.sample_conditional(
        x[selected],
        g,
        num_samples=2,
        generator=torch.Generator(device="cuda").manual_seed(SEED + 1),
    )
    assert torch.isfinite(extra).all()
    extra_rows = [
        [image(decode(decoder, extra[j, d], SEED + int(k))) for j, k in enumerate(top)]
        for d in range(2)
    ]
    panel(
        [rows[0], rows[-1], *extra_rows],
        ["Input", "Translation 1", "Translation 2", "Translation 3"],
        top,
        "Man → Woman · Three conditional draws at 1000 ULA steps",
        "conditional.png",
    )
    with (OUT / "per_source.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    np.savez_compressed(
        OUT / "transported_latents.npz",
        ffhq_index=indices + 60000,
        source=x.cpu().numpy(),
        **{f"nfe{s}": sampled[s].cpu().numpy() for s, _ in SETTINGS},
        panel_ids=top + 60000,
        extra=extra.cpu().numpy(),
    )
    summary = {
        "n": len(ids),
        "panel_ids": (top + 60000).tolist(),
        "lpips": "AlexNet v0.1, original FFHQ vs decoded image at 1024x1024",
        "means": {
            name: float(np.mean([r[name] for r in scores]))
            for name in scores[0]
            if name.endswith("lpips")
        },
        "ula_seconds_excluding_decode": timings,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
