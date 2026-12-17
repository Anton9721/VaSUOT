"""Render six shared FFHQ cases from the test predictions used for FID and LPIPS."""

import csv
import json

import numpy as np
import torch
from .attributes import classifier
from .evaluate import SEED, decode, image, load_decoder
from PIL import Image, ImageDraw, ImageFont
from .train import DATA, RESULTS, OUT
from .tune import CACHE, STUDY


def main():
    directory = RESULTS / "comparison"
    runs = {
        "SU-VarEOT": STUDY / "test" / "s42_nfe1000.npz",
        "VarEOT": directory / "VarEOT_s42.npz",
        "U-LightOT": directory / "U-LightOT_s42.npz",
    }
    with (OUT / "per_source.csv").open() as stream:
        recon = {
            int(row["ffhq_index"]): float(row["reconstruction_lpips"])
            for row in csv.DictReader(stream)
        }
    ids = np.array(sorted(recon))
    diagnostic = classifier().eval().requires_grad_(False)
    diagnostic.load_state_dict(
        torch.load(CACHE / "attributes" / "gender.pt", weights_only=True)
    )
    target_scores = []
    latents = {}
    for method, file in runs.items():
        with np.load(file) as predictions:
            indices = np.searchsorted(predictions["ffhq_index"], ids)
            np.testing.assert_array_equal(predictions["ffhq_index"][indices], ids)
            values = torch.from_numpy(predictions["latent"][indices])
        latents[method] = values
        target_scores.append(diagnostic(values).flatten().numpy())
    weakest = np.min(target_scores, axis=0)
    reconstruction = np.array([recon[k] for k in ids])
    previous = json.loads((OUT / "summary.json").read_text())["panel_ids"][:3]
    eligible = (
        (reconstruction <= np.median(reconstruction))
        & ~np.isin(ids, previous)
        & (weakest > 0)
    )
    cases = sorted(np.flatnonzero(eligible), key=lambda i: (-weakest[i], ids[i]))[:6]
    if len(cases) != 6:
        raise ValueError(f"Only {len(cases)} eligible sources")
    photos = np.load(DATA / "test_images.npy", mmap_mode="r")
    decoder = load_decoder()
    rows = {"Input": [Image.fromarray(photos[ids[i] - 60000]) for i in cases]}
    for method, values in latents.items():
        rows[method] = [
            image(decode(decoder, values[i].cuda(), SEED + int(ids[i]) - 60000))
            for i in cases
        ]
    tile, gap, left = 234, 5, 192
    width = left + 6 * tile + 5 * gap
    height = 4 * tile + 3 * gap
    canvas = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    for row, (label, images) in enumerate(rows.items()):
        y = row * (tile + gap)
        pen.text(
            (left - 15, y + tile / 2), label, font=font, fill="#192d3a", anchor="rm"
        )
        for col, frame in enumerate(images):
            canvas.paste(
                frame.resize((tile, tile), Image.Resampling.LANCZOS),
                (left + col * (tile + gap), y),
            )
    canvas.save(directory / "man_woman_by_method.png")
    print(
        f"{eligible.sum()} of {len(ids)} eligible; selected FFHQ IDs: {ids[cases].tolist()}"
    )


if __name__ == "__main__":
    main()
