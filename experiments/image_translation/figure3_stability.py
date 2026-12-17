"""Refit Woman -> Man VarEOT and check EMA transport stability before scoring."""

import json

from . import baseline_fit
import numpy as np
import pandas as pd
import torch
from .figure3_train import CACHE, DATA, OUT, ROOT, SEED, STEPS, indices
from .train import network

from vasuot.inference import ULASampler

DIRECTION = "Woman_Man"
METHOD = "VarEOT"
FOLDER = CACHE / DIRECTION / "cosine_8e-7_clip1000"
FILE = FOLDER / f"{METHOD}_s{SEED}.pt"
LR, END = 8e-7, 8e-8
CLIP, BETA2 = 1000.0, 0.8


def train():
    torch.set_num_threads(1)
    baseline_fit.fit(
        METHOD,
        SEED,
        folder=FOLDER,
        train_ids=indices(DIRECTION),
        vareot_lr=LR,
        final_lr=END,
        clip_norm=CLIP,
        beta2=BETA2,
    )


def diagnose():
    state = torch.load(FILE, weights_only=True, map_location="cpu")
    assert (state["steps"], state["seed"], state["lr"], state["final_lr"]) == (
        STEPS,
        SEED,
        LR,
        END,
    )
    assert state["clip_norm"] == CLIP and state["beta2"] == BETA2
    log = pd.read_json(FOLDER / f"training_{METHOD}_s{SEED}.jsonl", lines=True)
    assert log.step.tolist() == [1, *range(250, STEPS + 1, 250)]
    assert np.isfinite(log.to_numpy()).all()
    # Compare identical training inputs and ULA innovations. No labels or test IDs.
    src, tgt = indices(DIRECTION)
    codes = np.load(DATA / "latents.npy", mmap_mode="r")
    ids = np.random.default_rng(20261216).choice(src, 512, replace=False)
    x = torch.tensor(codes[ids], device="cuda")
    reference = np.linalg.norm(codes[tgt], axis=1).mean()
    sampler = ULASampler(eps=1.0, tau=1.0, step_size=0.001, num_steps=1000)
    model = network().cuda().eval().requires_grad_(False)
    rows = []
    previous = None
    for step in (16000, 18000, 20000):
        model.load_state_dict(
            state["potential"]
            if step == STEPS
            else torch.load(
                FOLDER / f"ema_{step}.pt", weights_only=True, map_location="cpu"
            )
        )
        rng = torch.Generator(device="cuda").manual_seed(887)
        y = torch.cat(
            [
                sampler.sample_conditional(b, lambda z: -model(z), generator=rng)[:, 0]
                for b in x.split(256)
            ]
        )
        assert torch.isfinite(y).all()
        w = log[(log.step > step - 2000) & (log.step <= step)]
        drift = (
            None
            if previous is None
            else float((y - previous).norm(dim=1).mean() / previous.norm(dim=1).mean())
        )
        rows.append(
            {
                "step": step,
                "loss_median": w.loss.median(),
                "gradient_median": w.gradient.median(),
                "gradient_max": w.max_gradient.max(),
                "clipped": w.clipped.sum(),
                "potential_clips": w.potential_clips.sum(),
                "normalizer_clips": w.normalizer_clips.sum(),
                "target_norm": float(reference),
                "output_norm": float(y.norm(dim=1).mean()),
                "spread": float((y - y.mean(0)).norm(dim=1).mean()),
                "drift": drift,
            }
        )
        previous = y
    df = pd.DataFrame(rows)
    print(df.to_string(index=False), flush=True)
    df.to_csv(FOLDER / "stability.csv", index=False)
    # Operational checks, not a certificate of dual convergence.
    ok = (
        df.clipped.sum() == 0
        and df.gradient_max.max() < 1e5
        and df.output_norm.between(0.5 * reference, 2 * reference).all()
        and (df.spread > 0.25 * reference).all()
        and (df.drift.iloc[1:] < 0.1).all()
    )
    if not ok:
        raise RuntimeError("EMA stability diagnostics failed, no test scoring")
    df.to_csv(OUT / "stability.csv", index=False)


def evaluate():
    from figure3_eval import Classifier, score

    models = {"Man": Classifier("male_female"), "Adult": Classifier("young_old")}
    row = score(
        np.load(DATA / "latents.npy", mmap_mode="r"),
        models,
        DIRECTION,
        METHOD,
        None,
        file=FILE,
    )
    row.update(
        lr=LR,
        final_lr=END,
        clip_norm=CLIP,
        beta2=BETA2,
        checkpoint=FILE.relative_to(ROOT),
        seconds=json.loads(
            (FOLDER / f"training_{METHOD}_s{SEED}.jsonl").read_text().splitlines()[-1]
        )["elapsed_s"],
    )
    print(row)
    pd.DataFrame([row]).to_csv(OUT / "refit.csv", index=False)


if __name__ == "__main__":
    train()
    diagnose()
    evaluate()
