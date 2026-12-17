"""Separate diagnostic refit after complete partition clipping on Woman → Man."""

import json

from . import baseline_fit
import numpy as np
import pandas as pd
import torch
from .figure3_eval import Classifier, score
from .figure3_train import CACHE, DATA, OUT, ROOT, SEED, STEPS, indices

DIRECTION = "Woman_Man"
LR = 1e-4


def main():
    torch.set_num_threads(1)
    folder = CACHE / DIRECTION / "retry_lr1e-4"
    method = "VarEOT"
    trace = f"training_{method}_s{SEED}.jsonl"
    original = json.loads((folder.parent / trace).read_text().splitlines()[-1])
    assert original["step"] == STEPS and original["exp_clip_fraction"] == 1
    baseline_fit.fit(
        method, SEED, folder=folder, train_ids=indices(DIRECTION), vareot_lr=LR
    )
    path = folder / f"{method}_s{SEED}.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["steps"] == STEPS and state["lr"] == LR
    final = json.loads((folder / trace).read_text().splitlines()[-1])
    assert final["step"] == STEPS and final["exp_clip_fraction"] < 1
    models = {"Man": Classifier("male_female"), "Adult": Classifier("young_old")}
    codes = np.load(DATA / "latents.npy", mmap_mode="r")
    row = score(codes, models, DIRECTION, method, None, file=path)
    row.update(lr=LR, seconds=final["elapsed_s"], checkpoint=path.relative_to(ROOT))
    print(row)
    pd.DataFrame([row]).to_csv(OUT / "retry.csv", index=False)


if __name__ == "__main__":
    main()
