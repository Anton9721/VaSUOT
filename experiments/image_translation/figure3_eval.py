"""Score translated FFHQ latents with the published U-LightOT MLPs."""

import argparse
import hashlib
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from .baseline_compare import ETA, NFE, sampler_for
from .baseline_compare import SEED as SAMPLE_SEED
from .baseline_fit import EPS, STEPS
from .figure3_train import (
    ALL,
    CACHE,
    DATA,
    RESULTS,
    OUT,
    SEED,
    checkpoint,
    domains,
    indices,
    reuse,
    runs,
)
from torch import nn

REV = "16be317eef00431dd6c118ab5511940199fd5010"
CLASSIFIERS = {
    "male_female": "c56528e044fcf4d3e297cd161b529624a89e93295c2080fb800f2eb4befa59c5",
    "young_old": "fa84d1b8fcd93e6ac7f56a8cc8fcc334a7dab3511a9478c9a30514a8398afb0d",
}


class Classifier(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.Dropout(0.5), nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.Dropout(0.5), nn.ReLU()
        )
        self.layer3 = nn.Linear(128, 1)
        file = CACHE / "attributes" / f"{name}_classifier.pth"
        if not file.exists():
            file.parent.mkdir(exist_ok=True, parents=True)
            url = f"https://raw.githubusercontent.com/milenagazdieva/LightUnbalancedOptimalTransport/{REV}/checkpoints/{file.name}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != CLASSIFIERS[name]:
                raise ValueError(url)
            file.write_bytes(data)
        if hashlib.sha256(file.read_bytes()).hexdigest() != CLASSIFIERS[name]:
            raise ValueError(file)
        self.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        p = self.layer3(self.layer2(self.layer1(x))).flatten().sigmoid()
        if not torch.isfinite(p).all():
            raise ValueError("Nonfinite classifier predictions")
        return p.round().bool().numpy()


def diagnostics(codes, models):
    masks = domains()
    rows = []
    for cohort, eligible in [
        ("gender directions", masks["Man"] | masks["Woman"]),
        ("age directions", masks["Young"] | masks["Adult"]),
    ]:
        ids = np.flatnonzero(eligible & (np.arange(70000) >= 60000))
        for key in ("Man", "Adult"):
            truth = masks[key][ids]
            pred = models[key](torch.from_numpy(codes[ids]))
            rows.append(
                {
                    "cohort": cohort,
                    "positive": key,
                    "n": len(ids),
                    "accuracy": 100 * np.mean(pred == truth),
                    "sensitivity": 100 * pred[truth].mean(),
                    "specificity": 100 * (~pred[~truth]).mean(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "classifiers.csv", index=False)
    print(table.to_string(index=False), flush=True)


def samples_file(direction, method, tau):
    if reuse(direction, tau):
        if method == ALL[0]:
            return RESULTS / "quality" / "test" / f"s{SEED}_nfe{NFE}.npz"
        return RESULTS / "comparison" / f"{method}_s{SEED}.npz"
    return checkpoint(direction, method, tau).with_suffix(".npz")


def translations(codes, ids, direction, method, tau, file=None):
    path = (
        samples_file(direction, method, tau)
        if file is None
        else file.with_suffix(".npz")
    )
    if path.exists():
        with np.load(path) as arr:
            np.testing.assert_array_equal(arr["ffhq_index"], ids)
            y = torch.from_numpy(arr["latent"])
    else:
        ula, potential = sampler_for(
            method, SEED, file=file or checkpoint(direction, method, tau), tau=tau
        )
        rng = torch.Generator(device="cuda").manual_seed(SAMPLE_SEED + 2)
        x = torch.from_numpy(codes[ids]).cuda()
        y = torch.cat(
            [
                ula.sample_conditional(b, potential, generator=rng)[:, 0]
                for b in x.split(256)
            ]
        ).cpu()
        if not reuse(direction, tau) and torch.isfinite(y).all():
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ffhq_index=ids, latent=y.numpy())
            tmp.replace(path)
    if y.shape != (len(ids), 512) or not torch.isfinite(y).all():
        raise ValueError(path)
    return y


def score(codes, models, direction, method, tau, file=None):
    ids, _ = indices(direction, test=True)
    y = translations(codes, ids, direction, method, tau, file)
    target = direction.split("_")[1]
    pred = {key: model(y) for key, model in models.items()}
    if target in ("Man", "Woman"):
        keep_key, target_key = "Adult", "Man"
    else:
        keep_key, target_key = "Man", "Adult"
    keep = pred[keep_key] == domains()[keep_key][ids]
    hit = pred[target_key] == (target == target_key)
    return {
        "direction": direction,
        "method": method,
        "tau": tau,
        "seed": SEED,
        "n": len(ids),
        "target_pct": 100 * hit.mean(),
        "keep_pct": 100 * keep.mean(),
        "target_count": hit.sum(),
        "keep_count": keep.sum(),
        "updates": STEPS,
        "batch": 256,
        "epsilon": EPS,
        "ula_steps": NFE,
        "eta": ETA,
    }


def main(watch):
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    models = {"Man": Classifier("male_female"), "Adult": Classifier("young_old")}
    codes = np.load(DATA / "latents.npy", mmap_mode="r")
    diagnostics(codes, models)
    rows = {}
    while True:
        for key in runs():
            if key in rows or not checkpoint(*key).is_file():
                continue
            row = score(codes, models, *key)
            print(
                len(rows) + 1,
                key,
                row["n"],
                row["target_pct"],
                row["keep_pct"],
                flush=True,
            )
            rows[key] = row
            table = pd.DataFrame(rows.values())
            table["tau"] = table.tau.astype("Int64")
            table.to_csv(OUT / "metrics.tmp", index=False)
            (OUT / "metrics.tmp").replace(OUT / "metrics.csv")
        if len(rows) == len(list(runs())) or not watch:
            break
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--watch", action="store_true", help="Wait for all training checkpoints"
    )
    main(parser.parse_args().watch)
