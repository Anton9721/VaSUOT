"""Matched ALAE refits for a single-seed penalty sweep."""

import numpy as np
import torch

from . import baseline_fit, tune
from .baseline_fit import METHODS, STEPS, weights
from .train import DATA, RESULTS, ROOT, SEED

CACHE = ROOT / "checkpoints" / "alae_figure3"
OUT = RESULTS / "figure3"
TAUS = (16, 64, 256)
ALL = ("SU-VarEOT", *METHODS)
EXISTING = "Man_Woman"
DIRECTIONS = ("Young_Adult", "Adult_Young", EXISTING, "Woman_Man")


def domains():
    age = np.load(DATA / "age.npy").reshape(70000)
    gender = np.load(DATA / "gender.npy").reshape(70000)
    # Match the authors' executable notebook, including the strict lower bound.
    return {
        "Man": gender == "male",
        "Woman": gender == "female",
        "Young": (age > 16) & (age <= 44),
        "Adult": age > 44,
    }


def indices(direction, test=False):
    masks = domains()
    split = (np.arange(70000) >= 60000) == test
    return tuple(np.flatnonzero(masks[d] & split) for d in direction.split("_"))


def runs():
    for tau in reversed(TAUS):
        for direction in (EXISTING, "Woman_Man", "Young_Adult", "Adult_Young"):
            for method in ALL:
                if method == "VarEOT":
                    if tau == 256:
                        yield direction, method, None
                else:
                    yield direction, method, tau


def reuse(direction, tau):
    return direction == EXISTING and tau in (None, 256)


def checkpoint(direction, method, tau):
    if reuse(direction, tau):
        if method == ALL[0]:
            return tune.STUDY / "test" / f"model_s{SEED}.pt"
        return weights(method, SEED)
    folder = CACHE / direction
    if tau not in (256, None):
        folder = folder / f"tau{tau}"
    if method == ALL[0]:
        return folder / f"{method}_s{SEED}" / f"step{STEPS}.pt"
    return folder / f"{method}_s{SEED}.pt"


def train():
    torch.set_num_threads(1)
    for direction, method, tau in runs():
        path = checkpoint(direction, method, tau)
        if path.exists():
            continue
        if reuse(direction, tau):
            raise FileNotFoundError(path)
        ids = indices(direction)
        print(direction, method, tau, SEED, *map(len, ids), flush=True)
        if method == ALL[0]:
            tune.fit(tau, SEED, STEPS, full=True, train_ids=ids, folder=path.parent)
        else:
            baseline_fit.fit(method, SEED, train_ids=ids, folder=path.parent, tau=tau)


if __name__ == "__main__":
    train()
