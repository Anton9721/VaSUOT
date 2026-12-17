"""Prespecified extension and final selection rules, operating on validation data only."""

import argparse
import time

import numpy as np
from .tune import PENALTIES, STUDY, folds
from .validation import atomic, read_rows, shortlist


def extension():
    rows = read_rows("screen")
    initial = [r for r in rows if r["updates"] <= 20000 and r["tau"] in PENALTIES]
    assert len(initial) == 36
    best = min(initial, key=lambda r: r["kid"])
    extra = best["tau"] == max(PENALTIES) and best["kid"] < min(
        r["kid"] for r in initial if r["tau"] == 256
    )
    print(4096 if extra else 0)


def longer():
    rows = [r for r in read_rows("screen") if r["updates"] <= 20000]
    candidates = []
    for tau in {r["tau"] for r in rows}:
        sub = [r for r in rows if r["tau"] == tau]
        best = min(sub, key=lambda r: r["kid"])
        if best["updates"] == 20000 and best["kid"] < min(
            r["kid"] for r in sub if r["updates"] == 10000
        ):
            candidates.append(best)
    print(min(candidates, key=lambda r: r["kid"])["tau"] if candidates else 0)


def freeze():
    rows = read_rows("confirmation")
    selected = shortlist()
    assert {(r["tau"], r["updates"], r["nfe"]) for r in rows} == set(selected)
    for recipe in ("decay", "cooldown"):
        while len(read_rows("confirmation", recipe)) < 2:
            time.sleep(10)
        rows += read_rows("confirmation", recipe)
    best = min(r["fid"] for r in rows)
    finalists = [r for r in rows if r["fid"] <= 1.01 * best]
    winner = min(finalists, key=lambda r: (r["lpips"], r["nfe"], r["fid"]))
    _, v = folds()
    np.savez_compressed(STUDY / "validation_ids.npz", male=v[0], female=v[1])
    decision = {
        "winner": winner,
        "screened": len(read_rows("screen"))
        + len(read_rows("screen", "decay"))
        + len(read_rows("screen", "cooldown")),
        "confirmed": len(rows),
        "min_confirmation_fid": best,
        "rule": "Within 1% of the lowest confirmation FID, minimize LPIPS, then ULA steps.",
        "refit_seeds": [42, 137, 271],
        "selection_train_seed": 42,
    }
    atomic(STUDY / "selection.json", decision)
    print(winner["tau"], winner["updates"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["extra", "longer", "freeze"])
    args = p.parse_args()
    {"extra": extension, "longer": longer, "freeze": freeze}[args.step]()
