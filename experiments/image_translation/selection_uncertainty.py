"""Paired delete-group jackknife for confirmation KID differences."""

import json

import numpy as np
import pandas as pd
from .tune import CACHE, STUDY
from .validation import key, read_rows


def jackknife(f, y):
    # The validation rows are in the same fixed random order for every configuration.
    n = len(f)
    assert n == len(y) == 1024
    f = f.astype(np.float64)
    y = y.astype(np.float64)
    xx = (1 + f @ f.T / f.shape[1]) ** 3
    yy = (1 + y @ y.T / y.shape[1]) ** 3
    xy = (1 + f @ y.T / y.shape[1]) ** 3
    np.fill_diagonal(xx, 0)
    np.fill_diagonal(yy, 0)

    def kid(i):
        sl = np.ix_(i, i)
        m = len(i)
        return (xx[sl].sum() + yy[sl].sum()) / (m * (m - 1)) - 2 * xy[sl].mean()

    all_ids = np.arange(n)
    return kid(all_ids), np.array([kid(all_ids[all_ids // 64 != j]) for j in range(16)])


def main():
    cache = CACHE / "confirmation"
    winner = json.loads((STUDY / "selection.json").read_text())["winner"]

    def name(r):
        folder = (
            CACHE / r["recipe"] / "confirmation"
            if r.get("recipe") != "constant"
            else cache
        )
        return folder / (key(r["tau"], r["updates"], r["nfe"]) + ".npy")

    y = np.load(cache / "target.npy")
    best, best_jk = jackknife(np.load(name(winner)), y)
    rows = []
    for r in (
        read_rows("confirmation")
        + read_rows("confirmation", "decay")
        + read_rows("confirmation", "cooldown")
    ):
        value, leave = jackknife(np.load(name(r)), y)
        np.testing.assert_allclose(value, r["kid"], atol=1e-10)
        d = leave - best_jk
        rows.append(
            {
                "tau": r["tau"],
                "recipe": r["recipe"],
                "updates": r["updates"],
                "nfe": r["nfe"],
                "kid": value,
                "kid_minus_selected": value - best,
                "paired_kid_se": float(d.std(ddof=1) * (15 / 4)),
            }
        )
    pd.DataFrame(rows).sort_values("kid").to_csv(STUDY / "paired_kid.csv", index=False)


if __name__ == "__main__":
    main()
