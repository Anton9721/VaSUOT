"""Common-source screening and independent confirmation in decoded image space."""

import argparse
import json
import time

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from evaluate import SEED, SETTINGS, decode, load_decoder
from pytorch_fid.inception import InceptionV3
from scipy.linalg import svdvals
from tune import CACHE, DATA, EPS, PENALTIES, STEPS, STUDY, folds, network, run_dir

# isort: split
from inference import ULASampler


def atomic(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)


def key(tau, updates, nfe):
    return f"t{tau}_u{updates}_n{nfe}"


def metrics(f, h, with_fid=False):
    f, h = f.astype(np.float64), h.astype(np.float64)

    def kernel(x, y):
        return (1 + (x @ y.T) / x.shape[1]) ** 3

    ff, hh, fh = kernel(f, f), kernel(h, h), kernel(f, h)
    n, m = len(f), len(h)
    kid = (
        (ff.sum() - ff.trace()) / (n * (n - 1))
        + (hh.sum() - hh.trace()) / (m * (m - 1))
        - 2 * fh.mean()
    )
    res = {"kid": float(kid)}
    if with_fid:
        d = f.mean(0) - h.mean(0)
        f = (f - f.mean(0)) / np.sqrt(n - 1)
        h = (h - h.mean(0)) / np.sqrt(m - 1)
        # Exact low-rank FID, including the complete 2048-dimensional covariance.
        res["fid"] = float(
            d @ d + (f * f).sum() + (h * h).sum() - 2 * svdvals(f @ h.T).sum()
        )
    return res


class Validation:
    def __init__(self, confirmation, recipe="constant"):
        self.split = "confirmation" if confirmation else "screen"
        self.recipe = recipe
        self.path = (STUDY if recipe == "constant" else STUDY / recipe) / self.split
        self.path.mkdir(exist_ok=True, parents=True)
        self.cache = (CACHE if recipe == "constant" else CACHE / recipe) / self.split
        self.cache.mkdir(exist_ok=True, parents=True)
        window = slice(512, None) if confirmation else slice(512)
        self.src, self.tgt = [ind[window] for ind in folds()[1]]
        self.codes = np.load(DATA / "latents.npy", mmap_mode="r")
        self.dec = load_decoder()
        self.inc = (
            InceptionV3([3], resize_input=False).cuda().eval().requires_grad_(False)
        )
        self.lp = (
            lpips.LPIPS(net="alex", version="0.1", verbose=False)
            .cuda()
            .eval()
            .requires_grad_(False)
            if confirmation
            else None
        )
        self.target = self.reference()
        self.x = torch.from_numpy(self.codes[self.src]).cuda()

    def reference(self):
        path = CACHE / self.split / "target.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            return np.load(path)
        z = torch.from_numpy(self.codes[self.tgt]).cuda()
        f, _ = self.features(z, self.tgt)
        np.save(path, f)
        return f

    @torch.no_grad()
    def features(self, z, ids, compare=None):
        features = []
        distances = []
        for start in range(0, len(ids), 16):
            parts = []
            for j in range(start, min(start + 16, len(ids))):
                seed = SEED + int(ids[j])
                img = decode(self.dec, z[j], seed).float() / 255
                if compare is not None:
                    src = decode(self.dec, compare[j], seed).float() / 255
                    distances.append(self.lp(src * 2 - 1, img * 2 - 1).item())
                parts.append(
                    F.interpolate(
                        img, size=(299, 299), mode="bilinear", align_corners=False
                    )
                )
            features.append(self.inc(torch.cat(parts))[0].flatten(1).cpu().numpy())
        return np.concatenate(features), distances

    def assess(self, tau, updates, steps):
        result = self.path / (key(tau, updates, steps) + ".json")
        if result.exists():
            return
        ck = torch.load(
            run_dir(tau, 42, False, self.recipe) / f"step{updates}.pt",
            weights_only=True,
        )
        assert (ck["tau"], ck["step"], ck["full"]) == (tau, updates, False)
        eta = dict(SETTINGS)[steps]
        model = network().cuda().eval().requires_grad_(False)
        model.load_state_dict(ck["potential"])
        sampler = ULASampler(eps=EPS, tau=tau, num_steps=steps, step_size=eta)
        rng = torch.Generator(device="cuda").manual_seed(
            9201 if self.lp is None else 9202
        )
        y = torch.cat(
            [
                sampler.sample_conditional(b, model, generator=rng)[:, 0]
                for b in self.x.split(256)
            ]
        )
        assert torch.isfinite(y).all()
        f, lp = self.features(
            y, self.src, compare=self.x if self.lp is not None else None
        )
        assert np.isfinite(f).all()
        np.save(self.cache / (key(tau, updates, steps) + ".npy"), f)
        out = metrics(f, self.target, with_fid=self.lp is not None)
        out.update(
            tau=tau,
            recipe=self.recipe,
            updates=updates,
            nfe=steps,
            eta=eta,
            n=len(f),
            displacement=float((y - self.x).norm(dim=1).mean()),
        )
        if lp:
            out["lpips"] = float(np.mean(lp))
        atomic(result, out)
        print(self.split, out, flush=True)


def read_rows(stage, recipe="constant"):
    base = STUDY if recipe == "constant" else STUDY / recipe
    return [
        {"recipe": recipe, **json.loads(p.read_text())}
        for p in (base / stage).glob("*.json")
    ]


def shortlist():
    rows = read_rows("screen")
    chosen = set()
    for tau in sorted({r["tau"] for r in rows}):
        best = sorted([r for r in rows if r["tau"] == tau], key=lambda r: r["kid"])[:2]
        chosen.update((r["tau"], r["updates"], r["nfe"]) for r in best)
    for nfe, _ in SETTINGS:
        r = min((r for r in rows if r["nfe"] == nfe), key=lambda r: r["kid"])
        chosen.add((r["tau"], r["updates"], r["nfe"]))
    return sorted(chosen)


def run_screen(taus, checkpoints, recipe="constant"):
    evaluator = Validation(False, recipe)
    pending = {(t, u, s) for t in taus for u in checkpoints for s, _ in SETTINGS}
    while pending:
        for t, u, s in sorted(pending):
            if (run_dir(t, 42, False, recipe) / f"step{u}.pt").is_file():
                evaluator.assess(t, u, s)
                pending.remove((t, u, s))
                break
        else:
            time.sleep(12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["screen", "confirm"])
    p.add_argument("--taus", nargs="+", type=int, default=PENALTIES)
    p.add_argument("--steps", nargs="+", type=int, default=STEPS)
    p.add_argument(
        "--recipe", choices=("constant", "decay", "cooldown"), default="constant"
    )
    args = p.parse_args()
    if args.stage == "screen":
        run_screen(args.taus, args.steps, args.recipe)
    else:
        ev = Validation(True, args.recipe)
        settings = (
            shortlist()
            if args.recipe == "constant"
            else [
                (r["tau"], r["updates"], r["nfe"])
                for r in sorted(
                    read_rows("screen", args.recipe), key=lambda r: r["kid"]
                )[:2]
            ]
        )
        for setting in settings:
            ev.assess(*setting)
