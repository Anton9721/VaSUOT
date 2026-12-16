"""Evaluate the frozen selection, on all eligible FFHQ test latents."""

import hashlib
import json
import shutil
import time

import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from attributes import assess, classifier, rates, target_values
from evaluate import SEED, SETTINGS, decode, image, load_decoder, panel
from fid import frechet_distance
from PIL import Image
from pytorch_fid.inception import InceptionV3
from train import DATA, EPS, OUT, ROOT, UPDATES, data, network
from tune import CACHE, STUDY, run_dir
from validation import atomic

# isort: split
from inference import ULASampler


class Test:
    def __init__(self):
        cfg = json.loads((STUDY / "selection.json").read_text())["winner"]
        self.recipe = cfg.get("recipe", "constant")
        self.tau, self.steps, self.nfe = cfg["tau"], cfg["updates"], cfg["nfe"]
        self.path = STUDY / "test"
        self.path.mkdir(exist_ok=True)
        self.z, self.labels = data()
        self.ids = np.flatnonzero(self.labels[60000:] == "male") + 60000
        self.x = torch.from_numpy(self.z[self.ids]).cuda()
        self.dec = load_decoder()
        self.inception = (
            InceptionV3([3], resize_input=False).cuda().eval().requires_grad_(False)
        )
        self.lpips = (
            lpips.LPIPS(net="alex", version="0.1", verbose=False)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        self.photos = np.load(DATA / "test_images.npy", mmap_mode="r")
        self.top = np.asarray(
            json.loads((OUT / "summary.json").read_text())["panel_ids"]
        )
        self.index = np.searchsorted(self.ids, self.top)
        np.testing.assert_array_equal(self.ids[self.index], self.top)
        pilot_key = hashlib.sha256((OUT / "model.pt").read_bytes()).hexdigest()[:16]
        with np.load(
            ROOT / "checkpoints" / "alae_man_woman_fid" / pilot_key / "female_0.npz"
        ) as f:
            self.target = f["mu"], f["cov"]

    def sample(self, state, nfe):
        model = network().cuda().eval().requires_grad_(False)
        model.load_state_dict(state["potential"])
        sampler = ULASampler(
            eps=EPS, tau=state["tau"], num_steps=nfe, step_size=dict(SETTINGS)[nfe]
        )
        rng = torch.Generator(device="cuda").manual_seed(SEED + 2)
        torch.cuda.synchronize()
        start = time.perf_counter()
        values = torch.cat(
            [
                sampler.sample_conditional(b, model, generator=rng)[:, 0]
                for b in self.x.split(256)
            ]
        )
        torch.cuda.synchronize()
        assert torch.isfinite(values).all()
        return values, time.perf_counter() - start

    def full(self, seed, nfe, pilot=False, selection_fit=False):
        tag = "pilot" if pilot else ("validationfit" if selection_fit else f"s{seed}")
        prefix = self.path / f"{tag}_nfe{nfe}"
        fname = prefix.with_suffix(".json")
        if fname.is_file():
            return
        file = (
            OUT / "model.pt"
            if pilot
            else run_dir(self.tau, seed, not selection_fit, self.recipe)
            / f"step{self.steps}.pt"
        )
        state = torch.load(file, weights_only=True)
        if not pilot:
            assert (state["seed"], state["tau"], state["step"], state["full"]) == (
                seed,
                self.tau,
                self.steps,
                not selection_fit,
            )
            shutil.copy2(file, self.path / f"model_{tag}.pt")
        y, seconds = self.sample(state, nfe)
        result = {
            "seed": seed,
            "tau": int(state["tau"]),
            "updates": state["step"],
            "training_recipe": state.get(
                "recipe", "constant" if selection_fit else "pilot"
            ),
            "nfe": nfe,
            "eta": dict(SETTINGS)[nfe],
            "sources": len(y),
            "target_count": int((self.labels[60000:] == "female").sum()),
            "ula_seconds": seconds,
            **assess(y, self.ids),
        }
        # The pilot FID script uses precisely these source IDs, chains, decoder seeds and target features.
        measured_fid, lp = self.image_metrics(y, f"{tag} {nfe}", compute_fid=not pilot)
        result["fid"] = (
            json.loads((OUT / "fid.json").read_text())["fid_by_nfe"][str(nfe)]
            if pilot
            else measured_fid
        )
        assert np.isfinite(lp).all() and len(lp) == 130 and np.isfinite(result["fid"])
        result.update(
            original_lpips_mean=float(np.mean(lp)), original_lpips_count=len(lp)
        )
        np.savez_compressed(
            prefix.with_suffix(".npz"),
            ffhq_index=self.ids,
            latent=y.cpu().numpy(),
            lpips=np.array(lp),
        )
        atomic(fname, result)
        print(result, flush=True)

    def image_metrics(self, y, tag, *, compute_fid=True):
        """Apply the common decoder, Inception features and original-photo LPIPS protocol."""
        limit = int((self.ids < 60300).sum()) if not compute_fid else len(y)
        features = []
        lp = []
        with torch.no_grad():
            for offset in range(0, limit, 16):
                batch = []
                for j in range(offset, min(offset + 16, limit)):
                    k = int(self.ids[j]) - 60000
                    frame = decode(self.dec, y[j], SEED + k).float() / 255
                    if k < 300:
                        original = (
                            torch.from_numpy(self.photos[k].copy())
                            .permute(2, 0, 1)[None]
                            .cuda()
                            .float()
                            / 127.5
                            - 1
                        )
                        lp.append(float(self.lpips(original, frame * 2 - 1).item()))
                    if compute_fid:
                        batch.append(
                            F.interpolate(
                                frame,
                                size=(299, 299),
                                mode="bilinear",
                                align_corners=False,
                            )
                        )
                if batch:
                    features.append(
                        self.inception(torch.cat(batch))[0].flatten(1).cpu().numpy()
                    )
                if offset % 1024 == 0:
                    print(tag, offset, limit, flush=True)
        if not compute_fid:
            return None, lp
        features = np.concatenate(features).astype(np.float64)
        assert features.shape == (len(self.ids), 2048) and np.isfinite(features).all()
        return float(
            frechet_distance(
                *self.target, features.mean(0), np.cov(features, rowvar=False)
            )
        ), lp

    def pictures(self):
        def thumbs(z):
            return [
                image(decode(self.dec, q, SEED + int(k) - 60000))
                for q, k in zip(z, self.top)
            ]

        photo = [Image.fromarray(self.photos[k - 60000]) for k in self.top]
        rec = thumbs(self.x[self.index])

        def translated(tag, steps):
            with np.load(self.path / f"{tag}_nfe{steps}.npz") as f:
                return thumbs(torch.from_numpy(f["latent"][self.index]).cuda())

        ids = self.top - 60000
        primary = translated("s42", self.nfe)
        panel(
            [
                photo,
                rec,
                translated("pilot", self.nfe),
                translated("validationfit", self.nfe),
            ],
            [
                "Input",
                "ALAE reconstruction",
                "Pilot τ = 16\n5,000 updates",
                f"Selected τ = {self.tau}\n{self.steps:,} updates",
            ],
            ids,
            f"Man → Woman · Frozen checkpoint at {self.nfe} ULA steps",
            self.path / "frozen_checkpoint.png",
            tau=self.tau,
        )
        nfelabel = [f"SU-VarEOT\n{s} steps\nη = {eta:g}" for s, eta in SETTINGS]
        panel(
            [photo, rec] + [translated("s42", s) for s, _ in SETTINGS],
            ["Input", "ALAE reconstruction", *nfelabel],
            ids,
            "Man → Woman · Selected SU-VarEOT",
            self.path / "man_woman.png",
            tau=self.tau,
        )
        panel(
            [
                photo,
                translated("pilot", self.nfe),
                primary,
                translated("s137", self.nfe),
                translated("s271", self.nfe),
            ],
            [
                "Input",
                f"Pilot τ = 16\n{UPDATES:,} updates",
                f"Selected τ = {self.tau}\nTraining seed 42",
                f"Selected τ = {self.tau}\nTraining seed 137",
                f"Selected τ = {self.tau}\nTraining seed 271",
            ],
            ids,
            f"Man → Woman · Pilot and refits at {self.nfe} ULA steps",
            self.path / "comparison.png",
            tau=self.tau,
        )
        state = torch.load(self.path / "model_s42.pt", weights_only=True)
        model = network().cuda().eval().requires_grad_(False)
        model.load_state_dict(state["potential"])
        sampler = ULASampler(
            eps=EPS,
            tau=self.tau,
            num_steps=self.nfe,
            step_size=dict(SETTINGS)[self.nfe],
        )
        extra = sampler.sample_conditional(
            self.x[self.index],
            model,
            num_samples=2,
            generator=torch.Generator(device="cuda").manual_seed(SEED + 3),
        )
        panel(
            [photo, primary, thumbs(extra[:, 0]), thumbs(extra[:, 1])],
            ["Input", "Translation 1", "Translation 2", "Translation 3"],
            ids,
            f"Man → Woman · Three conditional draws at {self.nfe} steps",
            self.path / "conditional.png",
            tau=self.tau,
        )


def main():
    test = Test()
    test.full(42, test.nfe, True)
    test.full(42, test.nfe, selection_fit=True)
    for seed in (42, 137, 271):
        test.full(seed, test.nfe)
    for nfe, _ in SETTINGS:
        test.full(42, nfe)
    test.pictures()
    rows = [
        json.loads(p.read_text()) | {"fit": p.stem.split("_")[0]}
        for p in test.path.glob("*_nfe*.json")
    ]
    pd.DataFrame(rows).sort_values(["fit", "nfe"]).to_csv(
        test.path / "metrics.csv", index=False
    )
    test_truth = target_values()
    check = {}
    x = torch.from_numpy(np.array(test.z[60000:]))
    for name, y in test_truth.items():
        clf = classifier().eval()
        clf.load_state_dict(
            torch.load(CACHE / "attributes" / (name + ".pt"), weights_only=True)
        )
        with torch.no_grad():
            pred = (clf(x).flatten() > 0).numpy()
        check[name] = rates(y[60000:], pred)
    atomic(test.path / "attribute_test.json", check)


if __name__ == "__main__":
    main()
