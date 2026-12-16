"""Full-test FID against decoded target latents using the reference FID Inception."""

import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from evaluate import SEED, SETTINGS, decode, load_decoder
from pytorch_fid.inception import InceptionV3
from scipy.linalg import eigh, eigvalsh
from train import EPS, OUT, ROOT, TAU, UPDATES, data, network

# isort: split
from inference import ULASampler


def frechet_distance(mu1, cov1, mu2, cov2):
    # The symmetric PSD product has the same square-root trace as cov1 @ cov2.
    values, vectors = eigh(cov1)
    root = (vectors * np.sqrt(values.clip(min=0))) @ vectors.T
    product = root @ cov2 @ root
    spectrum = eigvalsh((product + product.T) * 0.5)
    delta = mu1 - mu2
    return (
        delta @ delta
        + np.trace(cov1)
        + np.trace(cov2)
        - 2 * np.sqrt(spectrum.clip(min=0)).sum()
    )


def main():
    z, labels = data()
    test = z[60000:]
    torch.manual_seed(SEED)
    dec = load_decoder()
    inc = InceptionV3([3], resize_input=False).cuda().eval().requires_grad_(False)
    model_file = OUT / "model.pt"
    state = torch.load(model_file, weights_only=True)
    assert (state["step"], state["eps"], state["tau"]) == (UPDATES, EPS, TAU)
    g = network().cuda().eval().requires_grad_(False)
    g.load_state_dict(state["potential"])
    key = hashlib.sha256(model_file.read_bytes()).hexdigest()[:16]
    cache = ROOT / "checkpoints" / "alae_man_woman_fid" / key
    cache.mkdir(parents=True, exist_ok=True)

    def stats(domain, steps, eta):
        idx = np.flatnonzero(labels[60000:] == domain)
        name = f"{domain}_{steps}"
        file = cache / (name + ".npz")
        if file.exists():
            with np.load(file) as s:
                return s["mu"], s["cov"]
        x = torch.from_numpy(test[idx]).cuda()
        if steps:
            rng = torch.Generator(device="cuda").manual_seed(SEED + 2)
            sampler = ULASampler(eps=EPS, tau=TAU, num_steps=steps, step_size=eta)
            x = torch.cat(
                [
                    sampler.sample_conditional(b, g, generator=rng)[:, 0]
                    for b in x.split(256)
                ]
            )
        assert torch.isfinite(x).all()
        features = []
        with torch.no_grad():
            for offset in range(0, len(idx), 16):
                batch = []
                for j in range(offset, min(offset + 16, len(idx))):
                    img = decode(dec, x[j], SEED + int(idx[j])).float() / 255
                    batch.append(
                        F.interpolate(
                            img, size=(299, 299), mode="bilinear", align_corners=False
                        )
                    )
                features.append(inc(torch.cat(batch))[0].flatten(1).cpu().numpy())
                if offset % 512 == 0:
                    print(name, offset, len(idx), flush=True)
        a = np.concatenate(features).astype(np.float64)
        assert a.shape == (len(idx), 2048) and np.isfinite(a).all()
        mu, cov = a.mean(0), np.cov(a, rowvar=False)
        tmp = file.with_suffix(".partial.npz")
        np.savez(tmp, mu=mu, cov=cov)
        tmp.replace(file)
        return mu, cov

    started = time.perf_counter()
    target = stats("female", 0, 0.0)
    results = {}
    for steps, eta in reversed(SETTINGS):
        gen = stats("male", steps, eta)
        value = float(frechet_distance(*target, *gen))
        assert np.isfinite(value) and value >= 0
        results[str(steps)] = value
        meta = {
            "metric": "pytorch-fid pool3 (2048), FFHQ 1024px → bilinear 299px",
            "translated_count": int((labels[60000:] == "male").sum()),
            "target_reconstruction_count": int((labels[60000:] == "female").sum()),
            "fid_by_nfe": results,
            "elapsed_s": time.perf_counter() - started,
        }
        temp = OUT / "fid.tmp"
        temp.write_text(json.dumps(meta, indent=2))
        temp.replace(OUT / "fid.json")
        print("FID", steps, value, flush=True)


if __name__ == "__main__":
    main()
