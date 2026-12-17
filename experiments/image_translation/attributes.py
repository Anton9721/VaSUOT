"""Diagnostic latent classifiers for the FFHQ annotations in the Light UOT study."""

import json

import numpy as np
import torch
from torch import nn
from .tune import CACHE, DATA, STUDY, folds


def classifier():
    return nn.Sequential(
        nn.Linear(512, 256),
        nn.SiLU(),
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Linear(128, 1),
    )


def target_values():
    gender = np.load(DATA / "gender.npy").reshape(-1)
    age = np.load(DATA / "age.npy").reshape(-1)
    return {
        "gender": np.where(gender == "female", 1, np.where(gender == "male", 0, -1)),
        "age": np.where(age > 44, 1, np.where(age >= 16, 0, -1)),
    }


def rates(truth, predicted):
    valid = truth >= 0
    return {
        "n": int(valid.sum()),
        "accuracy": float((truth[valid] == predicted[valid]).mean()),
        "balanced_accuracy": float(
            np.mean([(predicted[truth == k] == k).mean() for k in (0, 1)])
        ),
    }


def fit():
    torch.set_num_threads(2)
    train, val = folds()
    train, val = np.concatenate(train), np.concatenate(val)
    x = torch.from_numpy(np.load(DATA / "latents.npy"))
    all_y = target_values()
    folder = CACHE / "attributes"
    folder.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, y in all_y.items():
        torch.manual_seed(337)
        model = classifier()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        classes = [torch.from_numpy(train[y[train] == k]) for k in [0, 1]]
        train_y = torch.from_numpy(y.astype(np.float32))
        for _ in range(1200):
            ids = torch.cat([k[torch.randint(len(k), (128,))] for k in classes])
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[ids]).flatten(), train_y[ids]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = (model(x[val]).flatten() > 0).numpy()
        stats[name] = rates(y[val], pred)
        torch.save(model.eval().state_dict(), folder / (name + ".pt"))
    (STUDY / "attribute_validation.json").write_text(json.dumps(stats, indent=2))
    print(stats)


def assess(y, source_ids):
    truth = target_values()
    out = {}
    for name in truth:
        model = classifier().eval()
        model.load_state_dict(
            torch.load(CACHE / "attributes" / (name + ".pt"), weights_only=True)
        )
        with torch.no_grad():
            pred = (model(y.detach().cpu()).flatten() > 0).numpy()
        if name == "gender":
            out["predicted_target_fraction"] = float(pred.mean())
        else:
            report = rates(truth["age"][source_ids], pred)
            out["source_age_group_preservation"] = report["accuracy"]
            out["age_eligible_sources"] = report["n"]
    return out


if __name__ == "__main__":
    fit()
