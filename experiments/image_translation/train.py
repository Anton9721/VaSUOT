"""SU-VarEOT on the unpaired 512-D FFHQ latents distributed with VarEOT."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from vasuot.config import OptimizerConfig, TrainingConfig
from vasuot.models import MLP
from vasuot.objectives import SemiUnbalancedVarEOTObjective
from vasuot.samplers import TensorSampler
from vasuot.trainer import VaSUOTTrainer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED, EPS, TAU, UPDATES = 42, 1.0, 16.0, 5000
RESULTS = HERE / "results"
OUT = RESULTS / "pilot"
DATA = ROOT / "data"


def data():
    x = np.load(DATA / "latents.npy", mmap_mode="r")
    labels = np.load(DATA / "gender.npy").reshape(-1)
    if x.shape != (70000, 512) or labels.shape != (70000,) or not np.isfinite(x).all():
        raise ValueError("Expected 70,000 finite FFHQ latents with aligned attributes")
    return x, labels


def network():
    return MLP(512, [256, 256, 256], activation="silu")


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    x, labels = data()
    train, test = x[:60000], x[60000:]
    groups = ["male", "female"]
    samplers = [
        TensorSampler(
            torch.from_numpy(train[labels[:60000] == g]).cuda(), replacement=False
        )
        for g in groups
    ]
    rng = np.random.default_rng(2027)
    validation = [
        torch.from_numpy(
            test[rng.choice(np.flatnonzero(labels[60000:] == g), 256, replace=False)]
        ).cuda()
        for g in groups
    ]
    noise = torch.randn(
        256,
        256,
        512,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(2027),
    )
    config = TrainingConfig(
        num_steps=UPDATES,
        batch_size=256,
        seed=SEED,
        validate_every=500,
        track_peak_memory=True,
    )
    optim = OptimizerConfig(
        learning_rate=3e-4, betas=(0.7, 0.8), weight_decay=1e-4, grad_clip_norm=1e5
    )
    objective = SemiUnbalancedVarEOTObjective(
        eps=EPS, tau=TAU, num_noise_samples=256, exp_clip=30
    )
    trainer = VaSUOTTrainer.from_config(
        potential=network(),
        normalizer=network(),
        objective=objective,
        optimizer_config=optim,
        training_config=config,
        ema_momentum=0.999,
    )
    info = {
        "method": "SU-VarEOT",
        "task": "FFHQ Man→Woman",
        "eps": EPS,
        "tau": TAU,
        "K": 256,
        "seed": SEED,
        "hidden": [256] * 3,
        "training": asdict(config),
        "optimizer": asdict(optim),
        "ema": 0.999,
        "exp_clip": 30,
        "train_counts": [s.num_samples for s in samplers],
        "test_counts": [int(np.sum(labels[60000:] == g)) for g in groups],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    (OUT / "protocol.json").write_text(json.dumps(info, indent=2))
    start = time.monotonic()
    with (OUT / "training.jsonl").open("w") as log:
        for i in range(1, UPDATES + 1):
            step = trainer.train_step(*samplers)
            if i == 1 or i % 100 == 0:
                row = asdict(step)
                if i == 1 or i % 500 == 0:
                    with torch.no_grad():
                        val = objective(
                            *validation,
                            trainer.inference_potential,
                            trainer.normalizer,
                            noise=noise,
                        )
                    row["fixed_test_loss"] = val.loss.item()
                    row["fixed_test_clip"] = val.partition_clipped_fraction.item()
                row["elapsed_s"] = time.monotonic() - start
                print(json.dumps(row), file=log, flush=True)
                print(i, round(step.loss, 4), round(row["elapsed_s"], 1), flush=True)
            if i % 1000 == 0:
                tmp = OUT / "model.tmp"
                torch.save(
                    {
                        "potential": trainer.inference_potential.state_dict(),
                        "normalizer": trainer.normalizer.state_dict(),
                        "step": i,
                        "eps": EPS,
                        "tau": TAU,
                    },
                    tmp,
                )
                tmp.replace(OUT / "model.pt")


if __name__ == "__main__":
    main()
