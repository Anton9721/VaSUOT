"""Portable experiment results for the class-imbalance notebooks."""
import ast
import csv
import hashlib
import inspect
import json
import os
import textwrap
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def report_progress(notebook, seed, stage, eps, tau=None):
    tau_label = "-" if tau is None else f"{tau:g}"
    print(f"[{notebook} | seed={seed} | eps={eps:g} | tau={tau_label}] {stage}", flush=True)


def save_metrics(path, rows):
    tmp = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="",
                             suffix=".tmp", delete=False)
    temporary = Path(tmp.name)
    try:
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class TrainingResults:
    def __init__(self, directory, settings, functions, make_model, device, *, key_names=(), single_model=False):
        definitions = []
        for fn in functions:
            definitions.append(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn)))))
        self.settings = dict(settings, training_code=hashlib.sha256(
            "\n".join(definitions).encode()).hexdigest())
        key = json.dumps(self.settings, sort_keys=True).encode()
        self.directory = Path(directory) / hashlib.sha256(key).hexdigest()[:16]
        self.make_model = make_model
        self.device = device
        self.single_model = single_model
        self.key_names = key_names

    def path(self, key):
        values = key if isinstance(key, tuple) else (key,)
        if self.key_names:
            label = "_".join(
                f"{name}{str(value).removesuffix('.0')}" for name, value in zip(self.key_names, values, strict=True)
            )
        else:
            label = str(key)
        return self.directory / f"{label}_seed{self.settings['seed']}.pt"

    def save(self, key, result, x_val, y_val):
        if self.single_model:
            model, history = result
            weights = model.state_dict()
        else:
            history, snapshots = result
            weights = {step: model.state_dict() for step, model in snapshots.items()}
        payload = dict(settings=self.settings, run=key, history=history, weights=weights,
                       x_val=x_val.detach().cpu(), y_val=y_val.detach().cpu())
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, self.path(key))
        finally:
            temporary.unlink(missing_ok=True)

    def _model(self, weights):
        with torch.random.fork_rng(devices=[]):
            model = self.make_model()
        model.load_state_dict(weights)
        return model.to(self.device).eval().requires_grad_(False)

    def load(self, key):
        data = torch.load(self.path(key), weights_only=True, map_location="cpu")
        if data["settings"] != self.settings or data["run"] != key:
            raise ValueError(f"Unexpected checkpoint contents: {self.path(key)}")
        if self.single_model:
            result = self._model(data["weights"]), data["history"]
        else:
            snapshots = {step: self._model(w) for step, w in data["weights"].items()}
            result = data["history"], snapshots
        return result, data["x_val"].to(self.device), data["y_val"].to(self.device)

    def load_all(self, keys):
        runs = {}
        x_val = y_val = None
        for key in keys:
            runs[key], x, y = self.load(key)
            if x_val is not None and not (torch.equal(x_val, x) and torch.equal(y_val, y)):
                raise ValueError("Selected runs have different validation samples")
            x_val, y_val = x, y
        return runs, x_val, y_val
