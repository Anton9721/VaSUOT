"""Run the class-imbalance training notebooks sequentially in fresh Python processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
NOTEBOOKS = ("01_vareot_training", "02_ulightot_training", "03_su_vareot_training")


def notebook_source(path, seed):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    source = []
    parameter_cells = 0
    for cell in cells:
        tags = cell["metadata"].get("tags", [])
        if cell["cell_type"] != "code" or "plot-only" in tags:
            continue
        source.append("".join(cell["source"]))
        if "parameters" in tags:
            parameter_cells += 1
            source.append(f"seed = {seed}\nretrain = False")
    if parameter_cells != 1:
        raise ValueError(f"{path.name} needs exactly one parameters cell")
    return "\n\n".join(source) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--dry-run", action="store_true", help="Check and list runs without executing them")
    args = parser.parse_args()
    for seed in dict.fromkeys(args.seeds):
        for name in NOTEBOOKS:
            path = HERE / "notebooks" / f"{name}.ipynb"
            source = notebook_source(path, seed)
            compile(source, str(path), "exec")
            print(f"[{path.name} | seed={seed}]", flush=True)
            if args.dry_run:
                continue
            # A real source file lets TrainingResults fingerprint functions just as in Jupyter.
            tmp = NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".py", delete=False)
            script = Path(tmp.name)
            try:
                with tmp:
                    tmp.write(source)
                command = [sys.executable, "-u", str(script)]
                with subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE,
                                      env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                           "MPLBACKEND": "Agg"}) as process:
                    try:
                        for line in process.stdout:
                            # Keep per-checkpoint iteration messages in interactive notebooks.
                            if line.startswith(b"Saved ") and b", step=" in line:
                                continue
                            sys.stdout.buffer.write(line)
                            sys.stdout.buffer.flush()
                        if process.wait():
                            raise subprocess.CalledProcessError(process.returncode, command)
                    except BaseException:
                        process.kill()
                        raise
            finally:
                script.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
