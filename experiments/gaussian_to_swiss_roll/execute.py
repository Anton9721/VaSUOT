"""Execute the notebook with a local Jupyter kernel, including rich outputs."""
import argparse
import os
from pathlib import Path

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager


def main():
    default = Path(__file__).resolve().parent / "notebooks/gaussian_to_swiss_roll.ipynb"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", type=Path, default=default)
    parser.add_argument("--output", type=Path, help="Save an executed copy at this path.")
    args = parser.parse_args()
    path = args.notebook.resolve()
    output = args.output.resolve() if args.output else path
    os.chdir(path.parent)
    book = nbformat.read(path, as_version=4)
    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()
    try:
        for cell in book.cells:
            if cell.cell_type != "code":
                continue
            cell.outputs = []
            client.execute(cell.source)
            while True:
                msg = client.get_iopub_msg(timeout=60)
                kind, content = msg["msg_type"], msg["content"]
                if kind == "execute_input":
                    cell.execution_count = content["execution_count"]
                elif kind == "status" and content["execution_state"] == "idle":
                    break
                elif kind == "error":
                    raise RuntimeError("\n".join(content["traceback"]))
                elif kind in ("display_data", "execute_result", "stream"):
                    cell.outputs.append(nbformat.v4.output_from_msg(msg))
            print(f"Executed cell {cell.execution_count}", flush=True)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()
    nbformat.validate(book)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    nbformat.write(book, temp)
    temp.replace(output)


if __name__ == "__main__":
    main()
