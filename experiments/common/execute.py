"""Execute the notebook with a local Jupyter kernel, including rich outputs."""
import os
import sys
from pathlib import Path

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager


def main():
    path = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
            (Path(__file__).resolve().parents[1] / "gaussian_to_swiss_roll/gaussian_to_swiss_roll.ipynb"))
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
    temp = path.with_suffix(".tmp")
    nbformat.write(book, temp)
    temp.replace(path)


if __name__ == "__main__":
    main()
