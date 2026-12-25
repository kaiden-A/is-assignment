"""Execute all benchmark notebooks in place so their outputs are current."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "src" / "is_assignment" / "ML"
NOTEBOOKS = [
    "k-means.ipynb",
    "hierarchical-clustering.ipynb",
    "DBScan.ipynb",
    "model-comparison.ipynb",
]


def main() -> None:
    for name in NOTEBOOKS:
        path = (ML_DIR / name).resolve()
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=1200,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        )
        client.execute()
        nbformat.write(notebook, path)
        print("executed", name)


if __name__ == "__main__":
    main()
