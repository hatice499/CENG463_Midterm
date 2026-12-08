"""Re-execute every notebook (Q1 ... Q5) from a clean kernel, in order, and record run times.

Usage (from the project root, with the virtual environment active):
    python src/run_all.py

Each notebook is executed top to bottom and saved in place with its new outputs;
all tables and figures in results/ are regenerated. Run times are written to
results/run_times.csv.
"""
import csv
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("Q[1-5]_*.ipynb"))


def main():
    if not NOTEBOOKS:
        sys.exit("No notebooks found in notebooks/")
    rows, total = [], 0.0
    for path in NOTEBOOKS:
        print(f"Running {path.name} ...", flush=True)
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(nb, timeout=None, kernel_name="python3",
                                resources={"metadata": {"path": str(path.parent)}})
        t0 = time.time()
        client.execute()
        elapsed = time.time() - t0
        nbformat.write(nb, path)
        total += elapsed
        rows.append({"notebook": path.name, "seconds": round(elapsed, 1)})
        print(f"  done in {elapsed / 60:.1f} min", flush=True)
    rows.append({"notebook": "TOTAL", "seconds": round(total, 1)})
    out = ROOT / "results" / "run_times.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["notebook", "seconds"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nAll notebooks executed in {total / 60:.1f} min. Run times saved to {out}")


if __name__ == "__main__":
    main()
