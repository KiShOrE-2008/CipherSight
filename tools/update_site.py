"""Publish evaluation results to the showcase page (docs/).

    python src/evaluate.py && python src/robustness.py
    python tools/update_site.py --dataset "ISCX VPN-nonVPN 2016"

Copies results/results.csv into docs/results.json and the confusion matrix and
robustness plots into docs/assets/results/. Until this runs, the page shows
"training in progress" instead of numbers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
ORDER = ["Random Forest", "LSTM", "Transformer", "1D-CNN"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help='e.g. "ISCX VPN-nonVPN 2016"')
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"), help="processed folder, to count test flows")
    a = ap.parse_args()

    csv = RESULTS / "results.csv"
    if not csv.exists():
        raise SystemExit("results/results.csv not found: run src/evaluate.py first.")
    df = pd.read_csv(csv)
    df["order"] = df["Model"].map({m: i for i, m in enumerate(ORDER)}).fillna(len(ORDER))
    models = df.sort_values("order").drop(columns="order").to_dict(orient="records")

    test_flows = None
    split = sorted(Path(a.data).glob("split_*seed*.npz"))
    if split:
        test_flows = int(len(np.load(split[0])["test"]))

    out = DOCS / "assets" / "results"
    out.mkdir(parents=True, exist_ok=True)
    figures = []
    for name, display in [("cnn", "1D-CNN"), ("rf", "Random Forest"), ("lstm", "LSTM"), ("transformer", "Transformer")]:
        src = RESULTS / f"confusion_{name}.png"
        if src.exists():
            shutil.copy2(src, out / src.name)
            figures.append({"src": f"assets/results/{src.name}", "caption": f"Confusion matrix, {display} (rows: true class)"})
    if (RESULTS / "robustness.png").exists():
        shutil.copy2(RESULTS / "robustness.png", out / "robustness.png")
        figures.append({"src": "assets/results/robustness.png", "caption": "Macro F1 as random padding is added to every packet"})

    (DOCS / "results.json").write_text(json.dumps({
        "dataset": a.dataset,
        "test_flows": test_flows,
        "generated": dt.date.today().isoformat(),
        "models": models,
        "figures": figures,
    }, indent=2))
    print(f"wrote docs/results.json ({len(models)} models) and {len(figures)} figures")


if __name__ == "__main__":
    main()
