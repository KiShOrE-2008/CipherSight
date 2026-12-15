"""Padding attack: add 0..P random bytes to every real packet of each test flow
and measure how much macro F1 drops, for P = 0, 20, ..., 100.

    python src/robustness.py
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import MTU, ROOT, load_processed
from dataset import get_split
from inference import available_predictors


def pad_packets(X, max_pad, rng):
    """Increase each real packet's size by U{0..max_pad} bytes (capped at the MTU)."""
    Xp = X.copy()
    real = Xp[:, :, 1] != 0
    extra = rng.integers(0, max_pad + 1, size=real.shape) / MTU
    Xp[:, :, 0] = np.where(real, np.minimum(Xp[:, :, 0] + extra, 1.0), 0.0)
    return Xp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--pads", type=int, nargs="+", default=[0, 20, 40, 60, 80, 100])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    X, y_cat, y_vpn, _, _ = load_processed(args.data)
    idx = get_split(args.data, args.seed)["test"]
    X, y_cat = X[idx], y_cat[idx]
    labels = np.unique(y_cat)
    preds = available_predictors()
    if not preds:
        raise SystemExit("No trained models in checkpoints/.")

    rows = []
    for p in preds:
        for pad in args.pads:
            rng = np.random.default_rng(args.seed)
            pc, _ = p.predict(pad_packets(X, pad, rng))
            f1 = f1_score(y_cat, pc.argmax(1), average="macro", labels=labels, zero_division=0)
            rows.append({"Model": p.display, "Max padding (bytes)": pad, "Macro F1": f1})
            print(f"{p.display:14s} pad {pad:3d}: macro F1 {f1:.4f}")

    df = pd.DataFrame(rows)
    base = df[df["Max padding (bytes)"] == 0].set_index("Model")["Macro F1"]
    df["F1 drop"] = df.apply(lambda r: base.get(r["Model"], np.nan) - r["Macro F1"], axis=1)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "robustness.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in df.groupby("Model", sort=False):
        ax.plot(g["Max padding (bytes)"], g["Macro F1"], marker="o", label=name)
    ax.set_xlabel("Random padding per packet, up to (bytes)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Robustness to packet padding")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=150)
    print(f"saved {out / 'robustness.csv'} and robustness.png")


if __name__ == "__main__":
    main()
