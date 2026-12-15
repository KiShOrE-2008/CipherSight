"""Evaluate every trained model on the held-out test split.

    python src/evaluate.py                                   # ISCX test split
    python src/evaluate.py --external data/processed_custom  # all flows of another set

Writes to results/: results.md / results.csv (comparison table),
confusion_<model>.png and report_<model>.txt.
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from common import CATEGORIES, ROOT, load_processed
from dataset import get_split
from inference import available_predictors


def inference_ms_per_flow(pred, X, n=300):
    """Latency of classifying one flow at a time on CPU (live-use setting)."""
    sample = X[:n]
    pred.predict(sample[:5], batch_size=1)  # warm-up
    t0 = time.perf_counter()
    for i in range(len(sample)):
        pred.predict(sample[i:i + 1], batch_size=1)
    return (time.perf_counter() - t0) * 1000 / max(len(sample), 1)


def plot_confusion(cm, title, path):
    try:
        import seaborn as sns
    except ImportError:
        sns = None
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    if sns:
        sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1, cbar=True,
                    xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=ax)
    else:
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(6), CATEGORIES, rotation=45, ha="right")
        ax.set_yticks(range(6), CATEGORIES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--external", help="evaluate on ALL flows of this processed folder instead")
    ap.add_argument("--models", nargs="+", help="names, e.g. rf cnn cnn_finetuned (default: all found)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.external:
        X, y_cat, y_vpn, _, _ = load_processed(args.external)
        idx, suffix = np.arange(len(X)), "_external"
    else:
        X, y_cat, y_vpn, _, _ = load_processed(args.data)
        idx, suffix = get_split(args.data, args.seed)["test"], ""
    X, y_cat, y_vpn = X[idx], y_cat[idx], y_vpn[idx]
    print(f"evaluating on {len(X)} flows")

    preds = available_predictors(args.models)
    if not preds:
        raise SystemExit("No trained models in checkpoints/. Run baseline.py / train.py first.")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    rows = []
    labels = np.unique(y_cat)
    for p in preds:
        pc, pv = p.predict(X)
        yc_hat, yv_hat = pc.argmax(1), (pv > 0.5).astype(np.float32)
        cm = confusion_matrix(y_cat, yc_hat, labels=range(len(CATEGORIES)))
        plot_confusion(cm, f"{p.display}{' (external)' if suffix else ''}", out / f"confusion_{p.name}{suffix}.png")
        report = classification_report(y_cat, yc_hat, labels=labels,
                                        target_names=[CATEGORIES[i] for i in labels], digits=4, zero_division=0)
        (out / f"report_{p.name}{suffix}.txt").write_text(report)
        row = {
            "Model": p.display,
            "Accuracy (%)": 100 * accuracy_score(y_cat, yc_hat),
            "Macro F1": f1_score(y_cat, yc_hat, average="macro", labels=labels, zero_division=0),
            "VPN accuracy (%)": 100 * accuracy_score(y_vpn, yv_hat),
            "Inference (ms/flow)": inference_ms_per_flow(p, X),
        }
        rows.append(row)
        print(f"\n== {p.display} ==\n{report}")

    df = pd.DataFrame(rows)
    df.to_csv(out / f"results{suffix}.csv", index=False)
    fmt = df.copy()
    for c, f in [("Accuracy (%)", "{:.2f}"), ("Macro F1", "{:.4f}"),
                 ("VPN accuracy (%)", "{:.2f}"), ("Inference (ms/flow)", "{:.3f}")]:
        fmt[c] = fmt[c].map(f.format)
    md = "| " + " | ".join(fmt.columns) + " |\n| " + " | ".join("---" for _ in fmt.columns) + " |\n"
    md += "".join("| " + " | ".join(map(str, r)) + " |\n" for r in fmt.itertuples(index=False))
    (out / f"results{suffix}.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
