"""Random Forest baseline on hand-made flow statistics
(mean / std / min / max of packet size and time gap, packet count, upload share).

    python src/baseline.py
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from common import ROOT, flow_statistics, load_processed
from dataset import cap_per_class, describe_split, get_split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    X, y_cat, y_vpn, groups, _ = load_processed(args.data)
    split = get_split(args.data, args.seed)
    print(describe_split(split, y_cat, y_vpn, groups))
    tr = cap_per_class(split["train"], y_cat, args.cap, args.seed)
    F = flow_statistics(X)

    kw = dict(n_estimators=args.trees, n_jobs=-1, random_state=args.seed, class_weight="balanced")
    rf_cat = RandomForestClassifier(**kw).fit(F[tr], y_cat[tr])
    rf_vpn = RandomForestClassifier(**kw).fit(F[tr], y_vpn[tr].astype(int))

    for name in ("val", "test"):
        idx = split[name]
        if len(idx) == 0:
            continue
        pc = rf_cat.predict(F[idx])
        pv = rf_vpn.predict(F[idx])
        print(f"{name}: acc {accuracy_score(y_cat[idx], pc):.4f} | macroF1 "
              f"{f1_score(y_cat[idx], pc, average='macro', labels=np.unique(y_cat[idx]), zero_division=0):.4f}"
              f" | vpn acc {accuracy_score(y_vpn[idx], pv):.4f}")

    out = ROOT / "checkpoints"
    out.mkdir(exist_ok=True)
    joblib.dump({"category": rf_cat, "vpn": rf_vpn, "data": args.data, "seed": args.seed}, out / "rf.joblib")
    print(f"saved {out / 'rf.joblib'}")


if __name__ == "__main__":
    main()
