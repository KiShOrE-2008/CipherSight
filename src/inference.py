"""Uniform prediction interface over the deep models and the Random Forest."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import ROOT, flow_statistics

MODEL_ORDER = ["rf", "lstm", "transformer", "cnn"]
DISPLAY = {"rf": "Random Forest", "lstm": "LSTM", "transformer": "Transformer", "cnn": "1D-CNN"}


class Predictor:
    """predict(X) -> (category probabilities (N, 6), VPN probability (N,))."""

    def __init__(self, name: str, path: Path):
        self.name, self.path = name, path
        if path.suffix == ".joblib":
            import joblib
            # joblib uses pickle: only load rf.joblib files produced by our own baseline.py.
            self.kind = "rf"
            self.rf = joblib.load(path)
            for m in ("category", "vpn"):  # single-threaded predict: no pool start-up per call
                self.rf[m].n_jobs = 1
        else:
            import torch
            from models import load_checkpoint
            self.kind = "torch"
            self.torch = torch
            self.model, self.ckpt = load_checkpoint(path, "cpu")

    @property
    def display(self):
        return DISPLAY.get(self.name, self.name)

    def predict(self, X: np.ndarray, batch_size: int = 1024):
        if self.kind == "rf":
            F = flow_statistics(X)
            rc, rv = self.rf["category"], self.rf["vpn"]
            pc = np.zeros((len(X), 6), np.float32)
            pc[:, rc.classes_] = rc.predict_proba(F)
            pv_all = rv.predict_proba(F)
            pv = pv_all[:, list(rv.classes_).index(1)] if 1 in rv.classes_ else np.zeros(len(X))
            return pc, pv.astype(np.float32)
        torch = self.torch
        pcs, pvs = [], []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                lc, lv = self.model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], np.float32)))
                pcs.append(torch.softmax(lc, 1).numpy())
                pvs.append(torch.sigmoid(lv).numpy())
        return np.concatenate(pcs), np.concatenate(pvs)


def available_predictors(names=None) -> list[Predictor]:
    ck = ROOT / "checkpoints"
    found = []
    for name in names or MODEL_ORDER:
        p = ck / ("rf.joblib" if name == "rf" else f"{name}.pt")
        if p.exists():
            found.append(Predictor(name, p))
    return found
