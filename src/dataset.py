"""PyTorch Dataset and the session-level train/validation/test split.

Flows from one recording session never appear in more than one split, so the
model cannot score well by recognising a session. ISCX stores many sessions as
an "a"/"b" pair of files (e.g. email1a.pcap / email1b.pcap: the same session
captured twice), so those pairs are kept together.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from common import CATEGORIES, load_processed


def session_of(filename: str) -> str:
    """Recording session of a capture file: ISCX a/b pairs share one session.

    email1a.pcap, email1b.pcap -> email1;  aim_chat_3a.pcap -> aim_chat_3;
    files without an a/b suffix (AIMchat1, custom captures) are their own session.
    """
    stem = Path(filename).stem.lower()
    m = re.match(r"^(.*\d)[ab]$", stem)
    return m.group(1) if m else stem


def session_groups(groups, meta):
    """Per-flow session index, from per-flow file index and meta.json."""
    names = [session_of(f["file"]) for f in meta["files"]]
    ids = {s: i for i, s in enumerate(dict.fromkeys(names))}
    file_to_session = np.array([ids[s] for s in names])
    return file_to_session[groups]


def split_by_file(groups, y_cat, y_vpn, fractions=(0.70, 0.15, 0.15), seed=42):
    """Assign whole groups (recording sessions) to train/val/test.

    Files are stratified by (category, vpn) and assigned greedily so that each
    split gets roughly its share of *flows*. Each stratum with >= 3 files gives
    at least one file to validation and to test.
    Returns a dict of index arrays.
    """
    rng = np.random.default_rng(seed)
    file_ids = np.unique(groups)
    flows_per_file = {g: int((groups == g).sum()) for g in file_ids}
    first_idx = {g: int(np.argmax(groups == g)) for g in file_ids}
    strata: dict[tuple, list] = {}
    for g in file_ids:
        i = first_idx[g]
        strata.setdefault((int(y_cat[i]), int(y_vpn[i])), []).append(g)

    assign = {}
    frac = np.array(fractions)
    for files in strata.values():
        files = list(rng.permutation(files))
        got = np.zeros(3)
        if len(files) >= 3:  # seed val and test with one file each
            for s in (1, 2):
                g = files.pop()
                assign[g] = s
                got[s] += flows_per_file[g]
        # largest files first, each to the split furthest below its target
        for g in sorted(files, key=lambda g: -flows_per_file[g]):
            total = got.sum() + flows_per_file[g]
            s = int(np.argmax(frac * total - got))
            assign[g] = s
            got[s] += flows_per_file[g]

    split_of_flow = np.array([assign[g] for g in groups])
    return {name: np.where(split_of_flow == s)[0] for s, name in enumerate(("train", "val", "test"))}


def get_split(data_dir, seed=42):
    """Load the saved split for a processed folder, creating it on first use."""
    d = Path(data_dir)
    path = d / f"split_session_seed{seed}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in ("train", "val", "test")}
    _, y_cat, y_vpn, groups, meta = load_processed(d)
    split = split_by_file(session_groups(groups, meta), y_cat, y_vpn, seed=seed)
    np.savez(path, **split)
    return split


def cap_per_class(idx, y_cat, cap, seed=42):
    """Undersample so no category has more than `cap` flows (training only)."""
    if not cap:
        return idx
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y_cat[idx]):
        ci = idx[y_cat[idx] == c]
        keep.append(rng.choice(ci, cap, replace=False) if len(ci) > cap else ci)
    return np.sort(np.concatenate(keep))


def class_weights(y, n_classes=len(CATEGORIES)):
    """Inverse-frequency weights, normalised to mean 1; absent classes get 0."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    present = counts > 0
    w[present] /= w[present].mean()
    return w.astype(np.float32)


def describe_split(split, y_cat, y_vpn, groups):
    lines = []
    for name, idx in split.items():
        cats = np.bincount(y_cat[idx], minlength=len(CATEGORIES))
        lines.append(f"{name:5s}: {len(idx):7d} flows, {len(np.unique(groups[idx])):4d} files, "
                     f"vpn {int(y_vpn[idx].sum()):6d} | "
                     + " ".join(f"{c}={n}" for c, n in zip(CATEGORIES, cats)))
    return "\n".join(lines)


try:
    import torch
    from torch.utils.data import Dataset

    class FlowDataset(Dataset):
        def __init__(self, X, y_cat, y_vpn):
            self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
            self.y_cat = torch.from_numpy(np.asarray(y_cat, dtype=np.int64))
            self.y_vpn = torch.from_numpy(np.asarray(y_vpn, dtype=np.float32))

        def __len__(self):
            return len(self.X)

        def __getitem__(self, i):
            return self.X[i], self.y_cat[i], self.y_vpn[i]
except ImportError:  # baseline.py works without torch
    pass


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Show the file-level split")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    X, y_cat, y_vpn, groups, meta = load_processed(a.data)
    print(describe_split(get_split(a.data, a.seed), y_cat, y_vpn, groups))
