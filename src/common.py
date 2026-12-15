"""Shared constants and helpers for CipherSight."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = ["email", "chat", "streaming", "file_transfer", "voip", "p2p"]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}

SEQ_LEN = 30          # packets kept per flow
N_FEATURES = 3        # size, direction, time gap
MIN_PACKETS = 5       # shorter flows are dropped
MTU = 1500.0

# Ports of background / infrastructure traffic that is never classified.
BACKGROUND_PORTS = {
    53,    # DNS
    5353,  # mDNS
    5355,  # LLMNR
    137, 138, 139,  # NetBIOS
    1900,  # SSDP
    67, 68,  # DHCP
    546, 547,  # DHCPv6
    123,   # NTP
    3702,  # WS-Discovery
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_processed(data_dir: str | Path):
    """Load arrays written by preprocess.py."""
    d = Path(data_dir)
    X = np.load(d / "X.npy")
    y_cat = np.load(d / "y_cat.npy")
    y_vpn = np.load(d / "y_vpn.npy")
    groups = np.load(d / "groups.npy")
    meta = json.loads((d / "meta.json").read_text())
    return X, y_cat, y_vpn, groups, meta


def flow_statistics(X: np.ndarray) -> np.ndarray:
    """Hand-made flow statistics for the Random Forest baseline.

    For size and time gap: mean, std, min, max over real (non-padded)
    packets, plus packet count and the share of client->server packets.
    Padding rows are recognised by direction == 0.
    """
    mask = X[:, :, 1] != 0
    n = mask.sum(1).clip(min=1)
    feats = []
    for k in (0, 2):  # size, gap
        v = X[:, :, k]
        mean = (v * mask).sum(1) / n
        var = (((v - mean[:, None]) ** 2) * mask).sum(1) / n
        vmin = np.where(mask, v, np.inf).min(1)
        vmax = np.where(mask, v, -np.inf).max(1)
        feats += [mean, np.sqrt(var), vmin, vmax]
    up = ((X[:, :, 1] > 0) & mask).sum(1) / n
    feats += [n.astype(np.float32), up]
    return np.stack(feats, 1).astype(np.float32)
