"""Turn labelled PCAP files into flow feature sequences.

    python src/preprocess.py --input data/raw --output data/processed

Labels come from file names:
  * custom captures:  <category>_<app>_<vpn|nonvpn>_<nn>.pcap
  * ISCX VPN-nonVPN:  keyword rules in ISCX_RULES (e.g. vpn_skype-chat1a.pcap)
Files that match no rule (e.g. web browsing) are skipped and listed.

Output (in --output):
  X.npy       (N, 30, 3) float32  size/1500, direction, log1p(gap ms)
  y_cat.npy   (N,) int64          index into common.CATEGORIES
  y_vpn.npy   (N,) float32        1 = VPN
  groups.npy  (N,) int64          capture-file index, used for the split
  meta.json   categories, file list, per-file flow counts, settings
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from common import CAT_TO_IDX, CATEGORIES, MIN_PACKETS
from flows import FlowTable, flow_to_matrix, read_pcap

PCAP_EXT = {".pcap", ".pcapng", ".cap"}

# Ordered (substring, category) rules for ISCX VPN-nonVPN 2016 file names.
# Order matters: the first match wins, so specific names come first.
ISCX_RULES = [
    ("torrent", "p2p"),
    ("email", "email"), ("gmail", "email"),        # gmailchat is chat, handled below
    ("netflix", "streaming"), ("spotify", "streaming"),
    ("vimeo", "streaming"), ("youtube", "streaming"),
    ("ftps", "file_transfer"), ("sftp", "file_transfer"), ("scp", "file_transfer"),
    ("file", "file_transfer"),                      # skype_file, vpn_skype-files
    ("audio", "voip"), ("voipbuster", "voip"),
    ("video", "voip"),                              # video calls (Skype/FB/Hangouts)
    ("chat", "chat"), ("aim", "chat"), ("icq", "chat"),
]


def label_from_name(path: Path) -> tuple[str, int] | None:
    """Return (category, is_vpn) for a capture file, or None to skip it."""
    name = path.stem.lower()

    # 1. Custom naming convention: <category>_<app>_<vpn|nonvpn>_<nn>
    m = re.match(r"^(email|chat|streaming|file_transfer|voip|p2p)_.+_(vpn|nonvpn)_\d+$", name)
    if m:
        return m.group(1), int(m.group(2) == "vpn")

    # 2. ISCX naming
    is_vpn = int(name.startswith("vpn"))
    if "gmailchat" in name or "hangouts_chat" in name or "hangout_chat" in name:
        return "chat", is_vpn
    for key, cat in ISCX_RULES:
        if key in name:
            return cat, is_vpn
    return None


def process_file(path: str, idle: float, active: float, min_packets: int):
    mats = []
    table = FlowTable(lambda f: mats.append(flow_to_matrix(f.packets)),
                      idle_timeout=idle, active_timeout=active, min_packets=min_packets)
    n_pkts = 0
    for pkt in read_pcap(path):
        table.add(pkt)
        n_pkts += 1
    table.flush()
    X = np.stack(mats) if mats else np.zeros((0, 30, 3), np.float32)
    return path, X, n_pkts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", default=["data/raw"], help="folders (searched recursively) or files")
    ap.add_argument("--output", default="data/processed")
    ap.add_argument("--idle-timeout", type=float, default=10.0, help="seconds without packets that end a flow")
    ap.add_argument("--active-timeout", type=float, default=15.0,
                    help="max flow duration in seconds; long flows (VPN tunnels) are cut into several")
    ap.add_argument("--min-packets", type=int, default=MIN_PACKETS)
    ap.add_argument("--max-flows-per-file", type=int, default=0,
                    help="randomly keep at most this many flows per file (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    files = []
    for inp in args.input:
        p = Path(inp)
        files += [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in PCAP_EXT)
    labelled, skipped = [], []
    for f in files:
        lab = label_from_name(f)
        (labelled.append((f, *lab)) if lab else skipped.append(f.name))
    if not labelled:
        sys.exit(f"No labelled capture files found in {args.input}")
    print(f"{len(labelled)} labelled files, {len(skipped)} skipped")
    if skipped:
        print("  skipped (no label rule):", ", ".join(skipped[:20]), "..." if len(skipped) > 20 else "")

    rng = np.random.default_rng(args.seed)
    label_of = {str(f): (c, v) for f, c, v in labelled}
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_file, str(f), args.idle_timeout, args.active_timeout, args.min_packets)
                for f, _, _ in labelled]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                path, X, n_pkts = fut.result()
            except Exception as e:  # corrupt capture: report and continue
                print(f"  [{i}/{len(futs)}] ERROR {e}")
                continue
            if args.max_flows_per_file and len(X) > args.max_flows_per_file:
                X = X[rng.choice(len(X), args.max_flows_per_file, replace=False)]
            results[path] = X
            cat, vpn = label_of[path]
            print(f"  [{i}/{len(futs)}] {Path(path).name}: {n_pkts} pkts -> {len(X)} flows "
                  f"({cat}, {'vpn' if vpn else 'nonvpn'})")

    Xs, ycat, yvpn, groups, file_meta = [], [], [], [], []
    for path in sorted(results):
        X = results[path]
        if len(X) == 0:
            continue
        cat, vpn = label_of[path]
        gid = len(file_meta)
        file_meta.append({"file": Path(path).name, "category": cat, "vpn": vpn, "flows": len(X)})
        Xs.append(X)
        ycat += [CAT_TO_IDX[cat]] * len(X)
        yvpn += [vpn] * len(X)
        groups += [gid] * len(X)
    if not Xs:
        sys.exit("No flows extracted.")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", np.concatenate(Xs).astype(np.float32))
    np.save(out / "y_cat.npy", np.array(ycat, np.int64))
    np.save(out / "y_vpn.npy", np.array(yvpn, np.float32))
    np.save(out / "groups.npy", np.array(groups, np.int64))
    (out / "meta.json").write_text(json.dumps({
        "categories": CATEGORIES,
        "files": file_meta,
        "settings": vars(args),
    }, indent=2))

    counts = Counter((CATEGORIES[c], "vpn" if v else "nonvpn") for c, v in zip(ycat, yvpn))
    print(f"\nSaved {len(ycat)} flows from {len(file_meta)} files to {out}/")
    for (c, v), n in sorted(counts.items()):
        print(f"  {c:14s} {v:7s} {n:7d}")


if __name__ == "__main__":
    main()
