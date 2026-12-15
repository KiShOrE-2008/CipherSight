"""Generate small synthetic, labelled PCAP files for testing the pipeline
end to end before the real dataset is downloaded. The traffic is fake:
headers only, zero-filled payload, made-up private addresses.

    python tools/make_synthetic.py --out data/synthetic --files-per-class 6
    python src/preprocess.py --input data/synthetic --output data/processed_synth

Results on this data say nothing about real-world accuracy.
"""
from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path

CATS = ["email", "chat", "streaming", "file_transfer", "voip", "p2p"]


def ipv4(src, dst, proto, sport, dport, payload_len):
    l4 = (struct.pack("!HHIIBBHHH", sport, dport, 0, 0, 0x50, 0x18, 65535, 0, 0) if proto == 6
          else struct.pack("!HHHH", sport, dport, 8 + payload_len, 0))
    total = 20 + len(l4) + payload_len
    hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total, 0, 0x4000, 64, proto, 0, bytes(src), bytes(dst))
    return hdr + l4 + bytes(payload_len)


def ether(ip_pkt):
    return b"\x02" * 6 + b"\x04" * 6 + b"\x08\x00" + ip_pkt


def pattern(cat, rng):
    """Yield (gap_s, payload_len, upstream) for one flow of a category."""
    n = rng.randint(8, 60)
    for i in range(n):
        if cat == "streaming":
            yield (rng.expovariate(400) if i % 10 else rng.uniform(0.5, 2)), rng.choice([1400, 1400, 1200]), i % 10 == 0
        elif cat == "voip":
            yield rng.gauss(0.02, 0.002), rng.randint(60, 160), i % 2 == 0
        elif cat == "chat":
            yield rng.expovariate(0.8), rng.randint(40, 400), rng.random() < 0.5
        elif cat == "file_transfer":
            yield rng.expovariate(800), 1400 if rng.random() < 0.9 else 40, rng.random() < 0.1
        elif cat == "email":
            yield rng.expovariate(20) if i < 10 else rng.expovariate(2), rng.randint(40, 1400) if i < 6 else rng.randint(40, 200), i % 3 == 0
        else:  # p2p
            yield rng.expovariate(50), rng.choice([68, 300, 1400, 1400, 16000 % 1400]), rng.random() < 0.4


def make_file(path, cat, vpn, rng, n_flows):
    client = [192, 168, 1, 5]
    vpn_server = [10, 99, 0, 1]
    packets = []
    for _ in range(n_flows):
        t = rng.uniform(0, 300)
        server = [10, rng.randint(0, 255), rng.randint(0, 255), rng.randint(1, 254)]
        proto = 17 if cat in ("voip", "streaming") and rng.random() < 0.6 else 6
        sport, dport = rng.randint(30000, 60000), {"email": 993, "p2p": rng.randint(6881, 6999)}.get(cat, 443)
        for gap, size, up in pattern(cat, rng):
            t += abs(gap)
            if vpn:  # everything inside one UDP tunnel, with tunnel overhead
                ip = ipv4(client if up else vpn_server, vpn_server if up else client, 17,
                          51820 if not up else 41000, 41000 if not up else 51820, min(size + 60, 1472))
            else:
                ip = (ipv4(client, server, proto, sport, dport, size) if up
                      else ipv4(server, client, proto, dport, sport, size))
            packets.append((t, ether(ip)))
    packets.sort(key=lambda p: p[0])
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for t, data in packets:
            sec = int(t) + 1_700_000_000
            fh.write(struct.pack("<IIII", sec, int((t % 1) * 1e6), len(data), len(data)))
            fh.write(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--files-per-class", type=int, default=6)
    ap.add_argument("--flows-per-file", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cat in CATS:
        for vpn in (0, 1):
            for i in range(1, a.files_per_class + 1):
                name = f"{cat}_synthetic_{'vpn' if vpn else 'nonvpn'}_{i:02d}.pcap"
                make_file(out / name, cat, vpn, rng, a.flows_per_file)
    print(f"wrote {len(CATS) * 2 * a.files_per_class} files to {out}/")


if __name__ == "__main__":
    main()
