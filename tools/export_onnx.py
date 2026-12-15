"""Export the trained 1D-CNN to ONNX for the Rust dashboard, and write
parity fixtures so the Rust feature code can be checked against Python.

    python tools/export_onnx.py                       # checkpoints/cnn.pt -> dashboard/model/cnn.onnx
    python tools/export_onnx.py --fixtures a.pcap b.pcapng

The exported graph takes x (batch, 30, 3) and returns
  category_probs (batch, 6)  softmax over common.CATEGORIES
  vpn_prob       (batch,)    sigmoid
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import CATEGORIES, MIN_PACKETS, SEQ_LEN  # noqa: E402
from flows import FlowTable, flow_to_matrix, read_pcap  # noqa: E402
from models import load_checkpoint  # noqa: E402


class WithProbabilities(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        lc, lv = self.model(x)
        return torch.softmax(lc, 1), torch.sigmoid(lv)


def export(ckpt_path: Path, out: Path):
    model, ckpt = load_checkpoint(ckpt_path)
    if ckpt["model"] != "cnn":
        sys.exit("Only the CNN is exported (LSTM packed sequences do not export cleanly).")
    wrapped = WithProbabilities(model).eval()
    x = torch.zeros(1, SEQ_LEN, 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapped, (x,), str(out), input_names=["x"],
                      output_names=["category_probs", "vpn_prob"],
                      dynamic_axes={"x": {0: "batch"}, "category_probs": {0: "batch"}, "vpn_prob": {0: "batch"}},
                      opset_version=17, dynamo=False)
    meta = {"categories": CATEGORIES, "seq_len": SEQ_LEN, "source": str(ckpt_path.name),
            "epoch": ckpt.get("epoch"), "val_macro_f1": ckpt.get("val_macro_f1")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    # check ONNX output against PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out))
    xs = np.random.default_rng(0).normal(size=(64, SEQ_LEN, 3)).astype(np.float32)
    xs[:, :, 1] = np.sign(xs[:, :, 1])
    pc_o, pv_o = sess.run(None, {"x": xs})
    with torch.no_grad():
        pc_t, pv_t = wrapped(torch.from_numpy(xs))
    err = max(np.abs(pc_o - pc_t.numpy()).max(), np.abs(pv_o - pv_t.numpy()).max())
    print(f"exported {out} (max |onnx - torch| = {err:.2e})")
    return wrapped


def write_fixture(pcap: Path, wrapped, out_dir: Path):
    """Offline flows (no early emit), as the Rust `extract` code produces them."""
    mats = []
    table = FlowTable(lambda f: mats.append(flow_to_matrix(f.packets)),
                      idle_timeout=10.0, active_timeout=15.0, min_packets=MIN_PACKETS)
    for p in read_pcap(str(pcap)):
        table.add(p)
    table.flush()
    X = np.stack(mats).astype(np.float32)
    with torch.no_grad():
        pc, pv = wrapped(torch.from_numpy(X))
    fixture = {"pcap": pcap.name, "matrices": X.tolist(),
               "category_probs": pc.numpy().tolist(), "vpn_prob": pv.numpy().tolist()}
    path = out_dir / (pcap.name + ".json")
    path.write_text(json.dumps(fixture))
    print(f"fixture {path.name}: {len(X)} flows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "cnn.pt"))
    ap.add_argument("--out", default=str(ROOT / "dashboard" / "model" / "cnn.onnx"))
    ap.add_argument("--fixtures", nargs="*", default=[], help="PCAPs to turn into parity fixtures")
    ap.add_argument("--fixture-dir", default=str(ROOT / "dashboard" / "tests" / "fixtures"))
    a = ap.parse_args()
    wrapped = export(Path(a.checkpoint), Path(a.out))
    fdir = Path(a.fixture_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    for p in a.fixtures:
        write_fixture(Path(p), wrapped, fdir)


if __name__ == "__main__":
    main()
