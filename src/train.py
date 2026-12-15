"""Train a deep model with the multi-task loss
    loss = CrossEntropy(category, class-weighted) + BCE(vpn)

    python src/train.py --model cnn
    python src/train.py --model lstm
    python src/train.py --model transformer

Fine-tune an ISCX model on custom captures (Section 6.6):
    python src/train.py --model cnn --data data/processed_custom \
        --init checkpoints/cnn.pt --lr 1e-4 --tag cnn_finetuned
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import CATEGORIES, ROOT, load_processed, set_seed
from dataset import FlowDataset, cap_per_class, class_weights, describe_split, get_split
from models import MODELS, build_model, count_parameters


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    cats, vpns, ycs, yvs = [], [], [], []
    for x, yc, yv in loader:
        lc, lv = model(x.to(device))
        cats.append(lc.argmax(1).cpu())
        vpns.append((lv > 0).float().cpu())
        ycs.append(yc)
        yvs.append(yv)
    return (torch.cat(cats).numpy(), torch.cat(vpns).numpy(),
            torch.cat(ycs).numpy(), torch.cat(yvs).numpy())


def run_epoch(model, loader, opt, ce, bce, device, vpn_weight):
    model.train()
    total, n = 0.0, 0
    for x, yc, yv in loader:
        x, yc, yv = x.to(device), yc.to(device), yv.to(device)
        lc, lv = model(x)
        loss = ce(lc, yc) + vpn_weight * bce(lv, yv)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / n


@torch.no_grad()
def eval_loss(model, loader, ce, bce, device, vpn_weight):
    model.eval()
    total, n = 0.0, 0
    for x, yc, yv in loader:
        x, yc, yv = x.to(device), yc.to(device), yv.to(device)
        lc, lv = model(x)
        total += (ce(lc, yc) + vpn_weight * bce(lv, yv)).item() * len(x)
        n += len(x)
    return total / n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), default="cnn")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7, help="early-stopping patience (epochs)")
    ap.add_argument("--cap", type=int, default=5000, help="max training flows per category (0 = no cap)")
    ap.add_argument("--vpn-weight", type=float, default=1.0, help="weight of the VPN loss term")
    ap.add_argument("--init", help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--tag", help="checkpoint name (default: model name)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device(args.device)
    tag = args.tag or args.model

    X, y_cat, y_vpn, groups, meta = load_processed(args.data)
    split = get_split(args.data, args.seed)
    print(describe_split(split, y_cat, y_vpn, groups))
    tr = cap_per_class(split["train"], y_cat, args.cap, args.seed)
    if len(tr) < len(split["train"]):
        print(f"train capped at {args.cap}/category: {len(split['train'])} -> {len(tr)} flows")
    if len(split["val"]) == 0:
        raise SystemExit("Validation split is empty: add more capture files per class.")

    mk = lambda idx, shuffle: DataLoader(FlowDataset(X[idx], y_cat[idx], y_vpn[idx]),
                                         batch_size=args.batch_size, shuffle=shuffle,
                                         num_workers=args.workers, drop_last=False)
    train_loader, val_loader = mk(tr, True), mk(split["val"], False)

    model = build_model(args.model).to(device)
    if args.init:
        state = torch.load(args.init, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict(state)
        print(f"initialised from {args.init}")
    print(f"{args.model}: {count_parameters(model):,} parameters, device {device}")

    w = torch.tensor(class_weights(y_cat[tr]), device=device)
    ce = nn.CrossEntropyLoss(weight=w)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{tag}.pt"
    best_f1, best_epoch, bad, history = -1.0, 0, 0, []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss = run_epoch(model, train_loader, opt, ce, bce, device, args.vpn_weight)
        va_loss = eval_loss(model, val_loader, ce, bce, device, args.vpn_weight)
        pc, pv, yc, yv = predict(model, val_loader, device)
        f1 = f1_score(yc, pc, average="macro", labels=np.unique(yc), zero_division=0)
        acc, vacc = (pc == yc).mean(), (pv == yv).mean()
        sched.step(va_loss)
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss, val_acc=float(acc),
                            val_macro_f1=float(f1), val_vpn_acc=float(vacc), lr=opt.param_groups[0]["lr"]))
        improved = f1 > best_f1
        print(f"epoch {epoch:3d} | train {tr_loss:.4f} | val {va_loss:.4f} | acc {acc:.4f} "
              f"| macroF1 {f1:.4f} | vpn {vacc:.4f} | {time.time() - t0:.1f}s{'  *' if improved else ''}")
        if improved:
            best_f1, best_epoch, bad = f1, epoch, 0
            torch.save({"model": args.model, "tag": tag, "state_dict": model.state_dict(),
                        "epoch": epoch, "val_macro_f1": float(f1), "categories": CATEGORIES,
                        "data": str(args.data), "seed": args.seed}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping (no improvement for {args.patience} epochs)")
                break

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / f"history_{tag}.json").write_text(json.dumps(history, indent=2))
    print(f"best val macro F1 {best_f1:.4f} at epoch {best_epoch} -> {ckpt_path}")


if __name__ == "__main__":
    main()
