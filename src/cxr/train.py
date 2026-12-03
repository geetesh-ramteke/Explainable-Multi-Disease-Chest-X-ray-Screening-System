"""Train a multi-label CXR classifier.  python -m cxr.train --config configs/default.yaml --arch densenet121"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import CXRDataset
from .labels import DISEASES
from .losses import MaskedBCE, compute_pos_weight
from .metrics import mean_auc, per_class_auc
from .models import build_model
from .utils import get_device, predict_logits


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--arch"); ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float); ap.add_argument("--batch-size", type=int)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for k in ("arch", "epochs", "lr"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.batch_size:
        cfg["batch_size"] = args.batch_size

    seed_everything(cfg["seed"])
    device = get_device()
    df = pd.read_csv(cfg["manifest"])
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]

    cap = cfg.get("max_images_per_source")
    if cap:  # keep huge sources (NIH/CheXpert) from drowning out the small TB datasets
        train_df = pd.concat([g.sample(min(len(g), cap), random_state=cfg["seed"]) for _, g in train_df.groupby("source")])
    print(f"train={len(train_df)} val={len(val_df)} device={device}")
    print(train_df.groupby("source")[DISEASES].agg(lambda s: int((s == 1).sum())))

    kw = dict(num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    train_loader = DataLoader(CXRDataset(train_df, cfg["img_size"], train=True), batch_size=cfg["batch_size"], shuffle=True, drop_last=True, **kw)

    model = build_model(cfg["arch"], len(DISEASES), pretrained=True, img_size=cfg["img_size"]).to(device)
    pos_w = compute_pos_weight(train_df, cfg["pos_weight_max"]).to(device)
    print("pos_weight:", dict(zip(DISEASES, pos_w.tolist())))
    criterion = MaskedBCE(pos_w, cfg["focal_gamma"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(train_loader), pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(cfg["out_dir"]) / cfg["arch"]
    out.mkdir(parents=True, exist_ok=True)
    best, bad, history = -1.0, 0, []

    for epoch in range(cfg["epochs"]):
        model.train()
        run = 0.0
        for x, y, m in tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg['epochs']}"):
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x).float(), y, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()

        model.eval()
        logits, yv = predict_logits(model, val_df, cfg["img_size"], device, num_workers=cfg["num_workers"])
        aucs = per_class_auc(yv, logits)
        val_auc = mean_auc(aucs)
        history.append({"epoch": epoch + 1, "train_loss": run / len(train_loader), "val_mean_auc": val_auc, **{f"auc_{k}": v for k, v in aucs.items()}})
        print(history[-1])

        if val_auc > best:
            best, bad = val_auc, 0
            torch.save({"model": model.state_dict(), "arch": cfg["arch"], "img_size": cfg["img_size"], "diseases": DISEASES, "config": cfg}, out / "best.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("early stopping"); break

    json.dump(history, open(out / "history.json", "w"), indent=2)
    print(f"best val mean AUC = {best:.4f}  ->  {out/'best.pt'}")


if __name__ == "__main__":
    main()
