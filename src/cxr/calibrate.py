"""Fit temperature scaling + thresholds on the validation split.
python -m cxr.calibrate --checkpoint runs/densenet121/best.pt --manifest data/manifests/internal.csv"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import apply_calibration, fit_temperatures, fit_temperatures_and_biases, fit_thresholds, per_class_ece, sigmoid
from .labels import DISEASES
from .utils import get_device, load_checkpoint, predict_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="data/manifests/internal.csv")
    ap.add_argument("--split", default="calib", help="held-out calibration split (falls back to val if the manifest has no calib rows)")
    ap.add_argument("--with-bias", action="store_true", help="also fit a per-class intercept after the temperature")
    ap.add_argument("--margin", type=float, default=0.10, help="half-width of the 'uncertain' band around each threshold")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    model, ck = load_checkpoint(args.checkpoint, device)
    df = pd.read_csv(args.manifest)
    if args.split == "calib" and not (df.split == "calib").any():
        print("WARNING: no calib split in manifest, falling back to val (re-run prepare_manifests.py for a clean split)")
        args.split = "val"
    df = df[df.split == args.split]
    logits, y = predict_logits(model, df, ck["img_size"], device, num_workers=args.workers)

    T = fit_temperatures(logits, y)
    B = np.zeros(len(DISEASES))
    if args.with_bias:
        T, B = fit_temperatures_and_biases(logits, y)
    p_raw, p_cal = sigmoid(logits), apply_calibration(logits, T, B)
    thr = fit_thresholds(p_cal, y)
    ece_before, ece_after = per_class_ece(p_raw, y, DISEASES), per_class_ece(p_cal, y, DISEASES)

    out = Path(args.checkpoint).with_name("calibration.json")
    json.dump({
        "diseases": DISEASES,
        "temperatures": dict(zip(DISEASES, T.tolist())),
        "biases": dict(zip(DISEASES, B.tolist())),
        "fit_split": args.split,
        "thresholds": dict(zip(DISEASES, thr.tolist())),
        "uncertain_margin": args.margin,
        "ece_before": ece_before, "ece_after": ece_after,
    }, open(out, "w"), indent=2)
    print("temperatures", dict(zip(DISEASES, np.round(T, 3))))
    print("ECE before", ece_before, "\nECE after ", ece_after, f"\nsaved -> {out}")

    fig, axes = plt.subplots(1, len(DISEASES), figsize=(4 * len(DISEASES), 3.6))
    for i, (ax, d) in enumerate(zip(axes, DISEASES)):
        m = ~np.isnan(y[:, i])
        for p, lab in ((p_raw, "raw"), (p_cal, "calibrated")):
            if m.sum() == 0:
                continue
            bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p[m, i], bins) - 1, 0, 9)
            xs = [p[m, i][idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ys = [y[m, i][idx == b].mean() for b in range(10) if (idx == b).sum() >= 5]
            ax.plot(xs, ys, marker="o", label=lab)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_title(d); ax.set_xlabel("predicted"); ax.set_ylabel("observed")
    axes[0].legend(); plt.tight_layout()
    plt.savefig(out.with_name("reliability.png"), dpi=140)


if __name__ == "__main__":
    main()
