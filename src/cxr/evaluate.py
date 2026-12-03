"""Evaluate a checkpoint on internal test or an external set and report the generalization gap.

python -m cxr.evaluate --checkpoint runs/densenet121/best.pt --split test --tag internal_test
python -m cxr.evaluate --checkpoint runs/densenet121/best.pt --manifest data/manifests/external_vindr.csv \
       --split external --tag external_vindr --reference reports/densenet121_internal_test.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import apply_calibration, decide, per_class_ece, sigmoid
from .labels import DISEASES
from .metrics import bootstrap_ci, mean_auc, per_class_auc
from .utils import get_device, load_checkpoint, predict_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="data/manifests/internal.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="internal_test")
    ap.add_argument("--reference", help="internal-test report JSON used to compute the AUC drop")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    model, ck = load_checkpoint(args.checkpoint, device)
    df = pd.read_csv(args.manifest)
    df = df[df.split == args.split].reset_index(drop=True)
    logits, y = predict_logits(model, df, ck["img_size"], device, num_workers=args.workers)

    aucs = per_class_auc(y, logits)
    report = {"arch": ck["arch"], "split": args.split, "n": len(df), "auc": aucs, "mean_auc": mean_auc(aucs),
              "auc_ci95": bootstrap_ci(y, logits), "n_pos": {d: int(np.nansum(y[:, i] == 1)) for i, d in enumerate(DISEASES)}}

    if df["source"].nunique() > 1:
        report["auc_by_source"] = {s: per_class_auc(y[(df.source == s).values], logits[(df.source == s).values])
                                   for s in df.source.unique()}

    calib_path = Path(args.checkpoint).with_name("calibration.json")
    if calib_path.exists():
        cal = json.load(open(calib_path))
        T = np.array([cal["temperatures"][d] for d in DISEASES]); thr = np.array([cal["thresholds"][d] for d in DISEASES])
        B = np.array([cal.get("biases", {}).get(d, 0.0) for d in DISEASES])
        probs = apply_calibration(logits, T, B)
        report["ece_raw"] = per_class_ece(sigmoid(logits), y, DISEASES)
        report["ece_calibrated"] = per_class_ece(probs, y, DISEASES)
        # selective prediction: how many cases get flagged and does accuracy improve on the rest?
        sel = {}
        for i, d in enumerate(DISEASES):
            m = ~np.isnan(y[:, i])
            if m.sum() == 0:
                continue
            status = np.array([decide(p, thr[i], cal["uncertain_margin"]) for p in probs[m, i]])
            correct = ((probs[m, i] >= thr[i]).astype(int) == y[m, i])
            keep = status != "uncertain"
            sel[d] = {"flagged_fraction": float(1 - keep.mean()), "accuracy_all": float(correct.mean()),
                      "accuracy_confident": float(correct[keep].mean()) if keep.any() else None}
        report["selective_prediction"] = sel

    if args.reference:
        ref = json.load(open(args.reference))
        common = [d for d in DISEASES if not np.isnan(ref["auc"].get(d, np.nan)) and not np.isnan(aucs[d])]
        drop = {d: ref["auc"][d] - aucs[d] for d in common}
        r_mean = float(np.mean([ref["auc"][d] for d in common])); e_mean = float(np.mean([aucs[d] for d in common]))
        report["generalization_gap"] = {
            "classes_compared": common, "per_class_drop": drop,
            "internal_mean_auc": r_mean, "external_mean_auc": e_mean,
            "mean_drop_points": r_mean - e_mean, "mean_drop_relative_pct": 100 * (r_mean - e_mean) / r_mean,
        }

    Path(args.out_dir).mkdir(exist_ok=True)
    out = Path(args.out_dir) / f"{ck['arch']}_{args.tag}.json"
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("auc", "mean_auc")}, indent=2), f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
