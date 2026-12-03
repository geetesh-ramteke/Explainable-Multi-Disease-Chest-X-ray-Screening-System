"""Dataset bias probe: label prevalence per source + can trivial image statistics predict the source?
High source-predictability from low-level statistics = shortcut risk that can inflate internal AUC
and explain external drops.   python -m cxr.bias --manifest data/manifests/internal.csv --external data/manifests/external_vindr.csv"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from .data import load_image
from .labels import DISEASES


def image_stats(path):
    img = load_image(path)
    w, h = img.size
    img.thumbnail((256, 256))
    a = np.asarray(img, dtype=np.float32) / 255.0
    p = np.percentile(a, [1, 5, 25, 50, 75, 95, 99])
    return [a.mean(), a.std(), *p, w, h, w / h, a[:16].mean(), a[-16:].mean(), a[:, :16].mean(), a[:, -16:].mean()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/internal.csv")
    ap.add_argument("--external")
    ap.add_argument("--n-per-source", type=int, default=300)
    ap.add_argument("--out", default="reports/dataset_bias.json")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    if args.external:
        df = pd.concat([df, pd.read_csv(args.external)], ignore_index=True)

    prevalence = df.groupby("source")[DISEASES].agg(lambda s: float((s == 1).sum() / max(s.notna().sum(), 1)))
    labeled = df.groupby("source")[DISEASES].agg(lambda s: int(s.notna().sum()))
    print("prevalence among labeled images:\n", prevalence.round(3), "\nlabeled counts:\n", labeled)

    sample = pd.concat([g.sample(min(len(g), args.n_per_source), random_state=0) for _, g in df.groupby("source")])
    X = np.array([image_stats(p) for p in sample["path"]])
    y = sample["source"].values
    acc = cross_val_score(RandomForestClassifier(200, random_state=0, n_jobs=-1), X, y, cv=5).mean()
    chance = pd.Series(y).value_counts(normalize=True).max()
    print(f"source predicted from trivial image statistics: acc={acc:.3f} (majority baseline {chance:.3f})")

    Path(args.out).parent.mkdir(exist_ok=True)
    json.dump({"prevalence": prevalence.to_dict(), "labeled_counts": labeled.to_dict(),
               "source_probe_accuracy": float(acc), "majority_baseline": float(chance)}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
