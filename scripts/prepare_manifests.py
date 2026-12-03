"""Build unified manifests from the raw datasets.

Every manifest row: path, patient_id, source, Pneumonia, Tuberculosis, Pleural Effusion, Cardiomegaly
(1 = present, 0 = absent, NaN = label not provided by that dataset -> ignored in the loss).

python scripts/prepare_manifests.py --nih /data/nih --chexpert /data/CheXpert-v1.0-small \
    --shenzhen /data/shenzhen --montgomery /data/montgomery --tbx11k /data/TBX11K --vindr /data/vindr-cxr
Pass only the datasets you have.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.dedup import hash_paths, merge_duplicate_patients, overlap_with  # noqa: E402
from cxr.labels import DISEASES  # noqa: E402
from cxr.splits import patient_split  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg"}


def blank(n):
    return {d: [np.nan] * n for d in DISEASES}


def frame(paths, patients, source, labels):
    df = pd.DataFrame({"path": [str(p) for p in paths], "patient_id": [f"{source}:{p}" for p in patients], "source": source})
    for d in DISEASES:
        df[d] = labels.get(d, [np.nan] * len(df))
    return df


def nih(root, **_):
    root = Path(root)
    meta = pd.read_csv(root / "Data_Entry_2017.csv")
    index = {p.name: p for p in root.rglob("*.png")}
    meta = meta[meta["Image Index"].isin(index)]
    f = meta["Finding Labels"]
    lab = blank(len(meta))
    lab["Pneumonia"] = f.str.contains("Pneumonia").astype(float).tolist()
    lab["Pleural Effusion"] = f.str.contains("Effusion").astype(float).tolist()
    lab["Cardiomegaly"] = f.str.contains("Cardiomegaly").astype(float).tolist()
    return frame([index[n] for n in meta["Image Index"]], meta["Patient ID"].tolist(), "nih", lab)


def chexpert(root, uncertain="ignore", **_):
    root = Path(root)
    df = pd.read_csv(root / "train.csv")
    df = df[df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)

    def resolve(rel):
        rel = Path(rel)
        for cand in (root.parent / rel, root / Path(*rel.parts[1:])):
            if cand.exists():
                return cand
        return None

    paths = [resolve(p) for p in df["Path"]]
    keep = [p is not None for p in paths]
    df, paths = df[keep].reset_index(drop=True), [p for p in paths if p is not None]
    lab = {}
    for d in ("Pneumonia", "Pleural Effusion", "Cardiomegaly"):
        col = df[d].fillna(0.0)  # blank = not mentioned -> negative (standard CheXpert convention)
        col = col.replace(-1.0, {"ignore": np.nan, "one": 1.0, "zero": 0.0}[uncertain])
        lab[d] = col.tolist()
    lab["Tuberculosis"] = [np.nan] * len(df)
    pid = df["Path"].str.extract(r"patient(\d+)")[0].tolist()
    return frame(paths, pid, "chexpert", lab)


def _tb_pair(root, source, prefix):
    root = Path(root)
    files = sorted((root / "CXR_png").glob("*.png")) or sorted(root.rglob("*.png"))
    # only real radiographs named <id>_0.png / <id>_1.png (skips lung-mask folders etc.)
    files = [f for f in files if re.search(r"_[01]$", f.stem) and "mask" not in str(f).lower()]
    lab = blank(len(files))
    lab["Tuberculosis"] = [float(f.stem.endswith("_1")) for f in files]  # suffix _1 = TB, _0 = normal
    return frame(files, [f.stem.rsplit("_", 1)[0] for f in files], source, lab)


def shenzhen(root, **_):
    return _tb_pair(root, "shenzhen", "CHNCXR")


def montgomery(root, **_):
    return _tb_pair(root, "montgomery", "MCUCXR")


def tbx11k(root, **_):
    """imgs/{health,sick,tb}: tb -> TB=1; health and sick (other disease) -> TB=0.
    TBX11K has no patient IDs, so each image is its own 'patient' (possible leakage; see README)."""
    root = Path(root)
    rows = []
    for sub, val in (("health", 0.0), ("sick", 0.0), ("tb", 1.0)):
        for f in sorted((root / "imgs" / sub).glob("*")):
            if f.suffix.lower() in IMG_EXT:
                rows.append((f, val))
    lab = blank(len(rows))
    lab["Tuberculosis"] = [v for _, v in rows]
    return frame([f for f, _ in rows], [f.stem for f, _ in rows], "tbx11k", lab)


def vindr(root, **_):
    """External test set. Majority vote over radiologists in image_labels_test.csv."""
    root = Path(root)
    lab = pd.read_csv(root / "image_labels_test.csv")
    cols = {"Pneumonia": "Pneumonia", "Tuberculosis": "Tuberculosis", "Pleural Effusion": "Pleural effusion", "Cardiomegaly": "Cardiomegaly"}
    agg = lab.groupby("image_id")[list(cols.values())].mean().ge(0.5).astype(float)
    paths, keep = [], []
    for iid in agg.index:
        hit = next((p for ext in (".dicom", ".dcm", ".png", ".jpg") for p in [root / "test" / f"{iid}{ext}"] if p.exists()), None)
        keep.append(hit is not None)
        if hit:
            paths.append(hit)
    agg = agg[keep]
    out = frame(paths, agg.index.tolist(), "vindr", {d: agg[c].tolist() for d, c in cols.items()})
    out["split"] = "external"
    return out


BUILDERS = {"nih": nih, "chexpert": chexpert, "shenzhen": shenzhen, "montgomery": montgomery, "tbx11k": tbx11k}


def main():
    ap = argparse.ArgumentParser()
    for k in (*BUILDERS, "vindr"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--chexpert-uncertain", choices=["ignore", "one", "zero"], default="ignore")
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--calib-frac", type=float, default=0.1, help="held-out patients for temperature/threshold fitting")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-dedup", action="store_true", help="skip perceptual-hash duplicate merging (not recommended)")
    ap.add_argument("--dup-dist", type=int, default=6, help="max Hamming distance (of 256 bits) to call two images duplicates")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, fn in BUILDERS.items():
        root = getattr(args, name)
        if root:
            df = fn(root, uncertain=args.chexpert_uncertain)
            print(f"{name}: {len(df)} images, {df.patient_id.nunique()} patients")
            parts.append(df)
    from cxr.data import load_image  # lazy: needs torch/pydicom

    full = None
    internal_hashes = None
    if parts:
        full = pd.concat(parts, ignore_index=True)
        if not args.no_dedup:
            print("hashing internal images for duplicate detection ...")
            internal_hashes = hash_paths(full["path"], load_image)
            full, st = merge_duplicate_patients(full, internal_hashes, args.dup_dist)
            print("duplicate merge:", st)
        full = patient_split(full, args.val_frac, args.test_frac, args.calib_frac, args.seed)
        full.to_csv(out / "internal.csv", index=False)
        print(full.groupby(["source", "split"]).size().unstack(fill_value=0))
    if args.vindr:
        ext = vindr(args.vindr)
        if full is not None and not args.no_dedup:
            internal_hashes = internal_hashes or hash_paths(full["path"], load_image)
            hit = overlap_with(internal_hashes, hash_paths(ext["path"], load_image), args.dup_dist)
            print(f"vindr: removing {int(hit.sum())} images that near-duplicate a training-source image")
            ext = ext[~hit].reset_index(drop=True)
        ext.to_csv(out / "external_vindr.csv", index=False)
        print(f"vindr: {len(ext)} images -> {out/'external_vindr.csv'}")


if __name__ == "__main__":
    main()
