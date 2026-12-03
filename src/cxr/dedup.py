"""Cross-source near-duplicate detection (perceptual dHash, pure numpy/PIL).

Patient IDs only exist inside each dataset, so the same radiograph appearing in two sources (or twice in
TBX11K, which has no patient IDs) would leak across splits. We hash every image, find near-duplicates and
merge their patient IDs into one group so GroupShuffleSplit keeps them on the same side.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image


def dhash(img: Image.Image, size: int = 16) -> int:
    """size*size-bit difference hash (default 256 bits) of a PIL image."""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def hash_paths(paths, loader=None, size: int = 16) -> list:
    loader = loader or (lambda p: Image.open(p))
    return [dhash(loader(p), size) for p in paths]


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_pairs(hashes, max_dist: int = 6, nbits: int = 256, max_bucket: int = 400):
    """Yield index pairs with Hamming distance <= max_dist.
    Pigeonhole: split the hash into max_dist+1 chunks; any such pair shares >=1 identical chunk."""
    k = max_dist + 1
    bounds = np.linspace(0, nbits, k + 1).astype(int)
    seen = set()
    for c in range(k):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        mask = (1 << (hi - lo)) - 1
        buckets = defaultdict(list)
        for i, h in enumerate(hashes):
            buckets[(h >> lo) & mask].append(i)
        for idxs in buckets.values():
            if len(idxs) < 2 or len(idxs) > max_bucket:  # degenerate chunk (e.g. blank border) -> skip
                continue
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[b]
                    if (i, j) not in seen and hamming(hashes[i], hashes[j]) <= max_dist:
                        seen.add((i, j))
                        yield i, j


def merge_duplicate_patients(df: pd.DataFrame, hashes, max_dist: int = 6, nbits: int = 256):
    """Return (df, stats). Patients that own near-duplicate images get one shared patient_id."""
    df = df.reset_index(drop=True).copy()
    df["orig_patient_id"] = df["patient_id"]
    pid_index = {p: i for i, p in enumerate(df["patient_id"].unique())}
    uf = _UF(len(pid_index))
    pids = df["patient_id"].map(pid_index).to_numpy()
    src = df["source"].to_numpy()
    n_pairs = n_cross = 0
    for i, j in near_duplicate_pairs(hashes, max_dist, nbits):
        n_pairs += 1
        n_cross += int(src[i] != src[j])
        uf.union(int(pids[i]), int(pids[j]))
    inv = {i: p for p, i in pid_index.items()}
    df["patient_id"] = [inv[uf.find(int(p))] for p in pids]
    stats = {"duplicate_pairs": n_pairs, "cross_source_pairs": n_cross,
             "patients_before": len(pid_index), "patients_after": int(df["patient_id"].nunique())}
    return df, stats


def overlap_with(reference_hashes, query_hashes, max_dist: int = 6, nbits: int = 256) -> np.ndarray:
    """Boolean mask over query_hashes: True if the image has a near-duplicate in reference_hashes."""
    allh = list(reference_hashes) + list(query_hashes)
    n_ref = len(reference_hashes)
    hit = np.zeros(len(query_hashes), dtype=bool)
    for i, j in near_duplicate_pairs(allh, max_dist, nbits):
        if i < n_ref <= j:
            hit[j - n_ref] = True
        elif j < n_ref <= i:
            hit[i - n_ref] = True
    return hit
