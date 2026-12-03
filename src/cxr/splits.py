"""Patient-level splitting. Pure pandas/sklearn (no torch) so it is easy to test.

Four disjoint splits, all grouped by patient_id:
  train - fit the weights          val  - early stopping / model selection
  calib - temperature + thresholds test - final internal numbers
Keeping `calib` separate from `val` stops the calibration from being tuned on data that already
chose the checkpoint.
"""
from itertools import combinations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SPLITS = ("train", "val", "calib", "test")


def assert_no_leakage(df: pd.DataFrame) -> None:
    sets = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in SPLITS if (df["split"] == s).any()}
    for a, b in combinations(sets, 2):
        overlap = sets[a] & sets[b]
        if overlap:
            raise AssertionError(f"{len(overlap)} patients appear in both {a} and {b}")


def _carve(df: pd.DataFrame, frac: float, seed: int):
    """Return (rest_index, carved_index) holding out ~frac of the patients of df."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    rest, part = next(gss.split(df, groups=df["patient_id"].astype(str).values))
    return df.index[rest], df.index[part]


def patient_split(df: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.1,
                  calib_frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Split by patient_id so that no patient appears in more than one split.
    Fractions are of the whole dataset (approximately, since patients are the unit)."""
    df = df.reset_index(drop=True).copy()
    df["split"] = "train"

    rest, test_idx = _carve(df, test_frac, seed)
    df.loc[test_idx, "split"] = "test"
    for name, frac in (("calib", calib_frac), ("val", val_frac)):
        if frac <= 0:
            continue
        pool = df.loc[rest]
        rest_idx, part_idx = _carve(pool, frac / (len(pool) / len(df)), seed)
        df.loc[part_idx, "split"] = name
        rest = rest_idx
    assert_no_leakage(df)
    return df
