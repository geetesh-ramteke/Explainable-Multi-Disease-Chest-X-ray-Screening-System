import numpy as np
from sklearn.metrics import roc_auc_score

from .labels import DISEASES


def _auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def per_class_auc(y: np.ndarray, score: np.ndarray, names=DISEASES) -> dict:
    """y has NaN where the label is unknown; those entries are skipped."""
    out = {}
    for i, n in enumerate(names):
        m = ~np.isnan(y[:, i])
        out[n] = _auc(y[m, i], score[m, i]) if m.sum() else float("nan")
    return out


def mean_auc(aucs: dict) -> float:
    v = [a for a in aucs.values() if not np.isnan(a)]
    return float(np.mean(v)) if v else float("nan")


def bootstrap_ci(y, score, names=DISEASES, n_boot=200, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for i, n in enumerate(names):
        m = np.where(~np.isnan(y[:, i]))[0]
        vals = []
        for _ in range(n_boot):
            idx = rng.choice(m, size=len(m), replace=True) if len(m) else []
            if len(idx):
                a = _auc(y[idx, i], score[idx, i])
                if not np.isnan(a):
                    vals.append(a)
        out[n] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2
    return out
