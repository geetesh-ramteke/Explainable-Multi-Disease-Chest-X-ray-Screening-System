"""Temperature scaling, ECE, decision thresholds and the 'uncertain' rule."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_curve


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _nll(logits, y, T):
    p = np.clip(sigmoid(logits / T), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperatures(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One temperature per class, fit on a held-out set. y has NaN for unknown labels."""
    temps = np.ones(logits.shape[1])
    for c in range(logits.shape[1]):
        m = ~np.isnan(y[:, c])
        if m.sum() < 20 or len(np.unique(y[m, c])) < 2:
            continue
        res = minimize_scalar(lambda lt: _nll(logits[m, c], y[m, c], np.exp(lt)), bounds=(-2, 2), method="bounded")
        temps[c] = float(np.exp(res.x))
    return temps


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error for one binary task."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(probs[m].mean() - y[m].mean())
    return float(total)


def per_class_ece(probs, y, names):
    out = {}
    for i, n in enumerate(names):
        m = ~np.isnan(y[:, i])
        out[n] = ece(probs[m, i], y[m, i]) if m.sum() else float("nan")
    return out


def fit_thresholds(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Youden-J operating point per class."""
    thr = np.full(probs.shape[1], 0.5)
    for c in range(probs.shape[1]):
        m = ~np.isnan(y[:, c])
        if m.sum() == 0 or len(np.unique(y[m, c])) < 2:
            continue
        fpr, tpr, t = roc_curve(y[m, c], probs[m, c])
        thr[c] = float(np.clip(t[np.argmax(tpr - fpr)], 0.01, 0.99))
    return thr


def decide(p: float, thr: float, margin: float) -> str:
    """'uncertain' when the calibrated probability sits within `margin` of the decision threshold."""
    if abs(p - thr) < margin:
        return "uncertain"
    return "positive" if p >= thr else "negative"


def apply_calibration(logits, T, b=None):
    """p = sigmoid(logit / T + b). b defaults to 0 (pure temperature scaling)."""
    z = logits / T
    if b is not None:
        z = z + b
    return sigmoid(z)


def fit_temperatures_and_biases(logits: np.ndarray, y: np.ndarray):
    """Joint per-class fit of p = sigmoid(logit/T + b) (Platt-style). Use when pos_weight has pushed the
    logits upward: a lone temperature only rescales and cannot remove that prior shift."""
    from scipy.optimize import minimize

    temps, biases = np.ones(logits.shape[1]), np.zeros(logits.shape[1])
    for c in range(logits.shape[1]):
        m = ~np.isnan(y[:, c])
        if m.sum() < 20 or len(np.unique(y[m, c])) < 2:
            continue
        z, t = logits[m, c], y[m, c]

        def nll(w):
            p = np.clip(sigmoid(z / np.exp(w[0]) + w[1]), 1e-7, 1 - 1e-7)
            return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))

        res = minimize(nll, x0=[0.0, 0.0], method="Nelder-Mead")
        temps[c], biases[c] = float(np.exp(np.clip(res.x[0], -2, 2))), float(np.clip(res.x[1], -5, 5))
    return temps, biases
