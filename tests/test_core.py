import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cxr.calibration import apply_calibration, decide, ece, fit_temperatures, fit_temperatures_and_biases, sigmoid
from cxr.dedup import dhash, hamming, merge_duplicate_patients, near_duplicate_pairs, overlap_with
from cxr.metrics import bootstrap_ci, per_class_auc
from cxr.splits import assert_no_leakage, patient_split


def make_df(n_patients=200, per_patient=3, seed=0):
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(n_patients), per_patient)
    return pd.DataFrame({"patient_id": [f"s:{p}" for p in pid], "path": [f"{i}.png" for i in range(len(pid))],
                         "source": "s", "Pneumonia": rng.integers(0, 2, len(pid)).astype(float)})


def test_patient_split_has_no_leakage():
    df = patient_split(make_df())
    assert set(df.split) == {"train", "val", "calib", "test"}
    assert_no_leakage(df)
    frac = df.split.value_counts(normalize=True)
    assert 0.05 < frac["test"] < 0.15 and 0.05 < frac["calib"] < 0.15 and 0.05 < frac["val"] < 0.15


def test_leakage_detector_fires():
    df = patient_split(make_df())
    df.loc[df.split == "test", "patient_id"] = df.loc[df.split == "train", "patient_id"].iloc[0]
    with pytest.raises(AssertionError):
        assert_no_leakage(df)


def test_calib_overlap_detected():
    df = patient_split(make_df())
    df.loc[df.split == "calib", "patient_id"] = df.loc[df.split == "val", "patient_id"].iloc[0]
    with pytest.raises(AssertionError):
        assert_no_leakage(df)


def _img(seed, noise=0.0):
    rng = np.random.default_rng(seed)
    base = np.kron(rng.random((8, 8)), np.ones((32, 32)))  # 256x256 blocky pattern
    base = base + noise * rng.random(base.shape)
    return Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))


def test_dhash_near_duplicates_close_and_different_far():
    a, a2, b = _img(1), _img(1, noise=0.02), _img(2)
    assert hamming(dhash(a), dhash(a2)) <= 6
    assert hamming(dhash(a), dhash(b)) > 40


def test_duplicates_across_sources_end_up_in_same_split():
    imgs = [_img(1), _img(1, 0.02), _img(2), _img(3), _img(4), _img(5)]
    df = pd.DataFrame({"path": [f"{i}" for i in range(6)], "source": ["nih", "chexpert", "nih", "nih", "chexpert", "chexpert"],
                       "patient_id": ["nih:1", "chexpert:9", "nih:2", "nih:3", "chexpert:4", "chexpert:5"]})
    hashes = [dhash(i) for i in imgs]
    out, st = merge_duplicate_patients(df, hashes, max_dist=6)
    assert out.patient_id[0] == out.patient_id[1]
    assert st["cross_source_pairs"] == 1 and st["patients_after"] == st["patients_before"] - 1
    assert out.patient_id.nunique() == 5


def test_overlap_with_flags_external_duplicates():
    ref = [dhash(_img(1)), dhash(_img(2))]
    qry = [dhash(_img(2, 0.02)), dhash(_img(9))]
    assert overlap_with(ref, qry, max_dist=6).tolist() == [True, False]


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, 5000)
    y = (rng.random(5000) < sigmoid(z)).astype(float)
    logits = (z * 4)[:, None]  # overconfident by 4x
    T = fit_temperatures(logits, y[:, None])
    assert 3 < T[0] < 5
    assert ece(sigmoid(logits[:, 0] / T[0]), y) < ece(sigmoid(logits[:, 0]), y)


def test_bias_term_corrects_prior_shift():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, 8000)
    y = (rng.random(8000) < sigmoid(z)).astype(float)
    logits = (z + 1.5)[:, None]  # model over-predicts positives (like pos_weight does)
    T = fit_temperatures(logits, y[:, None])
    T2, B = fit_temperatures_and_biases(logits, y[:, None])
    e_T = ece(apply_calibration(logits, T)[:, 0], y)
    e_TB = ece(apply_calibration(logits, T2, B)[:, 0], y)
    assert B[0] < -0.5 and e_TB < e_T and e_TB < 0.03


def test_decide_flags_uncertain_band():
    assert decide(0.52, 0.5, 0.1) == "uncertain"
    assert decide(0.9, 0.5, 0.1) == "positive"
    assert decide(0.1, 0.5, 0.1) == "negative"


def test_auc_ignores_unknown_labels():
    y = np.array([[1, np.nan], [0, np.nan], [1, 1], [0, 0]], dtype=float)
    s = np.array([[.9, .5], [.1, .5], [.8, .9], [.2, .1]])
    a = per_class_auc(y, s, names=["a", "b"])
    assert a["a"] == 1.0 and a["b"] == 1.0


def test_bootstrap_ci_brackets_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (400, 1)).astype(float)
    s = y + rng.normal(0, 1, y.shape)
    lo, hi = bootstrap_ci(y, s, names=["a"])["a"]
    auc = per_class_auc(y, s, names=["a"])["a"]
    assert lo <= auc <= hi and hi - lo < 0.15


def test_masked_loss_ignores_masked_entries():
    torch = pytest.importorskip("torch")
    from cxr.losses import MaskedBCE

    loss = MaskedBCE()
    logits = torch.tensor([[5.0, -5.0]]); y = torch.tensor([[0.0, 0.0]])
    assert loss(logits, y, torch.tensor([[0.0, 1.0]])) < 0.01   # only the confident-correct entry counts
    assert loss(logits, y, torch.tensor([[1.0, 0.0]])) > 4.0     # only the confident-wrong entry counts
    assert loss(logits, y, torch.tensor([[0.0, 0.0]])) == 0.0


def test_pos_weight_uses_only_known_labels():
    torch = pytest.importorskip("torch")
    from cxr.labels import DISEASES
    from cxr.losses import compute_pos_weight

    df = pd.DataFrame({d: [np.nan] * 10 for d in DISEASES})
    df["Pneumonia"] = [1, 0, 0, 0, 0, 0, 0, 0, np.nan, np.nan]
    w = compute_pos_weight(df)
    assert abs(float(w[0]) - 7.0) < 1e-6 and float(w[1]) == 1.0
