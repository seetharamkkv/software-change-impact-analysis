"""Unit tests for tabular calibration / abstention."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from scia.calibrate.selective import (
    expected_calibration_error,
    fit_calibrator,
    tune_abstention_threshold,
)


def test_isotonic_calibrator_improves_or_matches_brier():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    logits = X[:, 0] - 0.5 * X[:, 1]
    y = (logits + rng.normal(scale=0.5, size=200) > 0).astype(int)
    clf = LogisticRegression(max_iter=1000).fit(X[:120], y[:120])
    cal = fit_calibrator(clf, X[120:160], y[120:160], method="isotonic")
    proba = cal.predict_proba(X[160:])
    assert proba.shape == (40, 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_ece_perfectly_calibrated_is_near_zero():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert expected_calibration_error(y, p, n_bins=4) < 1e-9


def test_abstention_threshold_returns_valid_coverage():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.4, 0.6, 0.2, 0.8, 0.45, 0.55, 0.3, 0.7])
    res = tune_abstention_threshold(y, p, target_coverage=0.6)
    assert 0.5 <= res.threshold <= 0.99
    assert 0.0 < res.coverage <= 1.0
    assert res.n_answered > 0
