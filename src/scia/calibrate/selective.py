"""Calibration and selective prediction / abstention (tabular eval)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import brier_score_loss


@dataclass
class CalibrationReport:
    brier: float
    ece: float
    n: int


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if not np.any(mask):
            continue
        acc = y_true[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def calibration_report(y_true: np.ndarray, probs: np.ndarray) -> CalibrationReport:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    if len(y_true) == 0 or y_true.min() == y_true.max():
        return CalibrationReport(brier=float("nan"), ece=float("nan"), n=len(y_true))
    return CalibrationReport(
        brier=float(brier_score_loss(y_true, probs)),
        ece=expected_calibration_error(y_true, probs),
        n=len(y_true),
    )


@dataclass
class ProbabilityCalibrator:
    """Calibrate an already-fitted classifier using validation probabilities."""

    estimator: object
    method: str = "isotonic"
    _iso: object | None = None
    _platt: object | None = None

    def fit(self, X_val, y_val):
        from sklearn.linear_model import LogisticRegression

        proba = self._raw_pos(X_val)
        y_val = np.asarray(y_val).astype(int)
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            self._iso = IsotonicRegression(out_of_bounds="clip")
            self._iso.fit(proba, y_val)
        else:
            lr = LogisticRegression(max_iter=1000)
            lr.fit(proba.reshape(-1, 1), y_val)
            self._platt = lr
        return self

    def _raw_pos(self, X) -> np.ndarray:
        proba = self.estimator.predict_proba(X)
        classes = list(self.estimator.classes_)
        if 1 in classes:
            return proba[:, classes.index(1)]
        return proba[:, -1]

    def predict_proba(self, X) -> np.ndarray:
        raw = self._raw_pos(X)
        if self._iso is not None:
            pos = self._iso.predict(raw)
        elif self._platt is not None:
            pos = self._platt.predict_proba(raw.reshape(-1, 1))[:, 1]
        else:
            pos = raw
        pos = np.clip(pos, 0.0, 1.0)
        return np.column_stack([1.0 - pos, pos])

    @property
    def classes_(self):
        return np.array([0, 1])


def fit_calibrator(estimator, X_val, y_val, *, method: str = "isotonic"):
    """Calibrate a fitted classifier on validation probabilities (sklearn>=1.6 safe)."""
    cal = ProbabilityCalibrator(estimator=estimator, method=method)
    cal.fit(X_val, y_val)
    return cal


@dataclass
class AbstentionResult:
    threshold: float
    coverage: float
    risk: float  # error rate among answered
    n_answered: int


def tune_abstention_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    target_coverage: float = 0.6,
) -> AbstentionResult:
    """
    Abstain when max(p, 1-p) is below threshold (low confidence).
    Tune threshold on validation to meet target coverage as closely as possible.
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    conf = np.maximum(probs, 1.0 - probs)
    best = AbstentionResult(threshold=0.5, coverage=1.0, risk=1.0, n_answered=len(y_true))
    for thr in np.linspace(0.5, 0.99, 50):
        mask = conf >= thr
        cov = float(mask.mean()) if len(mask) else 0.0
        if mask.sum() == 0:
            continue
        pred = (probs[mask] >= 0.5).astype(int)
        risk = float((pred != y_true[mask]).mean())
        # prefer coverage close to target, then lower risk
        score = abs(cov - target_coverage) + 0.01 * risk
        best_score = abs(best.coverage - target_coverage) + 0.01 * best.risk
        if score < best_score:
            best = AbstentionResult(
                threshold=float(thr),
                coverage=cov,
                risk=risk,
                n_answered=int(mask.sum()),
            )
    return best


def evaluate_abstention_at_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float,
) -> AbstentionResult:
    """Apply a frozen abstention threshold and report coverage/risk."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    conf = np.maximum(probs, 1.0 - probs)
    mask = conf >= threshold
    if mask.sum() == 0:
        return AbstentionResult(threshold=float(threshold), coverage=0.0, risk=float("nan"), n_answered=0)
    pred = (probs[mask] >= 0.5).astype(int)
    return AbstentionResult(
        threshold=float(threshold),
        coverage=float(mask.mean()),
        risk=float((pred != y_true[mask]).mean()),
        n_answered=int(mask.sum()),
    )


def risk_coverage_curve(y_true: np.ndarray, probs: np.ndarray, n_points: int = 20) -> list[dict]:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs).astype(float)
    conf = np.maximum(probs, 1.0 - probs)
    order = np.argsort(-conf)
    ys = y_true[order]
    ps = probs[order]
    out = []
    n = len(ys)
    for frac in np.linspace(0.1, 1.0, n_points):
        k = max(1, int(round(frac * n)))
        pred = (ps[:k] >= 0.5).astype(int)
        risk = float((pred != ys[:k]).mean())
        out.append({"coverage": k / n, "risk": risk})
    return out
