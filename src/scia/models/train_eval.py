"""Temporal train/eval loop and ranking metrics for within-repo tabular eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scia.calibrate.selective import (
    AbstentionResult,
    calibration_report,
    evaluate_abstention_at_threshold,
    fit_calibrator,
    risk_coverage_curve,
    tune_abstention_threshold,
)
from scia.features.matrix import heuristic_b5_scores
from scia.models.tabular import FittedModel, fit_gbdt, fit_logreg, fit_mlp


@dataclass
class RankingMetrics:
    name: str
    task: str
    split: str
    n_samples: int
    mean_pr_auc: float | None
    mean_recall_at_3: float | None
    mean_recall_at_10: float | None
    mean_precision_at_3: float | None


def temporal_split_frame(
    frame: pd.DataFrame,
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> dict[str, pd.DataFrame]:
    """Split by sample timestamp (sample-level), not row-level."""
    if frame.empty:
        return {"train": frame, "val": frame, "test": frame}
    sample_ts = (
        frame.groupby("sample_id", sort=False)["timestamp_unix"].first().sort_values()
    )
    ids = list(sample_ts.index)
    n = len(ids)
    if n < 3:
        # too small: put all in train, empty val/test copies for API stability
        return {
            "train": frame,
            "val": frame.iloc[0:0].copy(),
            "test": frame.iloc[0:0].copy(),
        }
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train : n_train + n_val])
    test_ids = set(ids[n_train + n_val :])
    return {
        "train": frame[frame["sample_id"].isin(train_ids)].copy(),
        "val": frame[frame["sample_id"].isin(val_ids)].copy(),
        "test": frame[frame["sample_id"].isin(test_ids)].copy(),
    }


def _sample_ranking_metrics(y: np.ndarray, scores: np.ndarray, ks: list[int]) -> dict:
    n_pos = int(y.sum())
    n = len(y)
    pr = None
    if n_pos > 0 and n_pos < n:
        pr = float(average_precision_score(y, scores))
    elif n_pos == n and n > 0:
        pr = 1.0
    order = np.argsort(-scores)
    out = {"pr_auc": pr}
    for k in ks:
        top = order[: min(k, n)]
        hit = int(y[top].sum())
        out[f"p_at_{k}"] = hit / min(k, n) if n else 0.0
        out[f"r_at_{k}"] = hit / n_pos if n_pos else 0.0
    return out


def evaluate_scores_by_sample(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    name: str,
    task: str,
    split: str,
    ks: list[int] | None = None,
) -> RankingMetrics:
    ks = ks or [3, 10]
    prs, r3, r10, p3 = [], [], [], []
    n_samples = 0
    # Assume scores aligned to frame row order
    frame = frame.reset_index(drop=True)
    scores = np.asarray(scores)
    for _, grp in frame.groupby("sample_id", sort=False):
        y = grp["y"].to_numpy()
        s = scores[grp.index.to_numpy()]
        if y.sum() == 0:
            continue
        m = _sample_ranking_metrics(y, s, ks)
        n_samples += 1
        if m["pr_auc"] is not None:
            prs.append(m["pr_auc"])
        r3.append(m.get("r_at_3", 0.0))
        r10.append(m.get("r_at_10", 0.0))
        p3.append(m.get("p_at_3", 0.0))
    return RankingMetrics(
        name=name,
        task=task,
        split=split,
        n_samples=n_samples,
        mean_pr_auc=float(np.mean(prs)) if prs else None,
        mean_recall_at_3=float(np.mean(r3)) if r3 else None,
        mean_recall_at_10=float(np.mean(r10)) if r10 else None,
        mean_precision_at_3=float(np.mean(p3)) if p3 else None,
    )


def _xy(frame: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = frame[feature_cols].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=int)
    # HistGradientBoosting / LogReg need both classes in train
    return X, y


def run_tabular_suite(
    frame: pd.DataFrame,
    feature_cols: list[str],
    *,
    task: str,
    fit_mlp_model: bool = False,
) -> dict:
    """Train B5/B6/B7/(B8) with temporal split; calibrate GBDT; report metrics."""
    splits = temporal_split_frame(frame)
    train, val, test = splits["train"], splits["val"], splits["test"]
    results = {
        "task": task,
        "n_rows": int(len(frame)),
        "n_train_samples": int(train["sample_id"].nunique()) if len(train) else 0,
        "n_val_samples": int(val["sample_id"].nunique()) if len(val) else 0,
        "n_test_samples": int(test["sample_id"].nunique()) if len(test) else 0,
        "feature_cols": feature_cols,
        "metrics": [],
        "calibration": {},
        "abstention": {},
        "risk_coverage": [],
    }
    if train.empty or train["y"].nunique() < 2:
        # Tiny corpora (e.g. single synthetic sample): report heuristic ranking only.
        if not frame.empty and frame["y"].nunique() >= 1:
            scores = heuristic_b5_scores(frame)
            results["metrics"].append(
                asdict(
                    evaluate_scores_by_sample(
                        frame, scores, name="B5_heuristic", task=task, split="all"
                    )
                )
            )
            results["note"] = "insufficient_samples_for_temporal_ml"
        else:
            results["error"] = "insufficient_train_labels"
        return results

    # B5 heuristic (no fit)
    for split_name, df in splits.items():
        if df.empty:
            continue
        scores = heuristic_b5_scores(df)
        results["metrics"].append(
            asdict(
                evaluate_scores_by_sample(
                    df, scores, name="B5_heuristic", task=task, split=split_name
                )
            )
        )

    X_train, y_train = _xy(train, feature_cols)
    models: list[FittedModel] = [
        fit_logreg(X_train, y_train, feature_cols),
        fit_gbdt(X_train, y_train, feature_cols),
    ]
    if fit_mlp_model:
        models.append(fit_mlp(X_train, y_train, feature_cols))

    fitted: dict[str, FittedModel] = {m.name: m for m in models}

    # Calibrate GBDT on val if available
    gbdt = fitted["B7_gbdt"]
    calibrated = None
    if not val.empty and val["y"].nunique() == 2:
        X_val, y_val = _xy(val, feature_cols)
        try:
            calibrated = fit_calibrator(gbdt.estimator, X_val, y_val, method="isotonic")
        except Exception as exc:  # noqa: BLE001
            results["calibration"]["error"] = repr(exc)

    for name, model in fitted.items():
        for split_name, df in splits.items():
            if df.empty:
                continue
            X, y = _xy(df, feature_cols)
            if name == "B7_gbdt" and calibrated is not None:
                classes = list(calibrated.classes_)
                proba = calibrated.predict_proba(X)
                scores = proba[:, classes.index(1)] if 1 in classes else proba[:, -1]
                model_name = "B7_gbdt_calibrated" if split_name != "train" else name
            else:
                scores = model.predict_proba(X)
                model_name = name
            results["metrics"].append(
                asdict(
                    evaluate_scores_by_sample(
                        df, scores, name=model_name, task=task, split=split_name
                    )
                )
            )

    # Calibration report on test (val fallback). Abstention threshold tuned on val only.
    report_df = test if not test.empty else val
    if not report_df.empty and calibrated is not None:
        X_r, y_r = _xy(report_df, feature_cols)
        classes = list(calibrated.classes_)
        proba_r = calibrated.predict_proba(X_r)
        scores_r = proba_r[:, classes.index(1)] if 1 in classes else proba_r[:, -1]
        raw_r = gbdt.predict_proba(X_r)
        results["calibration"] = {
            "raw": asdict(calibration_report(y_r, raw_r)),
            "calibrated": asdict(calibration_report(y_r, scores_r)),
        }
        results["risk_coverage"] = risk_coverage_curve(y_r, scores_r)

    if not val.empty and calibrated is not None and val["y"].nunique() == 2:
        X_v, y_v = _xy(val, feature_cols)
        classes = list(calibrated.classes_)
        proba_v = calibrated.predict_proba(X_v)
        scores_v = proba_v[:, classes.index(1)] if 1 in classes else proba_v[:, -1]
        abst: AbstentionResult = tune_abstention_threshold(y_v, scores_v, target_coverage=0.6)
        results["abstention"] = asdict(abst)
        results["abstention"]["tuned_on"] = "val"
        if not test.empty:
            X_t, y_t = _xy(test, feature_cols)
            proba_t = calibrated.predict_proba(X_t)
            scores_t = proba_t[:, classes.index(1)] if 1 in classes else proba_t[:, -1]
            results["abstention_test"] = asdict(
                evaluate_abstention_at_threshold(y_t, scores_t, threshold=abst.threshold)
            )
    return results
