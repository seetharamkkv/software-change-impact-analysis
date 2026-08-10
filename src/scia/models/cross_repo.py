"""Repo-disjoint train/eval for generalization claims (cross-repo)."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from scia.features.matrix import heuristic_b5_scores
from scia.models.tabular import fit_gbdt, fit_logreg
from scia.models.train_eval import evaluate_scores_by_sample


def align_feature_cols(train: pd.DataFrame, test: pd.DataFrame, preferred: list[str] | None = None) -> list[str]:
    if preferred:
        cols = [c for c in preferred if c in train.columns and c in test.columns]
    else:
        cols = sorted(set(train.columns) & set(test.columns))
        cols = [c for c in cols if c not in {"sample_id", "repo_id", "task", "candidate_id", "y", "timestamp_unix", "parent_sha"}]
    return cols


def run_cross_repo_transfer(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_cols: list[str],
    *,
    train_repo: str,
    test_repo: str,
    task: str = "T2",
) -> dict:
    """Train on all rows of train_repo frame; evaluate ranking metrics on test_repo."""
    cols = align_feature_cols(train_frame, test_frame, feature_cols)
    result = {
        "task": task,
        "train_repo": train_repo,
        "test_repo": test_repo,
        "n_train_rows": int(len(train_frame)),
        "n_test_rows": int(len(test_frame)),
        "n_train_samples": int(train_frame["sample_id"].nunique()) if len(train_frame) else 0,
        "n_test_samples": int(test_frame["sample_id"].nunique()) if len(test_frame) else 0,
        "n_train_pos": int(train_frame["y"].sum()) if len(train_frame) else 0,
        "n_test_pos": int(test_frame["y"].sum()) if len(test_frame) else 0,
        "feature_cols": cols,
        "metrics": [],
    }
    if train_frame.empty or test_frame.empty or train_frame["y"].nunique() < 2:
        result["error"] = "insufficient_data"
        return result

    X_train = train_frame[cols].to_numpy(dtype=float)
    y_train = train_frame["y"].to_numpy(dtype=int)

    # B5 on test (no train fit)
    result["metrics"].append(
        asdict(
            evaluate_scores_by_sample(
                test_frame,
                heuristic_b5_scores(test_frame),
                name="B5_heuristic",
                task=f"{train_repo}->{test_repo}:{task}",
                split="cross_repo",
            )
        )
    )

    models = [
        fit_logreg(X_train, y_train, cols),
        fit_gbdt(X_train, y_train, cols),
    ]
    X_test = test_frame[cols].to_numpy(dtype=float)
    for model in models:
        scores = model.predict_proba(X_test)
        result["metrics"].append(
            asdict(
                evaluate_scores_by_sample(
                    test_frame,
                    scores,
                    name=model.name,
                    task=f"{train_repo}->{test_repo}:{task}",
                    split="cross_repo",
                )
            )
        )
    return result
