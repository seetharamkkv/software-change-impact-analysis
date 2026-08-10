"""Tabular tabular ranking models: LogReg, HistGradientBoosting, optional MLP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FittedModel:
    name: str
    estimator: object
    feature_cols: list[str]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = self.estimator.predict_proba(X)
        # positive class column
        classes = list(self.estimator.classes_)
        if 1 in classes:
            return proba[:, classes.index(1)]
        return proba[:, -1]


def fit_logreg(X: np.ndarray, y: np.ndarray, feature_cols: list[str]) -> FittedModel:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    return FittedModel(name="B6_logreg", estimator=pipe, feature_cols=feature_cols)


def fit_gbdt(X: np.ndarray, y: np.ndarray, feature_cols: list[str]) -> FittedModel:
    kwargs = dict(max_depth=6, learning_rate=0.08, max_iter=200, random_state=0)
    try:
        clf = HistGradientBoostingClassifier(**kwargs, class_weight="balanced")
    except TypeError:
        clf = HistGradientBoostingClassifier(**kwargs)
    clf.fit(X, y)
    return FittedModel(name="B7_gbdt", estimator=clf, feature_cols=feature_cols)


def fit_mlp(X: np.ndarray, y: np.ndarray, feature_cols: list[str]) -> FittedModel:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=200,
                    random_state=0,
                    early_stopping=True,
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    return FittedModel(name="B8_mlp", estimator=pipe, feature_cols=feature_cols)
