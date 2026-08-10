"""Score candidates with frozen tabular path (heuristic B5 or loaded estimator)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scia.features.matrix import heuristic_b5_scores


@dataclass
class Scorer:
    name: str
    feature_cols: list[str]
    estimator: object | None = None

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.asarray([], dtype=float)
        if self.estimator is None:
            return heuristic_b5_scores(frame)
        missing = [c for c in self.feature_cols if c not in frame.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        X = frame.loc[:, self.feature_cols].to_numpy(dtype=float)
        proba = self.estimator.predict_proba(X)
        classes = list(self.estimator.classes_)
        if 1 in classes:
            return proba[:, classes.index(1)]
        return proba[:, -1]


def default_scorer() -> Scorer:
    return Scorer(name="B5_heuristic", feature_cols=[], estimator=None)


def load_scorer(model_dir: Path | None, *, required: bool = False) -> Scorer:
    """Load joblib model + feature_cols.json if present; else B5 heuristic."""
    if model_dir is None:
        return default_scorer()
    model_dir = Path(model_dir)
    meta_path = model_dir / "model_meta.json"
    model_path = model_dir / "model.joblib"
    if not meta_path.exists() or not model_path.exists():
        if required:
            raise FileNotFoundError(f"model artifacts missing under {model_dir}")
        return default_scorer()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    est = joblib.load(model_path)
    return Scorer(
        name=str(meta.get("name", "loaded")),
        feature_cols=list(meta.get("feature_cols", [])),
        estimator=est,
    )


def export_scorer(estimator, feature_cols: list[str], out_dir: Path, *, name: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, out_dir / "model.joblib")
    (out_dir / "model_meta.json").write_text(
        json.dumps({"name": name, "feature_cols": feature_cols}, indent=2),
        encoding="utf-8",
    )
