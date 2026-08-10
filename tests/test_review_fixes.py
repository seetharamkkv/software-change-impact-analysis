"""Regression tests for the critical/high review fixes."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scia.history.cochange_index import CommitRecord, cutoff_index
from scia.features.temporal import HistoryEvent, HistoryIndex
from scia.parse.python_parser import parse_python_file
from scia.serve.pipeline import AnalyzeError, analyze_repo
from scia.serve.scoring import Scorer
from scia.schemas import TaskId

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "synthetic_repo"


def test_cutoff_index_fails_closed_when_sha_missing():
    records = [
        CommitRecord(sha="aaa", timestamp=100, paths=["a.py"]),
        CommitRecord(sha="bbb", timestamp=200, paths=["b.py"]),
        CommitRecord(sha="ccc", timestamp=300, paths=["c.py"]),
    ]
    cut = cutoff_index(records, max_timestamp=300, max_sha="missing")
    assert cut == []


def test_history_index_cutoff_fails_closed_when_sha_missing():
    history = HistoryIndex(
        events=[
            HistoryEvent(sha="aaa", timestamp=100, paths=["a.py"]),
            HistoryEvent(sha="bbb", timestamp=200, paths=["b.py"]),
        ]
    )
    ok = history.cutoff(max_sha="aaa")
    assert [e.sha for e in ok.events] == ["aaa"]
    miss = history.cutoff(max_sha="zzz")
    assert miss.events == []


def test_cutoff_index_keeps_prefix_when_sha_found():
    records = [
        CommitRecord(sha="aaa", timestamp=100, paths=["a.py"]),
        CommitRecord(sha="bbb", timestamp=200, paths=["b.py"]),
        CommitRecord(sha="ccc", timestamp=300, paths=["c.py"]),
    ]
    cut = cutoff_index(records, max_sha="bbb")
    assert [r.sha for r in cut] == ["aaa", "bbb"]


def test_parser_promotes_class_test_methods(tmp_path: Path):
    src = tmp_path / "tests" / "test_cls.py"
    src.parent.mkdir(parents=True)
    src.write_text(
        "class TestThing:\n    def test_ok(self):\n        assert True\n",
        encoding="utf-8",
    )
    parsed = parse_python_file(src, repo_root=tmp_path)
    kinds = {e.name: e.kind for e in parsed.entities}
    assert kinds.get("test_ok") == "test"


def test_scorer_fails_closed_on_missing_columns():
    scorer = Scorer(
        name="loaded",
        feature_cols=["a", "b"],
        estimator=_FakeEst(),
    )
    frame = pd.DataFrame({"a": [0.1, 0.2]})
    with pytest.raises(ValueError, match="missing feature columns"):
        scorer.score(frame)


def test_analyze_repo_rejects_empty_changed_paths(tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    with pytest.raises(AnalyzeError, match="no changed_paths"):
        analyze_repo(
            repo,
            changed_paths=[],
            index_dir=tmp_path / "idx",
            tasks=[TaskId.T3_TEST_FAILURE],
        )


class _FakeEst:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])
