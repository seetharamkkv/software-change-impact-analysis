from pathlib import Path

import pandas as pd

from scia.bench.synthetic import build_synthetic
from scia.features.matrix import FEATURE_ALLOWLIST, build_sample_matrix
from scia.features.temporal import assert_feature_allowlist
from scia.models.train_eval import temporal_split_frame
from scia.schemas import TaskId


def test_feature_matrix_synthetic(tmp_path):
    sample = build_synthetic(repo_dir=tmp_path / "repo", out_dir=tmp_path / "out")
    entities = pd.read_parquet(sample.feature_refs.entity_table)
    edges = pd.read_parquet(sample.feature_refs.edge_table)
    matrix = build_sample_matrix(sample, entities, edges, history=[], task=TaskId.T3_TEST_FAILURE)
    assert len(matrix.frame) >= 2
    assert "y" in matrix.frame.columns
    assert set(matrix.feature_cols) <= FEATURE_ALLOWLIST
    assert_feature_allowlist(set(matrix.feature_cols), set(FEATURE_ALLOWLIST))
    assert matrix.frame["y"].sum() == 1


def test_temporal_split_by_sample():
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "timestamp_unix": [1, 1, 2, 2, 3, 3, 4, 4],
            "y": [0, 1, 0, 1, 0, 1, 0, 1],
            "reachable_k3": [1] * 8,
        }
    )
    splits = temporal_split_frame(frame, train_frac=0.5, val_frac=0.25)
    assert set(splits["train"]["sample_id"]).isdisjoint(set(splits["test"]["sample_id"]))
