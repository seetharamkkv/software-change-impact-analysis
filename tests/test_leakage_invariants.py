"""Temporal / label leakage invariants — must fail the build if violated."""

from __future__ import annotations

import pytest

from scia.bench.synthetic import build_synthetic
from scia.features.temporal import (
    FORBIDDEN_FEATURE_KEYS,
    HistoryEvent,
    HistoryIndex,
    assert_feature_allowlist,
    assert_history_cutoff,
)
from scia.graph.snapshot import build_snapshot
from scia.schemas import Sample


def test_history_cutoff_rejects_future_events():
    history = HistoryIndex(
        events=[
            HistoryEvent(sha="aaa", timestamp=100, paths=["a.py"]),
            HistoryEvent(sha="bbb", timestamp=200, paths=["b.py"]),
        ]
    )
    ok = history.cutoff(max_timestamp=100)
    assert len(ok.events) == 1
    assert_history_cutoff(ok, max_timestamp=100)

    with pytest.raises(AssertionError, match="Temporal leakage"):
        assert_history_cutoff(history, max_timestamp=100)


def test_forbidden_label_keys_in_features():
    with pytest.raises(AssertionError, match="Label leakage"):
        assert_feature_allowlist({"degree", "y_true", "cochange"})

    assert_feature_allowlist({"degree", "cochange", "reachable_k"})
    # document the frozen forbidden set is non-empty
    assert "y_true" in FORBIDDEN_FEATURE_KEYS


def test_synthetic_sample_features_point_at_parent_snapshot(tmp_path):
    sample = build_synthetic(repo_dir=tmp_path / "repo", out_dir=tmp_path / "out")
    assert sample.feature_refs.history_cutoff_sha == sample.parent_sha
    assert sample.parent_sha in (sample.feature_refs.snapshot_dir or "") or sample.parent_sha[
        :12
    ] in (sample.feature_refs.snapshot_dir or "")

    # Rebuilding snapshot at parent must match stored tree hash
    parent = build_snapshot(
        tmp_path / "repo",
        sample.parent_sha,
        work_dir=tmp_path / "rebuild_parent",
    )
    assert parent.tree_hash == sample.feature_refs.extra["parent_tree_hash"]

    # Child snapshot must not equal parent when change landed
    child = build_snapshot(
        tmp_path / "repo",
        sample.child_sha,
        work_dir=tmp_path / "rebuild_child",
    )
    assert child.tree_hash != parent.tree_hash


def test_sample_json_does_not_embed_future_as_features(tmp_path):
    sample = build_synthetic(repo_dir=tmp_path / "repo", out_dir=tmp_path / "out")
    dumped = Sample.model_validate(sample.model_dump())
    # labels exist on the sample object (that's correct) but feature_refs.extra
    # must not contain label mirrors
    extra_keys = set(dumped.feature_refs.extra.keys())
    assert not (extra_keys & FORBIDDEN_FEATURE_KEYS)
