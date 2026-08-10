"""Incremental indexer equivalence and dirty-path detection."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from scia.index.incremental import RepoIndexer

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "synthetic_repo"


def test_cold_then_incremental_matches_full_rebuild(tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    # drop nested index if any
    for p in repo.rglob(".scia"):
        if p.is_dir():
            shutil.rmtree(p)

    idx_a = tmp_path / "idx_a"
    indexer = RepoIndexer(repo, index_dir=idx_a, max_history_commits=20)
    cold = indexer.cold_index()
    assert cold.store.meta.generation == 1
    assert cold.store.meta.n_entities > 0

    target = repo / "mod_a.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# bump\n", encoding="utf-8")
    inc = indexer.incremental_update(["mod_a.py"])
    assert inc.mode == "incremental"
    assert inc.store.meta.generation == 2
    assert "mod_a.py" in inc.changed_paths

    # Full rebuild in separate index dir
    idx_b = tmp_path / "idx_b"
    cold2 = RepoIndexer(repo, index_dir=idx_b, max_history_commits=20).cold_index()

    e1 = set(inc.store.entities["entity_id"])
    e2 = set(cold2.store.entities["entity_id"])
    assert e1 == e2

    def edge_set(df: pd.DataFrame) -> set[tuple]:
        if df.empty:
            return set()
        return set(zip(df["src_id"], df["dst_id"], df["edge_type"], strict=False))

    assert edge_set(inc.store.edges) == edge_set(cold2.store.edges)


def test_detect_changed_paths(tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    indexer = RepoIndexer(repo, index_dir=tmp_path / "idx", max_history_commits=10)
    indexer.cold_index()
    assert indexer.detect_changed_paths() == []
    (repo / "mod_b.py").write_text(
        (repo / "mod_b.py").read_text(encoding="utf-8") + "\n#x\n", encoding="utf-8"
    )
    assert "mod_b.py" in indexer.detect_changed_paths()
