"""Evidence assembly + online analyze pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path

from scia.evidence.assemble import assemble_bundle, validate_evidence_bundle
from scia.features.inference import build_online_matrix
from scia.index.incremental import RepoIndexer
from scia.schemas import TaskId
from scia.serve.pipeline import analyze_repo
from scia.serve.scoring import default_scorer

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "synthetic_repo"


def test_evidence_on_every_prediction(tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    indexer = RepoIndexer(repo, index_dir=tmp_path / "idx", max_history_commits=10)
    store = indexer.cold_index().store
    seeds = store.entities[store.entities["path"] == "mod_a.py"]["entity_id"].tolist()
    tests = store.entities[store.entities["kind"] == "test"]["entity_id"].tolist()
    matrix = build_online_matrix(
        repo_id="synthetic",
        parent_sha="HEAD",
        timestamp_unix=1,
        changed_entity_ids=seeds,
        changed_paths=["mod_a.py"],
        candidate_ids=tests,
        entities=store.entities,
        edges=store.edges,
        history=indexer.history(),
        task=TaskId.T3_TEST_FAILURE,
    )
    scores = default_scorer().score(matrix.frame)
    bundle = assemble_bundle(matrix.frame, scores, task=TaskId.T3_TEST_FAILURE, top_k=10)
    assert len(bundle.predictions) >= 1
    for p in bundle.predictions:
        assert p.evidence, "every ranked item needs evidence"
        assert 0.0 <= p.p_hat <= 1.0
    assert validate_evidence_bundle(bundle)["ok"]


def test_analyze_repo_smoke(tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    result = analyze_repo(
        repo,
        changed_paths=["mod_a.py"],
        index_dir=tmp_path / "idx",
        tasks=[TaskId.T3_TEST_FAILURE, TaskId.T4_COMPONENT_IMPACT],
        top_k=5,
    )
    assert result.index_generation >= 1
    assert "T3" in result.bundles
    assert "T4" in result.bundles
    assert result.bundles["T3"].predictions
