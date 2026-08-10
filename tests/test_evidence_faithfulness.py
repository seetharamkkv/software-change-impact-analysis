"""E5 faithfulness: retrieved evidence matches matrix rows; no sentinel inventing."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from scia.evidence.assemble import assemble_bundle, validate_evidence_bundle
from scia.evidence.faithfulness import audit_bundle_against_frame
from scia.features.inference import build_online_matrix
from scia.index.incremental import RepoIndexer
from scia.schemas import EvidenceItem, TaskId
from scia.serve.scoring import default_scorer

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "synthetic_repo"


def test_no_sentinel_recency_in_retrieved():
    row = pd.Series(
        {
            "candidate_id": "c1",
            "min_hops": -1,
            "reachable_k3": 0,
            "cochange_count": 2.0,
            "cochange_cond": 0.5,
            "cochange_recency_days": 3650.0,
            "tests_edge_to_seed": 0,
            "n_tests_edges": 0,
            "is_test": 0,
            "same_path": 0,
            "cand_in_changed_paths": 0,
            "seed_overlap_name": 0,
        }
    )
    from scia.evidence.assemble import _retrieved_items

    items = _retrieved_items(row)
    hist = [i for i in items if i.type == "historical_cochange"]
    assert len(hist) == 1
    assert "recency_days" not in hist[0].detail
    assert hist[0].detail.get("recency_known") is False


def test_audit_pass_on_fixture(tmp_path: Path):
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
    assert validate_evidence_bundle(bundle)["ok"]
    audit = audit_bundle_against_frame(bundle, matrix.frame, task="T3")
    assert audit.n_fail == 0
    assert audit.pass_rate == 1.0
