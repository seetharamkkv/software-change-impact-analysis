"""Cross-repo transfer helper smoke test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scia.models.cross_repo import align_feature_cols, run_cross_repo_transfer


def _fake_frame(repo: str, n_samples: int = 4, n_cands: int = 20) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(abs(hash(repo)) % (2**31))
    for s in range(n_samples):
        for c in range(n_cands):
            y = int(rng.random() < 0.2)
            rows.append(
                {
                    "sample_id": f"{repo}-s{s}",
                    "repo_id": repo,
                    "task": "T2",
                    "candidate_id": f"c{c}",
                    "y": y,
                    "timestamp_unix": 1000 + s,
                    "parent_sha": "abc",
                    "reachable_k3": float(rng.random()),
                    "cochange_cond": float(rng.random()),
                    "same_path": float(rng.random() < 0.1),
                    "tests_edge_to_seed": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_cross_repo_transfer_runs():
    a = _fake_frame("repo_a")
    b = _fake_frame("repo_b")
    cols = align_feature_cols(a, b)
    assert "cochange_cond" in cols
    out = run_cross_repo_transfer(a, b, cols, train_repo="a", test_repo="b", task="T2")
    assert "error" not in out
    names = {m["name"] for m in out["metrics"]}
    assert "B5_heuristic" in names
    assert "B6_logreg" in names
    assert "B7_gbdt" in names
