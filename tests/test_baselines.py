import json

from scia.bench.synthetic import build_synthetic
from scia.graph.snapshot import build_snapshot
from scia.models.baselines import run_baselines_b0_b4
from scia.schemas import TaskId


def test_baselines_b0_b4_on_synthetic(tmp_path):
    sample = build_synthetic(repo_dir=tmp_path / "repo", out_dir=tmp_path / "out")
    tables = build_snapshot(
        tmp_path / "repo",
        sample.parent_sha,
        work_dir=tmp_path / "snap",
    )
    results = run_baselines_b0_b4(
        sample,
        tables.entities,
        tables.edges,
        task=TaskId.T3_TEST_FAILURE,
        ks=[1, 3],
        seed=0,
    )
    names = [r.name for r in results]
    assert names == [
        "B0_random",
        "B1_frequency_degree",
        "B2_direct_deps",
        "B3_khop",
        "B4_cochange_or_path_proxy",
    ]
    # With one positive test linked structurally, k-hop should retrieve it at K=3
    b3 = next(r for r in results if r.name == "B3_khop")
    assert b3.n_pos == 1
    assert b3.recall_at_k[3] == 1.0

    out = tmp_path / "baseline_results.json"
    out.write_text(
        json.dumps(
            [
                {
                    "name": r.name,
                    "task": r.task,
                    "pr_auc": r.pr_auc,
                    "recall_at_k": r.recall_at_k,
                    "precision_at_k": r.precision_at_k,
                    "n_pos": r.n_pos,
                    "n_cand": r.n_cand,
                }
                for r in results
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    assert out.exists()
