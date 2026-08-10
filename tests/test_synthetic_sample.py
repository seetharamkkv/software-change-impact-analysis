from scia.bench.synthetic import build_synthetic
from scia.schemas import SCHEMA_VERSION, Sample, TaskId


def test_build_synthetic_sample_schema_and_t3(tmp_path):
    repo = tmp_path / "synthetic_repo"
    out = tmp_path / "out"
    sample = build_synthetic(repo_dir=repo, out_dir=out, recreate_repo=True)

    # Round-trip schema
    loaded = Sample.model_validate_json((out / "sample.json").read_text(encoding="utf-8"))
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.repo_id == "synthetic/fixture"
    assert loaded.changed_paths == ["mod_a.py"]

    t3 = next(label for label in loaded.labels if label.task == TaskId.T3_TEST_FAILURE)
    assert len(t3.positives) == 1
    assert len(t3.negatives) >= 1
    assert any("test_login_ok" in p for p in t3.positives)
    assert any("test_always_passes" in n for n in t3.negatives)
    assert t3.tier.value == "gold"

    # Parent and child tree hashes must differ (code changed)
    assert loaded.feature_refs.extra["parent_tree_hash"] != loaded.feature_refs.extra["child_tree_hash"]
