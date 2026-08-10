from scia.bench.split_auditor import audit_samples
from scia.schemas import EntityRef, FeatureRefs, Sample


def test_split_auditor_catches_cutoff_mismatch():
    s = Sample(
        sample_id="r::aaaa::bbbb",
        repo_id="r",
        parent_sha="aaaa",
        child_sha="bbbb",
        changed_entities=[],
        candidates=[EntityRef(entity_id="x", kind="function", qualname="x", path="a.py")],
        labels=[],
        feature_refs=FeatureRefs(history_cutoff_sha="cccc"),
    )
    issues = audit_samples([s])
    assert any(i.code == "cutoff_mismatch" for i in issues)
