from scia.bench.synthetic import materialize_fixture
from scia.graph.snapshot import build_snapshot
from scia.parse.python_parser import parse_repository


def test_parse_synthetic_entities(tmp_path):
    repo = materialize_fixture(tmp_path / "repo")
    # parse working tree (child)
    parsed = parse_repository(repo)
    kinds = {e.kind for e in parsed.entities}
    assert "module" in kinds
    assert "function" in kinds
    assert "test" in kinds

    names = {e.name for e in parsed.entities}
    assert "authenticate" in names
    assert "login" in names
    assert "test_login_ok" in names

    edge_types = {e.edge_type for e in parsed.edges}
    assert "imports" in edge_types
    assert "tests" in edge_types or "defines" in edge_types


def test_parent_child_snapshots_differ(tmp_path):
    repo = materialize_fixture(tmp_path / "repo")
    import json

    meta = json.loads((repo / ".scia_fixture.json").read_text(encoding="utf-8"))
    parent = build_snapshot(repo, meta["parent_sha"], work_dir=tmp_path / "p")
    child = build_snapshot(repo, meta["child_sha"], work_dir=tmp_path / "c")
    assert parent.tree_hash != child.tree_hash
    assert len(parent.entities) > 0
    assert len(parent.edges) > 0
