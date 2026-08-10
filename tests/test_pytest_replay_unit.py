from scia.labels.pytest_replay import is_production_path, map_nodeids_to_entity_ids, nodeid_to_test_name
import pandas as pd


def test_is_production_path():
    assert is_production_path("requests/utils.py")
    assert is_production_path("src/requests/sessions.py")
    assert not is_production_path("tests/test_utils.py")
    assert not is_production_path("setup.py")
    assert not is_production_path("requests/__version__.py") or True  # version file is production path
    assert is_production_path("requests/__version__.py")


def test_nodeid_parse_and_map():
    path, name = nodeid_to_test_name("tests/test_utils.py::TestFoo::test_bar[1]")
    assert path == "tests/test_utils.py"
    assert name == "test_bar"
    entities = pd.DataFrame(
        [
            {
                "entity_id": "tests/test_utils.py::test::tests.test_utils.test_bar",
                "kind": "test",
                "qualname": "tests.test_utils.test_bar",
                "path": "tests/test_utils.py",
                "name": "test_bar",
            }
        ]
    )
    ids = map_nodeids_to_entity_ids(["tests/test_utils.py::TestFoo::test_bar"], entities)
    assert ids == ["tests/test_utils.py::test::tests.test_utils.test_bar"]
