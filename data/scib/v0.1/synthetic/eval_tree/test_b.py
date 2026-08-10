"""Behavioral tests for mod_b."""

from mod_b import login

def test_login_ok():
    assert login("alice") == "ok"

def test_always_passes():
    """Control test: must not fail after the authenticate break."""
    assert True
