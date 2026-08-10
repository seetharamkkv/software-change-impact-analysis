"""FastAPI smoke and security tests."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "synthetic_repo"


@pytest.fixture()
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("SCIA_ALLOW_ANONYMOUS", "1")
    monkeypatch.setenv("SCIA_REPO_ROOTS", os.pathsep.join([str(ROOT.resolve()), str(tmp_path.resolve())]))
    monkeypatch.delenv("SCIA_API_TOKEN", raising=False)
    monkeypatch.delenv("SCIA_MODEL_DIR", raising=False)
    from scia.serve import app as app_mod

    app_mod.DEFAULT_MODEL_DIR = None
    app_mod.DEFAULT_INDEX_ROOT = None
    return TestClient(app_mod.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_analyze_endpoint(client, tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    r = client.post(
        "/analyze",
        json={
            "repo_path": str(repo),
            "changed_paths": ["mod_a.py"],
            "tasks": ["T3", "T4"],
            "top_k": 5,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["index_generation"] >= 1
    assert "T3" in body["bundles"]
    assert body["bundles"]["T3"]["predictions"]


def test_analyze_ignores_client_model_dir_field(client, tmp_path: Path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".scia", ".scia_snapshots"))
    r = client.post(
        "/analyze",
        json={
            "repo_path": str(repo),
            "changed_paths": ["mod_a.py"],
            "model_dir": str(tmp_path / "evil"),
            "tasks": ["T3"],
            "top_k": 3,
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["model_name"] == "B5_heuristic"


def test_analyze_requires_auth_when_token_set(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("SCIA_API_TOKEN", "secret-token")
    monkeypatch.setenv("SCIA_ALLOW_ANONYMOUS", "0")
    monkeypatch.setenv("SCIA_REPO_ROOTS", str(tmp_path.resolve()))
    from scia.serve.app import _require_auth
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as denied:
        _require_auth(None)
    assert denied.value.status_code == 401

    _require_auth("Bearer secret-token")


def test_analyze_rejects_repo_outside_roots(client):
    outside = Path(tempfile.gettempdir()) / "scia_outside_repo_should_deny"
    outside.mkdir(parents=True, exist_ok=True)
    r = client.post(
        "/analyze",
        json={"repo_path": str(outside), "changed_paths": ["x.py"], "tasks": ["T3"]},
    )
    assert r.status_code == 403
