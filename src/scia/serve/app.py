"""FastAPI inference API for SCIA."""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from scia.paths import project_root
from scia.schemas import TaskId
from scia.serve.pipeline import AnalyzeError, analyze_repo
from scia.serve.scoring import load_scorer

LOG = logging.getLogger("scia.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title="SCIA", version="0.1.0", description="Software Change Impact Analysis API")

DEFAULT_MODEL_DIR = os.environ.get("SCIA_MODEL_DIR")
DEFAULT_INDEX_ROOT = os.environ.get("SCIA_INDEX_ROOT")


class AnalyzeRequest(BaseModel):
    repo_path: str = Field(..., description="Path to a git repo (absolute or project-relative)")
    changed_paths: list[str] | None = Field(
        default=None, description="Changed .py paths relative to repo root; git dirty if omitted"
    )
    tasks: list[str] = Field(default_factory=lambda: ["T3", "T4"])
    top_k: int = 20
    k_hop: int = 2


class AnalyzeResponse(BaseModel):
    repo_path: str
    index_generation: int
    changed_paths: list[str]
    seed_ids: list[str]
    frontier_size: int
    model_name: str
    tasks: dict[str, Any]
    elapsed_s: float
    bundles: dict[str, Any]


def _api_token() -> str | None:
    tok = os.environ.get("SCIA_API_TOKEN")
    return tok.strip() if tok else None


def _allow_anonymous() -> bool:
    return os.environ.get("SCIA_ALLOW_ANONYMOUS", "").strip() in {"1", "true", "yes"}


def _repo_roots() -> list[Path]:
    raw = os.environ.get("SCIA_REPO_ROOTS", "").strip()
    if raw:
        return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    # Default: project root only (data/fixtures, data/repos, etc.)
    return [project_root()]


def _require_auth(authorization: str | None) -> None:
    token = _api_token()
    if token is None:
        if _allow_anonymous():
            return
        raise HTTPException(
            status_code=401,
            detail="Set SCIA_API_TOKEN (or SCIA_ALLOW_ANONYMOUS=1 for local demos)",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    got = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(got, token):
        raise HTTPException(status_code=401, detail="Invalid token")


def _resolve_allowed_repo(repo_path: str) -> Path:
    raw = Path(repo_path).expanduser()
    if not raw.is_absolute():
        candidates = [project_root() / raw, Path.cwd() / raw]
    else:
        candidates = [raw]
    resolved = None
    for c in candidates:
        try:
            if c.exists():
                resolved = c.resolve()
                break
        except OSError:
            continue
    if resolved is None:
        raise HTTPException(status_code=400, detail="repo_path does not exist")
    if not resolved.is_dir():
        raise HTTPException(status_code=400, detail="repo_path must be a directory")
    roots = _repo_roots()
    for root in roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise HTTPException(status_code=403, detail="repo_path outside SCIA_REPO_ROOTS")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "scia"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    req: AnalyzeRequest,
    authorization: str | None = Header(default=None),
) -> AnalyzeResponse:
    _require_auth(authorization)
    repo = _resolve_allowed_repo(req.repo_path)
    task_enums = []
    for t in req.tasks:
        try:
            task_enums.append(TaskId(t))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown task: {t}") from exc

    # Model and index dirs are server-controlled only (never from the client).
    model_dir = DEFAULT_MODEL_DIR
    index_dir = None
    if DEFAULT_INDEX_ROOT:
        # Stable key from resolved path to avoid repo.name collisions.
        index_key = hashlib.sha256(str(repo).encode("utf-8")).hexdigest()[:16]
        index_dir = str(Path(DEFAULT_INDEX_ROOT) / index_key)

    try:
        scorer = load_scorer(Path(model_dir) if model_dir else None, required=bool(model_dir))
        result = analyze_repo(
            repo,
            changed_paths=req.changed_paths,
            index_dir=Path(index_dir) if index_dir else None,
            model_dir=Path(model_dir) if model_dir else None,
            tasks=task_enums,
            top_k=req.top_k,
            k_hop=req.k_hop,
            scorer=scorer,
        )
    except AnalyzeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:  # noqa: BLE001
        LOG.exception("analyze failed")
        raise HTTPException(status_code=500, detail="analyze failed") from None

    payload = result.to_jsonable()
    return AnalyzeResponse(**payload)


def create_app() -> FastAPI:
    return app
