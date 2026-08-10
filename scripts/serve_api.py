#!/usr/bin/env python
"""Run SCIA FastAPI with uvicorn on localhost."""

from __future__ import annotations

import os
import secrets

import uvicorn

from scia.paths import project_root


def main() -> None:
    host = os.environ.get("SCIA_HOST", "127.0.0.1")
    port = int(os.environ.get("SCIA_PORT", "8080"))
    if "SCIA_REPO_ROOTS" not in os.environ:
        os.environ["SCIA_REPO_ROOTS"] = str(project_root())
    if not os.environ.get("SCIA_API_TOKEN"):
        if host in {"127.0.0.1", "localhost", "::1"}:
            os.environ["SCIA_ALLOW_ANONYMOUS"] = os.environ.get("SCIA_ALLOW_ANONYMOUS", "1")
            print("Local demo: SCIA_ALLOW_ANONYMOUS=1 (set SCIA_API_TOKEN for auth)")
        else:
            token = secrets.token_urlsafe(24)
            os.environ["SCIA_API_TOKEN"] = token
            print(f"SCIA_API_TOKEN={token}")
    uvicorn.run("scia.serve.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
