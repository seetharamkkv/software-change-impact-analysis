"""Production-seed filters for sample admission (seed hygiene)."""

from __future__ import annotations

from pathlib import Path

from scia.schemas import Sample


NON_PROD_PREFIXES = (
    "docs/",
    "doc/",
    "examples/",
    "example/",
    "benchmarks/",
    "bench/",
    "scripts/",
    "tools/",
    "ci/",
    ".github/",
)


def path_is_production_py(path: str) -> bool:
    p = path.replace("\\", "/")
    if not p.endswith(".py"):
        return False
    if p.startswith("tests/") or "/tests/" in p:
        return False
    if Path(p).name.startswith("test_"):
        return False
    if p in {"setup.py", "conftest.py"}:
        return False
    if any(p.startswith(pref) for pref in NON_PROD_PREFIXES):
        return False
    return True


def sample_has_production_seed(sample: Sample) -> bool:
    """True if at least one changed path looks like production code."""
    return any(path_is_production_py(p) for p in sample.changed_paths)


def classify_sample_seeds(sample: Sample) -> str:
    paths = [p.replace("\\", "/") for p in sample.changed_paths if p.endswith(".py")]
    if not paths:
        return "no_py"
    prod = [p for p in paths if path_is_production_py(p)]
    if prod:
        return "has_production"
    if all(p.startswith("docs/") or p.startswith("doc/") for p in paths):
        return "docs_only"
    if all("example" in p or p.startswith("examples/") for p in paths):
        return "examples_only"
    if all(p.startswith("tests/") or "/tests/" in p or Path(p).name.startswith("test_") for p in paths):
        return "tests_only"
    return "non_production"
