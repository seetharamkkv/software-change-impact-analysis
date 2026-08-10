#!/usr/bin/env python
"""Regenerate digests used in ref_docs/FAILURE_ANALYSIS.md case studies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from scia.schemas import Sample

ROOT = Path(__file__).resolve().parents[1]


def load_sample(corpus: str, sid: str) -> Sample | None:
    safe = sid.replace("/", "_").replace(":", "__")
    p = ROOT / f"data/scib/v0.1/{corpus}/samples" / f"{safe}.json"
    if not p.exists():
        print("missing", p)
        return None
    return Sample.model_validate_json(p.read_text(encoding="utf-8"))


def main() -> None:
    cases = [
        ("flask", "pallets/flask::0bc7356c::9532cba4", "inverted_reach"),
        ("flask", "pallets/flask::a4ea5df5::f139024b", "zero_structure_history"),
        ("flask", "pallets/flask::78b42b9a::3a35977d", "reach_inverted_no_cochange"),
        ("requests", "psf/requests::30222533::74ea7cf7", "flask_to_req_sparse"),
        ("requests", "psf/requests::2d551768::2a6f290b", "mutation_t3_heavy"),
    ]
    for corpus, sid, tag in cases:
        s = load_sample(corpus, sid)
        if not s:
            continue
        t2 = next(l for l in s.labels if l.task.value == "T2")
        t3 = next((l for l in s.labels if l.task.value == "T3"), None)
        print("=" * 60)
        print(tag, sid)
        print("changed_paths", s.changed_paths)
        print("T2 pos/neg", len(t2.positives), len(t2.negatives))
        if t3:
            print("T3 pos", len(t3.positives), "tier", t3.tier, "notes", (t3.notes or "")[:160])
        roots = Counter(x.split("::")[0].split("/")[0] for x in t2.positives[:80])
        print("T2 pos path roots", roots.most_common(8))

    req3 = pd.read_parquet(ROOT / "experiments/within_repo/datasets/requests_T3.parquet")
    print("\nT3 corr(reachable_k1,y)", float(req3["reachable_k1"].corr(req3["y"])))
    print("P(y=1|k1=1)", float(req3.loc[req3.reachable_k1 == 1, "y"].mean()))
    print("P(y=1|k1=0)", float(req3.loc[req3.reachable_k1 == 0, "y"].mean()))
    g = ROOT / "data/scib/v0.1/requests/gold_t3_summary.json"
    if g.exists():
        print("gold_t3_summary", json.loads(g.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
