#!/usr/bin/env python
"""Generate a 25-sample audit pack for the requests SCIB slice."""

from __future__ import annotations

import json
from pathlib import Path

from scia.schemas import Sample, TaskId

ROOT = Path(__file__).resolve().parents[1]
SLICE = ROOT / "data" / "scib" / "v0.1" / "requests"
OUT = ROOT / "data" / "scib" / "v0.1" / "audit" / "requests_audit_v0.1.md"


def main() -> None:
    files = sorted((SLICE / "samples").glob("*.json"))[:25]
    if not files:
        raise SystemExit("No samples to audit")

    lines = [
        "# Requests SCIB audit pack (v0.1)",
        "",
        "**Label policy reminder:** T3/T4 in this slice are **bronze static proxies**, "
        "not observed test failures. Audit for schema/plausibility and proxy quality; "
        "do not treat accept rates as gold behavioral ground truth.",
        "",
        "| # | sample_id | changed_files | T1+# | T2+# | T3+# (proxy) | T4+# (proxy) | T3 plausible? | Notes | Decision |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    rows_json = []
    for i, path in enumerate(files, 1):
        s = Sample.model_validate_json(path.read_text(encoding="utf-8"))
        counts = {l.task.value: len(l.positives) for l in s.labels}
        changed = ", ".join(s.changed_paths[:3])
        if len(s.changed_paths) > 3:
            changed += f" (+{len(s.changed_paths) - 3})"
        lines.append(
            f"| {i} | `{s.sample_id}` | {len(s.changed_paths)} ({changed}) | "
            f"{counts.get('T1', 0)} | {counts.get('T2', 0)} | {counts.get('T3', 0)} | "
            f"{counts.get('T4', 0)} |  |  | pending |"
        )
        rows_json.append(
            {
                "sample_id": s.sample_id,
                "child_sha": s.child_sha,
                "changed_paths": s.changed_paths,
                "counts": counts,
                "t3_tier": s.metadata.get("t3_tier"),
                "decision": "pending",
            }
        )

    lines.extend(
        [
            "",
            "## Automated sanity notes",
            "",
            f"- Samples in pack: {len(files)}",
            f"- Manifest: `data/scib/v0.1/requests/manifest.json`",
            "- Fill Decision with `accept` / `reject` / `ambiguous` after review.",
            "- Real-repo exit for *behavioral* claims still requires gold/silver T3.",
            "",
        ]
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT.with_suffix(".json")).write_text(json.dumps(rows_json, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
