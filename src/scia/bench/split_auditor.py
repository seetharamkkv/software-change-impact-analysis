"""Basic SCIB split leakage auditor (benchmark audit)."""

from __future__ import annotations

from dataclasses import dataclass

from scia.schemas import Sample


@dataclass
class AuditIssue:
    code: str
    message: str
    sample_id: str | None = None


def audit_samples(samples: list[Sample]) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    seen_ids: set[str] = set()
    for s in samples:
        if s.sample_id in seen_ids:
            issues.append(AuditIssue("duplicate_sample_id", "duplicate sample_id", s.sample_id))
        seen_ids.add(s.sample_id)
        if not s.parent_sha or not s.child_sha:
            issues.append(AuditIssue("missing_sha", "missing parent/child sha", s.sample_id))
        if s.parent_sha == s.child_sha:
            issues.append(AuditIssue("same_sha", "parent_sha == child_sha", s.sample_id))
        if s.feature_refs.history_cutoff_sha and s.feature_refs.history_cutoff_sha != s.parent_sha:
            issues.append(
                AuditIssue(
                    "cutoff_mismatch",
                    "history_cutoff_sha != parent_sha",
                    s.sample_id,
                )
            )
        # label leakage into feature_refs.extra
        forbidden = {"y_true", "labels", "t3_positive", "future_failing_tests"}
        extra_keys = set((s.feature_refs.extra or {}).keys())
        bad = extra_keys & forbidden
        if bad:
            issues.append(AuditIssue("feature_label_keys", f"forbidden keys {sorted(bad)}", s.sample_id))
    return issues
