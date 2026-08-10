"""T3 / T4 labeling helpers."""

from __future__ import annotations

from scia.schemas import LabelSet, LabelTier, TaskId


def label_t3_from_known_failures(
    candidates: list[str],
    failing_ids: list[str],
    tier: LabelTier = LabelTier.GOLD,
    notes: str | None = None,
) -> LabelSet:
    failing = set(failing_ids)
    cand = set(candidates)
    positives = sorted(failing & cand)
    negatives = sorted(cand - failing)
    return LabelSet(
        task=TaskId.T3_TEST_FAILURE,
        positives=positives,
        negatives=negatives,
        tier=tier,
        notes=notes,
    )
