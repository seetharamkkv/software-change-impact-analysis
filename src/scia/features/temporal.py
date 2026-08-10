"""Temporal feature helpers with hard cutoff enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HistoryEvent:
    sha: str
    timestamp: int
    paths: list[str]


@dataclass
class HistoryIndex:
    """Commit history available for feature computation."""

    events: list[HistoryEvent] = field(default_factory=list)

    def cutoff(self, max_timestamp: int | None = None, max_sha: str | None = None) -> HistoryIndex:
        """Return a view containing only events at or before the cutoff."""
        events = self.events
        if max_timestamp is not None:
            events = [e for e in events if e.timestamp <= max_timestamp]
        if max_sha is not None:
            # Keep events up to and including max_sha (oldest to newest).
            # Missing SHA fails closed: empty history, never the full list.
            kept: list[HistoryEvent] = []
            found = False
            for e in events:
                kept.append(e)
                if e.sha == max_sha or e.sha.startswith(max_sha) or max_sha.startswith(e.sha):
                    found = True
                    break
            events = kept if found else []
        return HistoryIndex(events=events)

    def assert_no_future(self, max_timestamp: int) -> None:
        assert_history_cutoff(self, max_timestamp)


def assert_history_cutoff(history: HistoryIndex, max_timestamp: int) -> None:
    """Raise AssertionError if any event is strictly after max_timestamp."""
    future = [e for e in history.events if e.timestamp > max_timestamp]
    if future:
        shas = ", ".join(e.sha[:8] for e in future[:5])
        raise AssertionError(
            f"Temporal leakage: {len(future)} history events after T={max_timestamp} (e.g. {shas})"
        )


# Features that must never appear in model inputs
FORBIDDEN_FEATURE_KEYS = frozenset(
    {
        "label",
        "labels",
        "y_true",
        "positive",
        "t3_positive",
        "t4_positive",
        "future_failing_tests",
        "child_sha_label",
    }
)


def assert_feature_allowlist(feature_keys: set[str], allowlist: set[str] | None = None) -> None:
    bad = feature_keys & FORBIDDEN_FEATURE_KEYS
    if bad:
        raise AssertionError(f"Label leakage: forbidden feature keys present: {sorted(bad)}")
    if allowlist is not None:
        unknown = feature_keys - allowlist
        if unknown:
            raise AssertionError(f"Feature keys not in allowlist: {sorted(unknown)}")
