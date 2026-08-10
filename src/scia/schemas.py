"""SCIB sample and evidence schemas (schema freeze)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


SCHEMA_VERSION = "scib-sample-v0.1"


class TaskId(str, Enum):
    T1_STRUCTURAL = "T1"
    T2_COCHANGE = "T2"
    T3_TEST_FAILURE = "T3"
    T4_COMPONENT_IMPACT = "T4"


class LabelTier(str, Enum):
    GOLD = "gold"
    SILVER = "silver"
    BRONZE = "bronze"


class EntityRef(BaseModel):
    entity_id: str
    kind: str  # module | class | function | method | test | file
    qualname: str
    path: str


class LabelSet(BaseModel):
    """Binary labels keyed by candidate entity_id for each task present."""

    task: TaskId
    positives: list[str] = Field(default_factory=list)
    negatives: list[str] = Field(default_factory=list)
    tier: LabelTier = LabelTier.GOLD
    notes: str | None = None


class SplitTags(BaseModel):
    temporal_fold: str | None = None
    repo_fold: str | None = None
    language: str = "python"


class FeatureRefs(BaseModel):
    """Content-addressed or path refs to features available at T only."""

    snapshot_dir: str | None = None
    entity_table: str | None = None
    edge_table: str | None = None
    history_cutoff_sha: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Sample(BaseModel):
    """One SCIB sample: (R_T, Δ, candidates, labels)."""

    sample_id: str
    repo_id: str
    parent_sha: str
    child_sha: str
    timestamp_unix: int | None = None
    changed_entities: list[EntityRef]
    changed_paths: list[str] = Field(default_factory=list)
    candidates: list[EntityRef]
    labels: list[LabelSet]
    feature_refs: FeatureRefs = Field(default_factory=FeatureRefs)
    split_tags: SplitTags = Field(default_factory=SplitTags)
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    type: str
    weight: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    source: str = "retrieved"  # retrieved | model_derived


class CandidatePrediction(BaseModel):
    candidate_id: str
    task: TaskId
    p_hat: float
    uncertainty: float | None = None
    abstain: bool = False
    evidence: list[EvidenceItem] = Field(default_factory=list)


class EvidenceBundle(BaseModel):
    sample_id: str | None = None
    predictions: list[CandidatePrediction] = Field(default_factory=list)
