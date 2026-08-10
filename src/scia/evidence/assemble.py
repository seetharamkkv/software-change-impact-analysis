"""Assemble structured evidence JSON from retrieved facts + model weights."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scia.schemas import CandidatePrediction, EvidenceBundle, EvidenceItem, TaskId

# Heuristic attribution weights for B5-style fusion (model_derived)
_ATTR = {
    "reachable_k1": 0.20,
    "reachable_k2": 0.15,
    "reachable_k3": 0.10,
    "min_hops": 0.10,
    "cochange_count": 0.15,
    "cochange_cond": 0.20,
    "tests_edge_to_seed": 0.15,
    "same_path": 0.10,
    "n_tests_edges": 0.05,
}


ABSTAIN_LOW_CONF = "low_confidence"
ABSTAIN_SPARSE_EVIDENCE = "sparse_evidence"
ABSTAIN_COLD_START = "cold_start_history"


def _retrieved_items(row: pd.Series) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    hops = row.get("min_hops", -1)
    if hops is not None and float(hops) >= 0 and float(hops) < 99:
        items.append(
            EvidenceItem(
                type="structural_path",
                weight=None,
                detail={"hops": int(hops), "reachable_k3": bool(row.get("reachable_k3", 0))},
                source="retrieved",
            )
        )
    if float(row.get("cochange_count", 0) or 0) > 0 or float(row.get("cochange_cond", 0) or 0) > 0:
        # Do not present the 3650-day sentinel as a retrieved "last co-change" fact.
        detail: dict[str, Any] = {
            "count": float(row.get("cochange_count", 0)),
            "cond": float(row.get("cochange_cond", 0)),
        }
        rec = float(row.get("cochange_recency_days", 3650))
        if rec < 3650:
            detail["recency_days"] = rec
        else:
            detail["recency_known"] = False
        items.append(
            EvidenceItem(
                type="historical_cochange",
                weight=None,
                detail=detail,
                source="retrieved",
            )
        )
    if float(row.get("tests_edge_to_seed", 0) or 0) > 0 or float(row.get("is_test", 0) or 0) > 0:
        items.append(
            EvidenceItem(
                type="test_link",
                weight=None,
                detail={
                    "tests_edge_to_seed": bool(row.get("tests_edge_to_seed", 0)),
                    "n_tests_edges": float(row.get("n_tests_edges", 0)),
                    "is_test": bool(row.get("is_test", 0)),
                },
                source="retrieved",
            )
        )
    if float(row.get("same_path", 0) or 0) > 0 or float(row.get("cand_in_changed_paths", 0) or 0) > 0:
        items.append(
            EvidenceItem(
                type="change_similarity",
                weight=None,
                detail={
                    "same_path": bool(row.get("same_path", 0)),
                    "in_changed_paths": bool(row.get("cand_in_changed_paths", 0)),
                    "name_overlap": bool(row.get("seed_overlap_name", 0)),
                },
                source="retrieved",
            )
        )
    return items


def _model_weights(row: pd.Series) -> list[EvidenceItem]:
    contribs = []
    for key, w in _ATTR.items():
        if key not in row.index:
            continue
        val = float(row.get(key, 0) or 0)
        if key == "min_hops":
            # closer = stronger; map hops 0..3 to 1..0.25
            if val < 0 or val >= 99:
                continue
            val = max(0.0, 1.0 - (val / 4.0))
        score = abs(w * val)
        if score <= 0:
            continue
        contribs.append((key, score))
    total = sum(s for _, s in contribs) or 1.0
    return [
        EvidenceItem(
            type="feature_attribution",
            weight=float(s / total),
            detail={"feature": k, "raw_contribution": float(s)},
            source="model_derived",
        )
        for k, s in sorted(contribs, key=lambda x: -x[1])[:6]
    ]


def abstain_reasons(
    p_hat: float,
    evidence: list[EvidenceItem],
    *,
    conf_threshold: float = 0.55,
    min_retrieved: int = 1,
    cold_start: bool = False,
) -> tuple[bool, list[str]]:
    reasons = []
    conf = max(p_hat, 1.0 - p_hat)
    if conf < conf_threshold:
        reasons.append(ABSTAIN_LOW_CONF)
    retrieved = [e for e in evidence if e.source == "retrieved"]
    if len(retrieved) < min_retrieved:
        reasons.append(ABSTAIN_SPARSE_EVIDENCE)
    if cold_start:
        reasons.append(ABSTAIN_COLD_START)
    return (len(reasons) > 0), reasons


def assemble_prediction(
    row: pd.Series,
    *,
    task: TaskId,
    p_hat: float,
    conf_threshold: float = 0.55,
    cold_start: bool = False,
) -> CandidatePrediction:
    evidence = _retrieved_items(row) + _model_weights(row)
    abstain, reasons = abstain_reasons(
        p_hat, evidence, conf_threshold=conf_threshold, cold_start=cold_start
    )
    uncertainty = float(1.0 - max(p_hat, 1.0 - p_hat))
    # Attach reason codes as evidence item (model_derived policy), not invented facts
    if abstain:
        evidence.append(
            EvidenceItem(
                type="abstain_reason",
                weight=None,
                detail={"codes": reasons},
                source="model_derived",
            )
        )
    return CandidatePrediction(
        candidate_id=str(row["candidate_id"]),
        task=task,
        p_hat=float(p_hat),
        uncertainty=uncertainty,
        abstain=abstain,
        evidence=evidence,
    )


def assemble_bundle(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    task: TaskId,
    sample_id: str | None = None,
    top_k: int = 20,
    conf_threshold: float = 0.55,
    cold_start: bool = False,
) -> EvidenceBundle:
    if frame.empty:
        return EvidenceBundle(sample_id=sample_id, predictions=[])
    frame = frame.reset_index(drop=True)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores)[: min(top_k, len(frame))]
    preds = []
    for i in order:
        preds.append(
            assemble_prediction(
                frame.loc[i],
                task=task,
                p_hat=float(scores[i]),
                conf_threshold=conf_threshold,
                cold_start=cold_start,
            )
        )
    return EvidenceBundle(sample_id=sample_id, predictions=preds)


def validate_evidence_bundle(bundle: EvidenceBundle) -> dict[str, Any]:
    """Schema + light inventing guards (full matrix checks live in faithfulness.py)."""
    bundle = EvidenceBundle.model_validate(bundle.model_dump())
    for pred in bundle.predictions:
        for item in pred.evidence:
            if item.source == "retrieved" and item.type == "historical_cochange":
                assert "count" in item.detail
                # Sentinel must not be sold as a real day count
                if "recency_days" in item.detail:
                    assert float(item.detail["recency_days"]) < 3650
            if item.source == "retrieved" and item.type == "structural_path":
                assert "hops" in item.detail
                assert 0 <= int(item.detail["hops"]) < 99
            if item.source == "retrieved":
                assert item.type in {
                    "structural_path",
                    "historical_cochange",
                    "test_link",
                    "change_similarity",
                }
            if item.source == "model_derived":
                assert item.type in {"feature_attribution", "abstain_reason"}
    return {"ok": True, "n_predictions": len(bundle.predictions)}
