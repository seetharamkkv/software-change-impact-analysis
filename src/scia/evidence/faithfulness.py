"""Faithfulness checks: retrieved evidence must match feature-row / graph facts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from scia.schemas import CandidatePrediction, EvidenceBundle, EvidenceItem

RECENCY_SENTINEL = 3650.0


@dataclass
class ItemCheck:
    candidate_id: str
    evidence_type: str
    ok: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class BundleAudit:
    sample_id: str | None
    task: str
    n_predictions: int
    n_retrieved_items: int
    n_pass: int
    n_fail: int
    item_checks: list[ItemCheck] = field(default_factory=list)
    inventing_fixed_fields: list[str] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.n_pass / self.n_retrieved_items if self.n_retrieved_items else 1.0


def _approx_eq(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol


def check_retrieved_item(item: EvidenceItem, row: pd.Series) -> ItemCheck:
    """Compare one retrieved evidence item to its matrix row (no inventing)."""
    notes: list[str] = []
    ok = True
    cid = str(row.get("candidate_id", "?"))
    d = item.detail or {}

    if item.source != "retrieved":
        return ItemCheck(cid, item.type, True, ["skipped_model_derived"])

    if item.type == "structural_path":
        hops = d.get("hops")
        row_hops = float(row.get("min_hops", -1))
        if hops is None:
            ok = False
            notes.append("missing_hops")
        elif row_hops < 0 or row_hops >= 99:
            ok = False
            notes.append("structural_item_but_min_hops_unreachable")
        elif int(hops) != int(row_hops):
            ok = False
            notes.append(f"hops_mismatch evidence={hops} row={row_hops}")
        rk3 = bool(d.get("reachable_k3"))
        if rk3 != bool(row.get("reachable_k3", 0)):
            ok = False
            notes.append("reachable_k3_mismatch")

    elif item.type == "historical_cochange":
        count = float(d.get("count", -1))
        cond = float(d.get("cond", -1))
        if count <= 0 and cond <= 0:
            ok = False
            notes.append("historical_item_with_zero_stats")
        if not _approx_eq(count, float(row.get("cochange_count", 0))):
            ok = False
            notes.append("count_mismatch")
        if not _approx_eq(cond, float(row.get("cochange_cond", 0))):
            ok = False
            notes.append("cond_mismatch")
        # Sentinel recency must not be presented as a real retrieved day-count
        if "recency_days" in d:
            rec = float(d["recency_days"])
            row_rec = float(row.get("cochange_recency_days", RECENCY_SENTINEL))
            if rec >= RECENCY_SENTINEL - 1e-6:
                ok = False
                notes.append("invented_or_sentinel_recency_days")
            elif not _approx_eq(rec, row_rec):
                ok = False
                notes.append("recency_mismatch")

    elif item.type == "test_link":
        for key, row_key in (
            ("tests_edge_to_seed", "tests_edge_to_seed"),
            ("is_test", "is_test"),
        ):
            if bool(d.get(key)) != bool(row.get(row_key, 0)):
                ok = False
                notes.append(f"{key}_mismatch")
        if "n_tests_edges" in d and not _approx_eq(
            float(d["n_tests_edges"]), float(row.get("n_tests_edges", 0))
        ):
            ok = False
            notes.append("n_tests_edges_mismatch")
        if not (
            float(row.get("tests_edge_to_seed", 0) or 0) > 0
            or float(row.get("is_test", 0) or 0) > 0
        ):
            ok = False
            notes.append("test_link_without_row_support")

    elif item.type == "change_similarity":
        if bool(d.get("same_path")) != bool(row.get("same_path", 0)):
            ok = False
            notes.append("same_path_mismatch")
        if bool(d.get("in_changed_paths")) != bool(row.get("cand_in_changed_paths", 0)):
            ok = False
            notes.append("in_changed_paths_mismatch")
        if bool(d.get("name_overlap")) != bool(row.get("seed_overlap_name", 0)):
            ok = False
            notes.append("name_overlap_mismatch")
        if not (
            float(row.get("same_path", 0) or 0) > 0
            or float(row.get("cand_in_changed_paths", 0) or 0) > 0
        ):
            ok = False
            notes.append("change_similarity_without_row_support")

    else:
        ok = False
        notes.append(f"unknown_retrieved_type:{item.type}")

    if ok and not notes:
        notes.append("ok")
    return ItemCheck(cid, item.type, ok, notes)


def check_model_derived(item: EvidenceItem, row: pd.Series) -> ItemCheck:
    cid = str(row.get("candidate_id", "?"))
    if item.source != "model_derived":
        return ItemCheck(cid, item.type, False, ["expected_model_derived"])
    if item.type == "feature_attribution":
        feat = (item.detail or {}).get("feature")
        if feat is None:
            return ItemCheck(cid, item.type, False, ["missing_feature"])
        if feat not in row.index:
            return ItemCheck(cid, item.type, False, [f"unknown_feature:{feat}"])
        return ItemCheck(cid, item.type, True, ["ok_attribution"])
    if item.type == "abstain_reason":
        codes = (item.detail or {}).get("codes")
        if not isinstance(codes, list):
            return ItemCheck(cid, item.type, False, ["bad_abstain_codes"])
        return ItemCheck(cid, item.type, True, ["ok_abstain"])
    return ItemCheck(cid, item.type, False, [f"unknown_model_type:{item.type}"])


def audit_prediction_against_row(pred: CandidatePrediction, row: pd.Series) -> list[ItemCheck]:
    checks = []
    for item in pred.evidence:
        if item.source == "retrieved":
            checks.append(check_retrieved_item(item, row))
        else:
            checks.append(check_model_derived(item, row))
    return checks


def audit_bundle_against_frame(
    bundle: EvidenceBundle,
    frame: pd.DataFrame,
    *,
    task: str,
) -> BundleAudit:
    by_id = {str(r["candidate_id"]): r for _, r in frame.iterrows()}
    checks: list[ItemCheck] = []
    for pred in bundle.predictions:
        row = by_id.get(pred.candidate_id)
        if row is None:
            checks.append(
                ItemCheck(pred.candidate_id, "missing_row", False, ["candidate_not_in_frame"])
            )
            continue
        checks.extend(audit_prediction_against_row(pred, row))

    # Pass rate over retrieved facts + any failing model_derived inventing
    scored = [
        c
        for c in checks
        if c.evidence_type
        in {
            "structural_path",
            "historical_cochange",
            "test_link",
            "change_similarity",
            "missing_row",
        }
        or not c.ok
    ]
    n_ret = len(scored)
    n_pass = sum(1 for c in scored if c.ok)
    return BundleAudit(
        sample_id=bundle.sample_id,
        task=task,
        n_predictions=len(bundle.predictions),
        n_retrieved_items=n_ret,
        n_pass=n_pass,
        n_fail=n_ret - n_pass,
        item_checks=checks,
    )


def recompute_min_hops(
    edges: pd.DataFrame,
    seed_ids: list[str],
    candidate_id: str,
    *,
    cutoff: int = 3,
) -> int:
    """Independent graph check for structural_path hops."""
    if edges.empty or not seed_ids:
        return 99
    g = nx.Graph()
    for _, e in edges.iterrows():
        g.add_edge(str(e["src_id"]), str(e["dst_id"]))
    best = 99
    for s in seed_ids:
        if s not in g or candidate_id not in g:
            continue
        try:
            d = nx.shortest_path_length(g, s, candidate_id)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if d <= cutoff:
            best = min(best, d)
    return best


def structural_spotcheck(
    bundle: EvidenceBundle,
    edges: pd.DataFrame,
    seed_ids: list[str],
) -> list[dict[str, Any]]:
    out = []
    for pred in bundle.predictions:
        for item in pred.evidence:
            if item.source != "retrieved" or item.type != "structural_path":
                continue
            hops = int(item.detail.get("hops", -1))
            recomputed = recompute_min_hops(edges, seed_ids, pred.candidate_id)
            ok = hops == recomputed or (hops < 0 and recomputed >= 99)
            # evidence only emitted when hops in [0,99)
            if recomputed >= 99:
                ok = False
            else:
                ok = hops == recomputed
            out.append(
                {
                    "candidate_id": pred.candidate_id,
                    "evidence_hops": hops,
                    "recomputed_hops": recomputed,
                    "ok": ok,
                }
            )
    return out


def audit_to_dict(a: BundleAudit) -> dict[str, Any]:
    d = asdict(a)
    d["pass_rate"] = a.pass_rate
    return d
