"""Hard ranking metrics: NDCG@K and bootstrap CIs (seed hygiene)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def ndcg_at_k(y: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    y = np.asarray(y).astype(float)
    scores = np.asarray(scores).astype(float)
    n = len(y)
    if n == 0 or y.sum() <= 0:
        return 0.0
    k = min(k, n)
    order = np.argsort(-scores)[:k]
    gains = y[order]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * discounts).sum())
    ideal = np.sort(y)[::-1][:k]
    idcg = float((ideal * discounts).sum())
    return dcg / idcg if idcg > 0 else 0.0


def sample_metrics(y: np.ndarray, scores: np.ndarray, ks: list[int] | None = None) -> dict:
    ks = ks or [3, 10]
    n_pos = int(y.sum())
    n = len(y)
    pr = None
    if 0 < n_pos < n:
        pr = float(average_precision_score(y, scores))
    elif n_pos == n and n > 0:
        pr = 1.0
    order = np.argsort(-scores)
    out = {"pr_auc": pr, "n_pos": n_pos, "n": n}
    for k in ks:
        top = order[: min(k, n)]
        hit = int(y[top].sum())
        out[f"p_at_{k}"] = hit / min(k, n) if n else 0.0
        out[f"r_at_{k}"] = hit / n_pos if n_pos else 0.0
        out[f"ndcg_at_{k}"] = ndcg_at_k(y, scores, k)
    return out


@dataclass
class AggregateMetrics:
    name: str
    n_samples: int
    mean_pr_auc: float | None
    mean_recall_at_3: float | None
    mean_recall_at_10: float | None
    mean_ndcg_at_10: float | None
    mean_precision_at_3: float | None
    pr_auc_ci95: list[float] | None = None
    ndcg10_ci95: list[float] | None = None


def aggregate_by_sample(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    name: str,
    ks: list[int] | None = None,
    bootstrap: int = 200,
    seed: int = 0,
) -> AggregateMetrics:
    ks = ks or [3, 10]
    frame = frame.reset_index(drop=True)
    scores = np.asarray(scores)
    per = []
    for _, grp in frame.groupby("sample_id", sort=False):
        y = grp["y"].to_numpy()
        s = scores[grp.index.to_numpy()]
        if y.sum() == 0:
            continue
        per.append(sample_metrics(y, s, ks))
    if not per:
        return AggregateMetrics(name, 0, None, None, None, None, None)

    def mean_key(key: str) -> float | None:
        vals = [p[key] for p in per if p.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    prs = np.array([p["pr_auc"] for p in per if p["pr_auc"] is not None], dtype=float)
    ndcgs = np.array([p["ndcg_at_10"] for p in per], dtype=float)

    pr_ci = None
    nd_ci = None
    if bootstrap > 0 and len(per) >= 3:
        rng = np.random.default_rng(seed)
        boot_pr, boot_nd = [], []
        idx = np.arange(len(per))
        for _ in range(bootstrap):
            draw = rng.choice(idx, size=len(idx), replace=True)
            pr_vals = [per[i]["pr_auc"] for i in draw if per[i]["pr_auc"] is not None]
            if pr_vals:
                boot_pr.append(float(np.mean(pr_vals)))
            boot_nd.append(float(np.mean([per[i]["ndcg_at_10"] for i in draw])))
        if boot_pr:
            pr_ci = [float(np.percentile(boot_pr, 2.5)), float(np.percentile(boot_pr, 97.5))]
        nd_ci = [float(np.percentile(boot_nd, 2.5)), float(np.percentile(boot_nd, 97.5))]

    return AggregateMetrics(
        name=name,
        n_samples=len(per),
        mean_pr_auc=mean_key("pr_auc"),
        mean_recall_at_3=mean_key("r_at_3"),
        mean_recall_at_10=mean_key("r_at_10"),
        mean_ndcg_at_10=mean_key("ndcg_at_10"),
        mean_precision_at_3=mean_key("p_at_3"),
        pr_auc_ci95=pr_ci,
        ndcg10_ci95=nd_ci,
    )


def metrics_to_dict(m: AggregateMetrics) -> dict:
    return asdict(m)
