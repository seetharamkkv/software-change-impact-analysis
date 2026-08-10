#!/usr/bin/env python
"""
Seed hygiene: hard metrics (NDCG, bootstrap CI) + production-seed hygiene deltas.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


from scia.bench.seed_hygiene import classify_sample_seeds, sample_has_production_seed  # noqa: E402
from scia.features.dataset import _load_samples, build_task_dataset, ensure_history_index  # noqa: E402
from scia.features.matrix import FEATURE_ALLOWLIST, heuristic_b5_scores  # noqa: E402
from scia.models.hard_metrics import aggregate_by_sample, metrics_to_dict  # noqa: E402
from scia.models.tabular import fit_gbdt, fit_logreg  # noqa: E402
from scia.models.train_eval import temporal_split_frame  # noqa: E402
from scia.schemas import TaskId  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "eval_runs"

CORPORA = [
    ("requests", "psf/requests", ROOT / "data/scib/v0.1/requests/samples", ROOT / "data/repos/requests"),
    ("flask", "pallets/flask", ROOT / "data/scib/v0.1/flask/samples", ROOT / "data/repos/flask"),
    ("httpx", "encode/httpx", ROOT / "data/scib/v0.1/httpx/samples", ROOT / "data/repos/httpx"),
]


def _build(name: str, repo_id: str, samples_dir: Path, repo: Path, *, prod_only: bool):
    samples = _load_samples(samples_dir)
    seed_stats = {"has_production": 0, "docs_only": 0, "examples_only": 0, "tests_only": 0, "other": 0}
    kept = []
    for s in samples:
        cls = classify_sample_seeds(s)
        if cls == "has_production":
            seed_stats["has_production"] += 1
        elif cls in seed_stats:
            seed_stats[cls] += 1
        else:
            seed_stats["other"] += 1
        if prod_only and not sample_has_production_seed(s):
            continue
        kept.append(s)
    hist = {}
    if repo.exists() and (repo / ".git").exists():
        cache = OUT / "history" / f"{name}_commits.json"
        if not cache.exists():
            cache = OUT / "history" / f"{name}_e3_commits.json"
        hist[repo_id] = ensure_history_index(repo, cache)
    matrix = build_task_dataset(kept, task=TaskId.T2_COCHANGE, history_by_repo=hist)
    return matrix.frame, matrix.feature_cols, seed_stats, len(samples), len(kept)


def _eval_split(frame: pd.DataFrame, cols: list[str], label: str) -> dict:
    splits = temporal_split_frame(frame)
    train, test = splits["train"], splits["test"]
    out = {"label": label, "n_train_samples": int(train.sample_id.nunique()) if len(train) else 0,
           "n_test_samples": int(test.sample_id.nunique()) if len(test) else 0, "models": []}
    if train.empty or train["y"].nunique() < 2 or test.empty:
        out["error"] = "insufficient_split"
        return out
    cols = [c for c in cols if c in FEATURE_ALLOWLIST and c in train.columns]
    Xtr, ytr = train[cols].to_numpy(float), train["y"].to_numpy(int)

    # B5
    b5 = heuristic_b5_scores(test)
    out["models"].append(metrics_to_dict(aggregate_by_sample(test, b5, name="B5_heuristic")))
    # LogReg / GBDT
    for fit, name in [(fit_logreg, "B6_logreg"), (fit_gbdt, "B7_gbdt")]:
        model = fit(Xtr, ytr, cols)
        scores = model.predict_proba(test[cols].to_numpy(float))
        out["models"].append(metrics_to_dict(aggregate_by_sample(test, scores, name=name)))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"corpora": [], "deltas": [], "abstain_policy": {
        "cold_start_history": "history commit count < 3 → evidence item cold_start_history; prefer abstain",
        "low_confidence": "max(p,1-p) below tuned threshold → ABSTAIN_LOW_CONF",
        "sparse_evidence": "retrieved evidence count < 1 → ABSTAIN_SPARSE_EVIDENCE",
        "note": "Thresholds tuned on validation only (see scia.calibrate.selective).",
    }}

    for name, repo_id, samples_dir, repo in CORPORA:
        if not samples_dir.exists():
            print(f"skip {name}", flush=True)
            continue
        print(f"{name} all seeds", flush=True)
        all_frame, cols, seed_stats, n_all, n_kept_all = _build(
            name, repo_id, samples_dir, repo, prod_only=False
        )
        print(f"{name} production seeds", flush=True)
        prod_frame, cols_p, _, _, n_kept_prod = _build(
            name, repo_id, samples_dir, repo, prod_only=True
        )
        cols = sorted(set(cols) & set(cols_p) & set(FEATURE_ALLOWLIST))
        all_eval = _eval_split(all_frame, cols, "all_seeds")
        prod_eval = _eval_split(prod_frame, cols, "production_seeds")
        entry = {
            "corpus": name,
            "n_samples_all": n_all,
            "n_samples_prod": n_kept_prod,
            "seed_stats": seed_stats,
            "all_seeds": all_eval,
            "production_seeds": prod_eval,
        }
        results["corpora"].append(entry)

        # Delta LogReg PR-AUC / NDCG
        def _get(ev, model, key):
            for m in ev.get("models", []):
                if m["name"] == model:
                    return m.get(key)
            return None

        for model in ("B5_heuristic", "B6_logreg", "B7_gbdt"):
            pr_a = _get(all_eval, model, "mean_pr_auc")
            pr_p = _get(prod_eval, model, "mean_pr_auc")
            nd_a = _get(all_eval, model, "mean_ndcg_at_10")
            nd_p = _get(prod_eval, model, "mean_ndcg_at_10")
            r3_a = _get(all_eval, model, "mean_recall_at_3")
            r3_p = _get(prod_eval, model, "mean_recall_at_3")
            delta = {
                "corpus": name,
                "model": model,
                "pr_auc_all": pr_a,
                "pr_auc_prod": pr_p,
                "pr_auc_delta": (pr_p - pr_a) if pr_a is not None and pr_p is not None else None,
                "ndcg10_all": nd_a,
                "ndcg10_prod": nd_p,
                "ndcg10_delta": (nd_p - nd_a) if nd_a is not None and nd_p is not None else None,
                "r_at_3_all": r3_a,
                "r_at_3_prod": r3_p,
                "r_at_3_delta": (r3_p - r3_a) if r3_a is not None and r3_p is not None else None,
                "improved_pr": (pr_p is not None and pr_a is not None and pr_p > pr_a + 1e-6),
                "improved_ndcg": (nd_p is not None and nd_a is not None and nd_p > nd_a + 1e-6),
            }
            results["deltas"].append(delta)
            print(
                f"  {model}: PR {pr_a} -> {pr_p} (d={delta['pr_auc_delta']}); "
                f"NDCG10 {nd_a} -> {nd_p} (d={delta['ndcg10_delta']})",
                flush=True,
            )

    out_json = OUT / "seed_hygiene.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


def _write_md(results: dict, path: Path) -> None:
    lines = [
        "# Hard metrics + seed hygiene",
        "",
        "## Production-seed filter vs all seeds (temporal test)",
        "",
        "| Corpus | Model | PR-AUC all | PR-AUC prod | Δ PR | NDCG@10 all | NDCG@10 prod | Δ NDCG | R@3 Δ |",
        "| | | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in results["deltas"]:
        def fmt(x):
            return f"{x:.3f}" if isinstance(x, float) else "n/a"
        lines.append(
            f"| {d['corpus']} | {d['model']} | {fmt(d['pr_auc_all'])} | {fmt(d['pr_auc_prod'])} | "
            f"{fmt(d['pr_auc_delta'])} | {fmt(d['ndcg10_all'])} | {fmt(d['ndcg10_prod'])} | "
            f"{fmt(d['ndcg10_delta'])} | {fmt(d['r_at_3_delta'])} |"
        )
    lines.extend(["", "## Seed composition", "", "| Corpus | all | prod | docs_only | examples_only |",
                  "| | ---: | ---: | ---: | ---: |"])
    for c in results["corpora"]:
        st = c["seed_stats"]
        lines.append(
            f"| {c['corpus']} | {c['n_samples_all']} | {c['n_samples_prod']} | "
            f"{st.get('docs_only', 0)} | {st.get('examples_only', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Bootstrap",
            "",
            "95% CIs are in `seed_hygiene.json` under each model's `pr_auc_ci95` / `ndcg10_ci95` "
            "(200 resamples of test samples).",
            "",
            "## Abstain policy (cold-start / sparse)",
            "",
        ]
    )
    for k, v in results["abstain_policy"].items():
        lines.append(f"- **{k}:** {v}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
