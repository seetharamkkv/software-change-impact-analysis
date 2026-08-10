# Failure analysis (failure analysis)

**Status:** Evidenced case studies from SCIB v0.1 (requests + flask + synthetic).  
**Reproduce aggregates:** `experiments/within_repo/cross_repo_t2.json`, `within_repo_results.json`  
**Reproduce per-sample digests:** `D:\projects\venv\Scripts\python.exe scripts\mine_failure_cases.py`  
**Related:** `CROSS_REPO_FINDINGS.md`, `PHASE_B_FINDINGS.md`, `data/scib/v0.1/LABEL_POLICY.md`

---

## Summary for skeptics

1. **Within-repo T2 lift on `requests` does not transfer to `flask`.**  
2. **Cross-repo failures are often feature–label mismatches**, not “need a GNN.”  
3. **Requests T3≈1.0 is an evaluation artifact** (mutation-gold structurally mapped).  
4. **Top-K UX would fail even when PR-AUC looks OK** (R@3 often ≈ 0).

---

## Taxonomy (coverage map)

| Failure mode | Observed in v0.1? | Evidence |
| --- | --- | --- |
| Repo-specific coupling / layout shift | **Yes** | requests→flask PR-AUC ≈ 0.11 |
| Inverted structural signal under transfer | **Yes** | Case A (`app.py` mypy fix) |
| Docs/examples Δ, library co-change labels | **Yes** | Cases B–C |
| Label–feature circularity (T3) | **Yes** | Case E; \(P(y{=}1\mid k_1{=}0)=0\) |
| Weak behavioral oracles on green history | **Yes** | Overlay gold scarce; mutants dominate |
| Sparse positives / poor R@K | **Yes** | Case D; many T2 folds R@3=0 |
| Cold-start history | Partial | Abstain code exists; not stratum-eval’d |
| Dynamic dispatch / plugins | Not stratified | Future work |
| Renames / entity-id drift | Not measured | `path::kind::qualname` fragile |
| Config / external services | Not stratified | Future work |

---

## Quantitative strata

### Cross-repo T2 (LogReg)

| Split | PR-AUC | N samples (ranked) |
| --- | ---: | ---: |
| requests within-repo (temporal test) | 0.73 | 6 |
| **requests → flask** | **0.11** | 16 |
| flask → requests | 0.62 | 29 |
| flask within-repo (temporal test) | 0.13 | 3 |

Under requests→flask transfer, **no flask sample achieved a top-3 hit** on T2 positives in the mined ranking diagnostic (best positive ranks typically 28–100+).

### T3 structure ceiling (`psf/requests` mutation-gold matrix)

| Statistic | Value |
| --- | ---: |
| corr(`reachable_k1`, `y`) | **0.79** |
| \(P(y{=}1 \mid k_1{=}1)\) | 0.70 (n=486) |
| \(P(y{=}1 \mid k_1{=}0)\) | **0.00** (n=1281) |
| \(P(y{=}1 \mid tests\_edge{=}1)\) | 0.72 (n=469) |
| Samples with ≥1 T3 positive | 15 / 30 |
| Total T3 positives | 339 |

Any model with access to reachability/test-link features can saturate ranking metrics without learning non-structural behavior.

---

## Case studies

### Case A — Inverted reachability under transfer  
**ID:** `pallets/flask::0bc7356c::9532cba4`  
**Child subject:** `9532cba4` — *fix mypy finding*  
**Δ:** `src/flask/app.py` only  

**Setup:** Train LogReg on all `requests` T2 rows; score this flask sample.

| Stratum | mean `reachable_k3` | mean `cochange_cond` | mean LR score |
| --- | ---: | ---: | ---: |
| T2 positives (n=89) | **0.02** | 0.25 | **0.15** |
| T2 negatives (n=873) | **0.72** | 0.19 | **0.38** |

**What fails:** Future co-changed entities (mostly under `tests/`) are **not** in the structural neighborhood of `Flask`/`app.py` seeds, while many non-co-changed library entities **are** reachable. A requests-trained model that trusts reachability therefore **ranks negatives above positives** (best positive rank ≈ 33; top-3 hits = 0).

**Lesson:** Structural proximity ≠ observational co-change, and the mismatch can **flip** under cross-repo transfer.

---

### Case B — Documentation change, library co-change labels  
**ID:** `pallets/flask::a4ea5df5::f139024b`  
**Child subject:** `f139024b` — *remove old links*  
**Δ:** `docs/conf.py` only  

| Stratum | mean `reachable_k3` | mean `cochange_cond` |
| --- | ---: | ---: |
| T2 positives (n=65, all under `src/`) | ≈ 0 | ≈ 0 |
| T2 negatives | ≈ 0 | ≈ 0 |

**What fails:** Seeds live in `docs/`; bronze T2 labels mark near-future edits under `src/`. Structure and history features are near-zero for both classes → scores separate for the wrong reasons (or not at all). Best positive rank ≈ 31 under requests→flask LR.

**Lesson:** Observational co-change couples **process** (docs + code land nearby in history) to **semantic impact**. Models cannot recover a dependency path that does not exist.

---

### Case C — Examples/tests apps Δ, core library co-change  
**ID:** `pallets/flask::78b42b9a::3a35977d`  
**Child subject:** `3a35977d` — *stop ignoring flake8 e402*  
**Δ:** `examples/javascript/js_example/__init__.py`, `tests/test_apps/blueprintapp/__init__.py`  

T2 positives concentrate under `src/` (17/20 mined path roots) with **near-zero co-change_cond** and **lower** reachability than negatives (pos reach≈0.05 vs neg≈0.54).

**What fails:** Lint/example churn is a poor seed for predicting core-library co-change; transfer model still prefers structurally central negatives.

**Lesson:** Candidate generation from “changed paths” is necessary but seed **quality** dominates. Non-production Δ should perhaps be filtered or down-weighted for T2 studies.

---

### Case D — Sparse T2 positives; top-K useless  
**ID:** `psf/requests::30222533::74ea7cf7`  
**Child subject:** `74ea7cf7` — GHSA-related merge  
**Δ:** `requests/sessions.py`, `tests/test_requests.py`  
**Labels:** T2 positives = 10; T3 mutation-gold positives = 7  

Under **flask→requests** transfer (the stronger direction globally), this sample still has **best positive rank ≈ 58** and **0 top-3 hits**.

**What fails:** Even when aggregate PR-AUC looks moderate (flask→requests ≈ 0.62), **instance-level top-K** can miss all sparse positives. A developer UI showing three rows would show zero correct co-change targets here.

**Lesson:** Report R@K alongside PR-AUC; sparse-positive commits are a distinct failure stratum.

---

### Case E — Mutation-gold T3 circularity (evaluation defect)  
**ID (heavy):** `psf/requests::2d551768::2a6f290b`  
**Child subject:** `2a6f290b` — *Add automatic code formatting*  
**Δ:** Broad touch of `requests/*` + `tests/*` (formatting wave)  
**T3:** gold mutation mapping — 55 positives (`source=mutation`)  

Globally on requests T3 rows: **no positive exists with `reachable_k1=0`**. Labels are effectively a (noisy) structural/test-link mask validated by suite crash, not an independent behavioral ranking problem.

**What fails:** Metric saturation (PR-AUC≈1.0) across ablations. Ablations cannot diagnose feature value when the label is generated from the same graph the features read.

**Lesson:** Keep synthetic behavioral gold for T3 learning claims; treat requests mutation-gold as **suite-break coverage**, not as the primary scientific T3 benchmark.

---

### Case F — Overlay gold scarcity (systemic)  
**Aggregate:** requests gold harness — mainline production-overlay rarely introduces new failures; mutation path supplies 15/30 positive samples and 339 labels (`gold_t3_summary.json`).

**What fails:** “Predict CI failures on green history” is underdetermined without failed-CI mining or intentional faults.

**Lesson:** Silver CI@SHA or failed-build corpora are required before product-facing T3 claims.

---

### Case G — Systems success ≠ ranking success  
Incremental index matches cold rebuild entity/edge sets on the synthetic fixture (`tests/test_incremental_index.py`) and is ≪ cold latency at ~1k files (`experiments/systems/systems_bench.md`).

**What this is not:** Proof that online rankings are accurate cross-repo. Systems and ML failure modes are independent.

---

## Map → future work

| Failure | Next experiment |
| --- | --- |
| Cross-repo / inverted reach | Drop or reweight path/name; repo-adversarial validation; more holdout libs |
| Docs/examples seeds | Production-path filters for T2 sample admission |
| Sparse positives / R@K | Hard-negative mining; listwise losses; larger candidate caps with calibrated abstain |
| T3 circularity | CI-silver; failed-CI commits; expand synthetic behavioral suite |
| Overlay scarcity | Condition sampling on historically failing SHAs |
| Renames | Stable symbol IDs across moves |

---

## What not to claim

- “Model predicts CI failures in the wild”  
- “Cross-repo generalization solved”  
- “T3 is solved because PR-AUC≈1 on requests”  
- “GNN required” (failures here are label/protocol/feature-shift problems)

---

## Case index (quick)

| Case | Sample ID | Mode |
| --- | --- | --- |
| A | `pallets/flask::0bc7356c::9532cba4` | Inverted reach under transfer |
| B | `pallets/flask::a4ea5df5::f139024b` | Docs Δ → src co-change labels |
| C | `pallets/flask::78b42b9a::3a35977d` | Examples/tests Δ → src labels |
| D | `psf/requests::30222533::74ea7cf7` | Sparse T2; R@K fail |
| E | `psf/requests::2d551768::2a6f290b` | Mutation T3 circularity |
| F | aggregate requests gold | Overlay scarcity |
| G | systems benches / incremental tests | Systems ≠ ML |
