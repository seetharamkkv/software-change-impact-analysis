# Software Change Impact Analysis: Final Decision Document

**Status:** Frozen decisions for SCIB v0.2  
**Full design:** `CHANGE_SCOPE_DESIGN_SPEC.md`  
**Naming:** `NAMING.md`  
**Public results:** root `README.md`, `experiments/results/scib_v0.2.json`  
**Python:** project `.venv` or `sys.executable` (override with `SCIA_PYTHON`)  
**Supersedes:** FragilityGraph architecture, requirements, and AWS-centric product framing

## PROJECT NAME

**Software Change Impact Analysis** (SCIA)

Local folder: `scia`.

## TAGLINE

Temporally valid prediction of which components a proposed software change will behaviorally impact: ranked, calibrated, and evidenced.

## PROBLEM

Developers cannot reliably determine the downstream behavioral impact of a specific code change using static dependencies alone. Existing tools either traverse call graphs, summarize diffs with LLMs, or score generic "hotspots," none of which answer: *given only what was knowable at time T, what will this change affect?*

## RESEARCH QUESTION

Can temporally constrained models that combine structure, historical co-evolution, and test relationships predict behavioral change impact (especially test failures and test-implicated components) better than static dependency analysis and co-change heuristics, under cross-repository generalization?

## CORE TASK

**Query-conditioned ranking / probabilistic scoring** of candidates:

- **T3 (primary):** Which tests will fail after \(\Delta\)?
- **T4 (primary product ranking):** Which production components are implicated by those behavioral effects?
- **T2 (auxiliary):** Near-term co-change ranking (weak / observational)
- **T1 (baseline):** Structural reachability (deterministic; not a circular ML target)

## LABEL DEFINITION

| Task | Positive label |
| --- | --- |
| T3 | Test existing at \(T\) fails after \(\Delta\) (gold: replay; silver: CI at child SHA); flaky tests quarantined |
| T4 | Production entity linked to failing tests via coverage or static test-to-code edges available at \(T\) (tiered) |
| T2 | Entity/file changes in post-horizon window under inclusion rules (not primary success metric) |
| T1 | Static k-hop reachability from changed entities |

**Not labels:** production outages, security vulns, "fragility," undefined risk.

**Noise:** Explicit flake/env/mapping noise model; metrics stratified by label tier (gold/silver/bronze).

## DATASET

**Software Change Impact Benchmark (SCIB)**

- Unit: \((R_T, \Delta, \text{candidates}, \text{labels})\) with strict ≤T features
- Language: Python-first
- Current locked slice: SCIB v0.2 (requests, flask, httpx, click holdout, synthetic behavioral)
- Splits: within-repo temporal and cross-repository (primary generalization claim)
- Sources: pinned git clones; constructed behavioral tracks for T3 where replay/CI gold is sparse
- Versioned manifests; leakage auditor mandatory

## BASELINES

B0 Random → B1 Frequency → B2 Direct deps → B3 Transitive deps → B4 Co-change → B5 Heuristic fusion → B6 LogReg → B7 **GBDT** → B8 MLP → B9 GNN → B10 Temporal/query GNN (conditional) → B11 LLM ranker (optional control)

**Bar for deep graph models:** statistically meaningful gain over B7 on cross-repo T3/T4.

## MODEL

| Tier | Choice |
| --- | --- |
| Simplest credible / default ship | Calibrated GBDT (or LogReg) on change-candidate features |
| Strongest practical | Same + abstention + evidence attribution |
| Ambitious research | Query-conditioned heterogeneous/temporal graph model with separate T3/T4 heads |

**Promotion only by experiment.** GNN is not assumed.

## EVALUATION

- Primary: PR-AUC, Precision@K, Recall@K, NDCG@K
- Calibration: Brier, ECE, reliability diagrams
- Selective prediction: risk-coverage (threshold tuned on val, reported on test)
- Protocols: temporal + cross-repo + ablations + failure strata
- Systems: index / incremental / predict latency + memory
- **No accuracy-led reporting**

## SYSTEM ARCHITECTURE

```text
Offline: git → parse → tables → labels → train/eval (SCIB)
Online:  index → incremental delta → predict → calibrate → evidence → VS Code
Optional: LLM explanation over evidence JSON
```

Stack: Python, tree-sitter, scikit-learn, Parquet, FastAPI, Docker optional, VS Code extension.  
**Out:** Neo4j/Redis/Lambda/K8s/AWS theater as defaults; no 3D dashboard v1.

## SCALABILITY STRATEGY

- Canonical relational tables; derive graphs for training views
- Incremental invalidation of changed entities + neighbors + linked tests
- Candidate frontier: seeds ∪ k-hop ∪ top historical partners (not full \(V\))
- Targets: solid at 10k–50k files; stretch 100k files / ~1M entities; document hard limits

## VS CODE EXPERIENCE

On-command: changed entities → ranked tests/components → \(\hat{p}\) + uncertainty/abstain → evidence.  
**No** 3D graph, risk gauge, team heatmap product, or LLM-required path.

## LLM ROLE

Disabled by default. Optional evidence-to-prose rendering with faithfulness checks. **Never** the source of core predictions.

## STAGES

| Stage | Outcome |
| --- | --- |
| Initial setup / benchmark | SCIB-Core + B0-B5 |
| Within-repo tabular prediction | B6-B7 (+ B9 only if earned), calibration, cross-repo, ablations |
| Systems and serve | Incremental index, API, VS Code, evidence, perf benches |
| Public artifact | Bench-Full, failure analysis, optional LLM, optional 2nd language/runtime if earned |
| Hardening eval | Multi-repo, behavioral T3 tracks, seed hygiene, systems, evidence audit (shipped) |

No further stages planned.

## QUALITY GATES

See §20 in `CHANGE_SCOPE_DESIGN_SPEC.md`.  
Ship bar: **Strong** in Research, ML, Evaluation, Reproducibility; **Minimum→Strong** in Systems/DX; Exceptional requires a real empirical finding + stranger-reproducible bench subset.

## CUT LIST

- Fragility score as primary product concept
- GraphSAGE-by-default narrative
- Neo4j / Redis / Lambda / API Gateway / K8s as starting infra
- 3D dependency visualization / web risk dashboard (v1)
- Bedrock/LLM as intelligence core
- Multi-language support before Python works
- Runtime tracing before I3 is solid
- Training on "future changed files" as the definition of success
- Single fused risk head
- JetBrains, multi-tenant SaaS, team social features

## OPTIONAL EXTENSIONS

- Runtime traces (dynamic dispatch strata)
- Second language + transfer
- Neo4j only if productized graph exploration demands it
- Per-repo online calibration
- Conformal prediction
- PR bot commenting ranked impact
- Human study of evidence UI vs LLM prose

### NON-NEGOTIABLES

1. **Behavioral labels (T3/T4) define success**, not future file edits alone.
2. **Temporal validity:** features and graphs from \(R_T\) only; audited. History SHA cutoff fails closed.
3. **Cross-repository evaluation** for any generalization claim.
4. **Baseline ladder including GBDT** before claiming GNN value.
5. **Separate impact definitions**, no interchangeable "risk."
6. **Change-conditioned prediction**, not static file fragility.
7. **Calibrated probabilities + optional abstention** if probabilities are shown.
8. **Structured evidence** behind every ranked item.
9. **Versioned benchmark** with label tiers and leakage auditor.
10. **Incremental indexing** as the systems centerpiece.
11. **Python-first** until core results exist.
12. **LLM optional and non-predictive.**
13. **Negative results reported** (especially GBDT vs GNN).
14. **Failure analysis with quantitative strata.**
15. **Reproducible subset** runnable by a stranger on CPU.

### DO NOT BUILD

- Technology zoo for resume optics
- Dashboard-first / visualization-first roadmap
- AWS Bedrock-centered architecture
- Early multi-language / runtime / microservices mesh
- "92% accuracy" marketing metrics
- Keystroke-level inference before correctness
- Graph database as a research dependency
- Hyperparameter / model-architecture Olympics
- Prompt-engineering as the research contribution
- Treating co-change as causal ground truth without disclosure

### IF TIME IS LIMITED

1. Freeze T3/T4 definitions + leakage auditor  
2. Bench-Core (fewer repos OK) with silver/gold labels  
3. B0–B7 + calibration  
4. Cross-repo evaluation + ablations  
5. Evidence JSON + minimal FastAPI  
6. Minimal VS Code ranked list  
7. Failure strata writeup  

**Skip:** GNN, LLM, runtime, second language, Neo4j, fancy UI.

### IF EVERYTHING WORKS

1. Query-conditioned temporal model with real cross-repo gains **or** a crisp negative result that GBDT dominates  
2. Bench-Full + surprise repos + public SCIB release  
3. Gold replay labels at meaningful scale  
4. Systems numbers at ~100k files with incremental updates  
5. Faithful explanation layer + small user study  
6. Stratified runtime extension only where static/history fail  
7. Draft-quality paper/tech report with limitations and negatives  

That combination, not more cloud services, is what pushes **excellent → exceptional**.
