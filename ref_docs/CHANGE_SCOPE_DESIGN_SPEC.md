# Software Change Impact Analysis - Design Review Specification

**Status:** Implementation freeze (initial setup ready)  
**Project name:** Software Change Impact Analysis (SCIA)  
**Benchmark:** Software Change Impact Benchmark (SCIB)  
**Local folder / repo:** `scia`  

**Supersedes:** FragilityGraph product architecture (`fragility-graph-final`)  
**Companion teardown:** `teardown.txt` (do not re-litigate)  
**Naming:** `ref_docs/NAMING.md`  
**Audience:** Staff SWE / ML Systems / Research Scientist review before build

This document is the authoritative design. After approval, implementation proceeds phase-by-phase against it without redefining the research question.



# 1. Final Project Definition

## Final project name

**Software Change Impact Analysis** (abbreviation: **SCIA**)

## One-sentence description

A system for software change impact analysis that predicts which components are likely to be *behaviorally* affected by a proposed change, using only information available at repository time *T*, and ranks them with calibrated confidence and structured evidence.

## Precise problem statement

Given a repository snapshot \(R_T\) and a proposed change \(\Delta\) (diff / entity edits), identify and rank candidate components \(c \in C(R_T)\) by the probability that \(\Delta\) will produce a specified form of *impact* on \(c\), where impact is defined by explicit, task-specific labels-not by a vague “fragility” score.

## Precise research question

**Primary RQ:** Can temporally constrained models that combine structural reachability, historical co-evolution, and test relationships predict *behavioral* change impact more accurately than static dependency analysis and historical co-change heuristics alone-especially under cross-repository generalization?

**Secondary RQs:**
1. How much does historical information improve over static dependency reachability?
2. How much does test/coverage information improve over structure + history?
3. Does relational/graph modeling beat strong tabular feature models (e.g., gradient boosting) for this task?
4. Can calibrated uncertainty identify cases where the system should abstain?
5. Can incremental indexing deliver interactive prediction latency without full re-indexing?

## Precise engineering problem

Build a system that (a) reconstructs temporally valid repository states, (b) computes structural/historical/test features without future leakage, (c) serves ranked impact predictions with evidence for a developer change, and (d) updates representations incrementally as the working tree changes.

## Target users

1. **Primary research user:** ML systems / software engineering researchers evaluating change-impact methods on the Software Change Impact Benchmark (SCIB).
2. **Primary product user:** Individual developers and reviewers working in large Python codebases who need ranked “what else should I look at / test?” guidance for a local edit or PR diff.
3. **Secondary:** Maintainers assessing blast radius before risky refactors.

Not initially: enterprise org dashboards, multi-tenant SaaS, JetBrains, or security vulnerability scoring.

## Inputs

| Input | Definition |
| --- | --- |
| Repository state \(R_T\) | Tree + parseable source at commit/time \(T\) (or working tree approximating \(T\)) |
| Proposed change \(\Delta\) | Unified diff and/or set of changed entities (functions/classes/modules/files) relative to \(R_T\) |
| Candidate set \(C\) | Default: all entities in \(R_T\) minus trivially discarded types; practically: filtered candidate pool (see §2) |
| Auxiliary context ≤ \(T\) | Dependency edges, git history ≤ \(T\), ownership ≤ \(T\), tests/coverage metadata ≤ \(T\) |

## Outputs

| Output | Definition |
| --- | --- |
| Ranked impact list | Ordered candidates \(\{(c_i, \hat{p}_i, \hat{u}_i, E_i)\}\) |
| Task-specific probabilities | Separate scores per formal impact definition (not one fused “risk”) |
| Uncertainty / abstention | Per-candidate and/or per-query decision to abstain |
| Structured evidence \(E_i\) | Machine-readable attribution (paths, co-change stats, tests, etc.) |
| Optional natural-language explanation | LLM rendering of \(E_i\) only; never the source of \(\hat{p}_i\) |

## What “impact” formally means

Impact definitions are **not interchangeable**. The system trains and evaluates them as separate tasks.

### I1 - Structural impact (deterministic baseline target)

Component \(c\) is structurally impacted if there exists a static dependency path from a changed entity in \(\Delta\) to \(c\) within hop budget \(k\) under the parser’s call/import/type edges at \(R_T\).

- **Use:** Strong baseline / upper bound on what static analysis already knows.
- **Not** the primary learned target.

### I2 - Evolutionary / co-change impact (observational)

Within a post-horizon window \(W\) after \(T\) (e.g., same PR, next \(N\) commits, or fixed calendar window), component \(c\) is changed in commits that are *causally plausible* follow-ons of \(\Delta\) under explicit inclusion rules (§4).

- **Use:** Scalable weak label for ranking “things that tend to move with this change.”
- **Noise:** Documented; never claimed as causal behavioral impact.

### I3 - Behavioral / test impact (primary learned target)

After applying \(\Delta\) (or historically: at the child commit introducing \(\Delta\)), at least one test that *covers or depends on* \(c\) (or \(c\) itself is a test) fails, whereas it passed on \(R_T\)-or, under historical reconstruction rules, the commit’s associated CI/test outcome indicates failure involving \(c\).

Primary operationalization for v1:

> **I3-A (Test-failure impact):** Predict which tests fail after \(\Delta\).  
> **I3-B (Covered-component impact):** Map failing tests to covered/production components via coverage or static test→code edges available at \(T\).

I3-A is cleaner; I3-B is more developer-useful. Both are first-class.

### I4 - Regression impact (secondary / sparse)

A defect report, revert, or fix commit within window \(W\) is linked to \(\Delta\) by explicit heuristics (revert of \(\Delta\), “fixes #…” linked to PR containing \(\Delta\), or SZZ-style blame with documented precision limits).

- **Use:** Auxiliary evaluation / case study; **not** primary training label in v1 due to sparsity and attribution noise.

### I5 - Runtime impact (public-artifact stage only)

Components whose observed execution/interaction profile changes under \(\Delta\) (trace diffs).

- **Use:** Optional extension after I3 is solid. Not required for flagship v1.

### Risk (derived, not a label)

“Risk” is a **presentation aggregate** over calibrated task probabilities (e.g., top-k I3 probability mass), never a latent ground-truth variable. Do not train a model to predict an undefined “risk.”

## Prediction target / label (v1)

| Task ID | Name | Label | Primary? |
| --- | --- | --- | --- |
| T1 | Structural reachability | I1 | Baseline only |
| T2 | Near-term co-change ranking | I2 | Auxiliary |
| T3 | Test-failure prediction | I3-A | **Primary** |
| T4 | Impacted production-component ranking via tests | I3-B | **Primary product ranking** |
| T5 | Selective prediction / abstention | derived from T3/T4 confidence | First-class evaluation |

## Explicitly out of scope (does NOT predict)

- Production outages, latency regressions, security vulnerabilities
- Code quality / “technical debt” / maintainability scores
- Whether a change “should” be made
- Correctness of the change itself
- Cross-service distributed tracing impact (unless later justified)
- Developer intent or code review sentiment
- A single universal fragility number for a file independent of \(\Delta\)



# 2. Formal Learning Problem

## Spaces

- **Repository state:** \(R_T = (V_T, E_T, X_T, H_{\le T}, S_{\le T})\)
  - \(V_T\): entities (module, class, function/method, test, optionally file)
  - \(E_T\): typed relations (imports, calls, inherits, defines, tests, covers)
  - \(X_T\): entity/edge features computable at \(T\)
  - \(H_{\le T}\): commit/co-change history with timestamps \(t \le T\)
  - \(S_{\le T}\): test suite metadata / historical test outcomes known at \(T\)
- **Change:** \(\Delta = (V^+, V^-, V^\sim, D)\) where \(D\) is the textual/AST diff; \(V^\sim\) are modified entities.
- **Candidates:** \(C \subseteq V_T\) (for T3: test nodes; for T4: production entities; for T2: files/entities excluding discarded classes)

## Labels

For each sample \(i = (R_{T_i}, \Delta_i)\) and candidate \(c\):

\[
y^{task}_{i,c} \in \{0,1\}
\]

with task ∈ {T2, T3, T4}. Structural T1 may be computed deterministically as \(y^{T1}_{i,c} = \mathbb{1}[\mathrm{reach}_k(\Delta_i, c)]\).

## Prediction function

Prefer **ranking / scoring** over hard binary classification as the product interface; train with ranking or pointwise probability losses as appropriate.

\[
f_\theta(c \mid \Delta, R_T) \mapsto \hat{p}(c) \in [0,1]
\]

Optionally multi-task heads sharing an encoder:

\[
f_\theta^{T3}, f_\theta^{T4}, f_\theta^{T2}
\]

**Multi-task is allowed only if** shared representation improves held-out T3/T4; otherwise keep independent models. Do not fuse into one “risk head.”

## Probability interpretation

\[
P(\text{impact}_{task}=1 \mid \Delta, R_T, c)
\]

means: under the data-generating process of the benchmark’s label definition for that task, the probability that candidate \(c\) receives a positive label for sample \((\Delta, R_T)\).

It does **not** mean \(P(\text{production failure})\).

## Uncertainty interpretation

Let \(u(c)\) estimate predictive uncertainty (e.g., ensemble disagreement, temperature-scaled confidence gap, or evidential variance). High \(u\) ⇒ low trust in \(\hat{p}\), enabling abstention even when \(\hat{p}\) is extreme due to miscalibration.

## Problem type decision

| Aspect | Decision |
| --- | --- |
| Primary interface | **Ranking** of candidates (Precision@K, Recall@K, NDCG) |
| Training | Pointwise probabilistic ranking (binary relevance) ± listwise if needed |
| Classification metrics | Reported for completeness at fixed thresholds; not primary |
| Multi-task | Shared encoder optional; **separate evaluation mandatory** |
| Single risk score | **Forbidden** as a learned target |

### What \(P(\text{impact} \mid \text{change}, R_T)\) means

For the primary tasks:

\[
P_{\text{T3}}(c \mid \Delta, R_T) = P(\text{test } c \text{ fails after } \Delta \mid \Delta, R_T)
\]

\[
P_{\text{T4}}(c \mid \Delta, R_T) = P(\text{component } c \text{ implicated by post-change failing tests} \mid \Delta, R_T)
\]

 conditioned only on information in \(R_T\) and \(\Delta\).



# 3. Benchmark Design (Software Change Impact Benchmark)

Publishable artifact name: **Software Change Impact Benchmark (SCIB)**.

## Dataset unit

One **sample** =

```text
repo_id
commit_id_parent (state T)
commit_id_child  (introduces Δ)   OR synthetic Δ from child
timestamp T
changed_entities[]
diff_ref
candidate_ids[]
features_available_at_T (refs / hashes)
labels: {T1, T2, T3, T4} with provenance
split tags: temporal_fold, repo_fold, language
schema_version
```

## Sample construction

1. Select eligible child commit \(C_{t+1}\) under commit criteria (§3).
2. Set \(T =\) parent commit.
3. Reconstruct \(R_T\) (exact tree).
4. Extract \(\Delta = \mathrm{diff}(parent, child)\).
5. Build graph/features using **only** data ≤ \(T\).
6. Compute labels from information **after** \(T\) under task rules (§4).
7. Emit sample + content-addressed artifact hashes.

## Repository selection criteria

Must satisfy all:

| Criterion | Rule |
| --- | --- |
| Size | 5k-500k LOC preferred for v1; exclude tiny toys and mega-monorepos initially |
| History | ≥ 3 years or ≥ 5k commits |
| Activity | Sustained commits (not abandoned >2 years before snapshot end) |
| Language | Python-first (parser + pytest/unittest ecosystem) |
| Tests | Executable or historically observable CI/test signals |
| Parser support | tree-sitter Python reliable on majority of files |
| Commit quality | Non-trivial fraction of atomic commits; not only giant dumps |
| Diversity | Web frameworks, data libs, CLIs, infra tooling |
| License | Permissive or explicitly redistributable for derived metadata |
| Accessibility | Public git clone; tags/commits stable |
| Reproducibility | Pinned commit SHAs; no private deps required for label construction |

## Commit selection criteria

**Include** when:
- Touches ≥1 production `.py` file (for T3/T4) or satisfies task-specific gates
- Diff size within bounds: 1-50 files AND ≤ ~2000 net LOC changed (configurable; measure sensitivity)
- Not a merge commit (use first-parent linearization)
- Not a pure revert commit (track separately as evaluation subset)
- Has resolvable parent

**Prefer** for T3:
- Commits with observable test outcome change (pass→fail or fail set non-empty) via CI artifacts or local replay when feasible

## Snapshot reconstruction

- Canonical: `git checkout <parent_sha>` in isolated worktree / content store
- Persist: file tree digest, entity table, edge table, feature table under `bench/v{N}/repo/{id}/sha/{parent}/`
- Never mutate samples in place; version the benchmark

## Information at T vs hidden

| Available at T | Hidden until after T |
| --- | --- |
| Source tree at parent | Child tree / future trees |
| Diff \(\Delta\) (the query) | Future diffs |
| History commits with `time ≤ T` | All later commits |
| Static graph from \(R_T\) | Edges that only exist after edits beyond \(\Delta\) |
| Tests existing at \(T\) | Future test additions (as candidates: excluded or marked cold-start) |
| Historical test results ≤ T | Post-change failures (labels) |
| Ownership/blame ≤ T | Future ownership |

The model may see \(\Delta\) (otherwise there is no query). It may not see future co-changes, future failures, or future graph edges except those implied by applying \(\Delta\) in a sandbox if we explicitly allow “post-Δ static graph” as a feature-**document that choice**. Default v1: features from \(R_T\) + \(\Delta\) encoding; optional ablation: static graph after applying \(\Delta\) textually.

## Positive / negative / ambiguous / discarded

### T3 (tests)
- **Positive:** test fails after \(\Delta\) (historical CI or replay) and existed at \(T\).
- **Negative:** test existed at \(T\), still executable context, does not fail.
- **Ambiguous:** flaky tests (fail intermittently in history); quarantine via flake database.
- **Discard sample:** no usable test signal; or entire suite red before \(\Delta\).

### T4 (components via tests)
- **Positive:** production entity covered by / statically related to a failing test, or directly modified *and* linked to failure (define one primary rule and ablate).
- **Negative:** candidate in pool not implicated.
- **Ambiguous:** coverage missing; use static test→import edges with lower confidence weight; mark label quality tier.
- **Discard:** cannot map failures to any entity.

### T2 (co-change)
- **Positive:** entity/file changes in window \(W\) under inclusion rules (§4).
- **Negative:** sampled from non-changed candidates (all-negatives + hard negatives from structural neighborhood).
- **Ambiguous:** docs/format-only follow-ups.
- **Discard:** window contains only merge noise / repo-wide renames.

## Splits

1. **Within-repo temporal:** train on early commits, val mid, test late (no future→past).
2. **Cross-repository:** train repos disjoint from test repos (primary generalization claim).
3. **Cross-language:** deferred until Python results are strong; hold out as optional public-artifact stage.

Nested protocol:

```text
For each test repo R_test:
  Train on {R_train} with temporal cutoff inside each train repo
  Validate on R_val (repo-disjoint)
  Test on R_test (never seen)
Also report within-repo temporal for practical “this codebase” performance
```

## Deduplication / near-duplicates

- Hash normalized diffs; drop near-duplicate samples (e.g., Jaccard on changed entity sets > 0.9 within sliding window) from train, keep at most one.
- Collapse mechanical formatter commits.
- Track file renames via git rename detection so labels don’t break identity.

## Leakage prevention table

| Leakage source | How it occurs | How we prevent it | How we verify |
| --- | --- | --- | --- |
| Temporal feature leakage | Features use commits after T | Hard timestamp cutoff; feature code asserts `t ≤ T` | Unit tests with synthetic future commits must not change features |
| Label leakage via filenames in text | Model sees future paths in prompts | No future paths in inputs; LLM not in predictor | Input schema audit |
| Snapshot leakage | Building graph on child commit | Always parse parent for \(R_T\) | Hash parent tree; CI check |
| Test leakage | Using post-change coverage from failing run as input | Coverage features only from runs ≤ T | Pipeline invariant tests |
| Contributor leakage | Same author patterns memorize labels across splits | Report author-overlap ablation; optional author-held-out split | Measure performance vs author overlap rate |
| Repository leakage | Same repo in train/test for “generalization” claim | Disjoint repo folds for that claim | Automated split auditor |
| Near-duplicate leakage | Cherry-picks / reverts / bots | Dedup + revert tagging | Duplicate rate report |
| Entity ID leakage | Global IDs encode repo names that correlate with labels | Use hashed local IDs; repo embedding only in within-repo setting | Ablate ID features |
| Split contamination via shared libraries | Vendored copies across repos | Detect vendored paths; exclude | Path heuristic + hash |
| CI label leakage | Using CI that ran on later commits as “at T” | Align CI to exact SHA | SHA join integrity checks |
| Diff leakage of labels | Commit message says “fix test_x” | Commit messages **excluded** from v1 features (ablate later) | Feature allowlist |
| Graph leakage | Edges extracted including uncommitted future files | Extract from parent tree only | Tree diff audit |
| Evaluation leakage | Tuning on test | Locked test repos; single final run | Pre-registered split file |

Benchmark versioning: `SCIB-vMAJOR.MINOR` with frozen sample IDs, label scripts hashed, and a changelog for definition changes (MAJOR = label semantics change).



# 4. Ground-Truth Strategy

## Strongest defensible strategy

**Primary labels = behavioral/test impact (I3), not future file edits.**

Future file changes (I2) are **auxiliary** weak supervision / retrieval features / secondary metrics-not the definition of success.

Regression (I4) and runtime (I5) are **evaluation adjuncts**, not v1 training backbone.

### Why this survives skeptical review

1. Test failures are observable, temporally ordered, and closer to “behavioral impact.”
2. Structural reachability is an honest deterministic baseline, not pretended to be ML.
3. Co-change is acknowledged as observational coupling with explicit noise model.
4. We publish label tiers: `gold` (replayed tests), `silver` (CI at SHA), `bronze` (heuristic mapping).

## Noise model (formal)

For I3 labels:

\[
y_{\text{obs}} = y_{\text{true}} \oplus n_{\text{flake}} \oplus n_{\text{env}} \oplus n_{\text{map}}
\]

- \(n_{\text{flake}}\): intermittent failures → detect via historical flip rate; drop or down-weight
- \(n_{\text{env}}\): environment mismatch → prefer containerized replay; else mark silver/bronze
- \(n_{\text{map}}\): failure→component mapping error → prefer I3-A (tests) as cleanest target

Report metrics stratified by label tier.

## Commit class handling

| Commit class | Handling |
| --- | --- |
| Documentation-only | Exclude from T3/T4 training; optional negative control for T2 |
| Pure formatting / autosort | Exclude |
| Refactors (no test delta) | Keep for T2; for T3 only if test outcomes exist; tag `refactor` |
| Large commits (> bounds) | Exclude from main bench; keep `large_commit` stress subset |
| Merge commits | Exclude (first-parent only) |
| Reverts | Exclude from train; evaluate as special recovery cases |
| Generated code | Exclude generated paths via heuristics (protobuf, `*_pb2.py`, etc.) |
| Dependency bumps | Separate subset; often wide blast, low semantic signal |
| Test-only changes | Valid for T3 (meta); exclude from T4 production ranking train or label carefully |
| Config-only | Separate subset; structural edges often miss; report failure mode |
| Unclear causality | Drop from gold; allow in bronze weak set |

## Causality honesty statement (must appear in docs)

> SCIB measures *predictive association under temporal constraint*, not causal identification of all latent runtime effects. I3 approximates behavioral impact via tests; absence of a test failure is not proof of safety.



# 5. Dataset Design

## Selection criteria summary

Python, strong tests, long history, parseable, diverse domains, redistributable, SHA-stable.

## Initial manageable corpus (Bench-Core)

Aim: **8-12 repos**, build quality over quantity.

Recommended families (justify by role, not fame):

| Repo | Role in corpus |
| --- | --- |
| `psf/requests` | Medium size, clear modules, good history |
| `pallets/flask` | App framework patterns, extensions boundary |
| `encode/starlette` or `tiangolo/fastapi` | Modern async web; pick one for overlap control |
| `django/django` | Large, mature, heavy tests-**scale** stress |
| `pandas-dev/pandas` | Data-heavy, complex internals |
| `scikit-learn/scikit-learn` | Algorithmic library, strong tests |
| `pytest-dev/pytest` | Meta-testing; careful with test-impact labels |
| `celery/celery` or `redis/redis-py` | Systems/client patterns |
| `huggingface/transformers` (**optional late**) | Very large; only after pipeline scales |

Exact pins chosen during initial setup after measurability audit (clone, parse rate, test signal density).

## Final larger corpus (Bench-Full)

30-50 Python repos spanning: libraries, CLIs, web, data, devops tools-still curated. Add 5 **fully held-out** surprise repos never used in model selection.

## External datasets - exact fit

| Source | Role |
| --- | --- |
| Local `git clone` + pinned SHAs | **Canonical** for snapshot reconstruction |
| GitHub Actions / CI logs | Silver labels for T3 when replay is expensive |
| GH Archive | Optional: PR/issue event timing, not primary code graph |
| Software Heritage | Optional: long-term archival mirror if GitHub history disappears; not required for v1 |
| Coverage.py / `pytest --cov` caches | Gold mapping for I3-B when replayable |

Do **not** ingest “all of GitHub.”



# 6. Representation Design

## Nodes that matter

| Node type | Keep? | Notes |
| --- | --- | --- |
| File / module | Yes | Stable anchor |
| Class | Yes | |
| Function / method | Yes | Primary entity granularity |
| Test function | Yes | Essential for T3 |
| Package | Optional | Aggregation |
| Developer | No as first-class graph node initially | Ownership as features |
| Commit | No in inference graph | History features aggregated offline |

## Edges that matter

| Edge | Keep? |
| --- | --- |
| imports / depends | Yes |
| calls (static) | Yes |
| inherits / implements | Yes |
| defines / contains | Yes |
| test→code (static or coverage) | Yes |
| historical co-change (weighted, time-decayed) | As features or separate coupling graph |
| dynamic call edges | public-artifact stage only |

## Feature families

- **Structural:** in/out degree, k-hop reachability from \(\Delta\), betweenness proxies, fan-in/out
- **Lexical/change:** diff size, AST edit types, identifier overlap, embedding similarity of changed code vs candidate (optional)
- **Historical:** co-change PMI/conditional prob, recency-weighted counts, burstiness
- **Ownership:** author concentration, author overlap with \(\Delta\) authors
- **Test:** covers edge, historical fail rate of test, recency of failures
- **Temporal:** age of entity, churn rate, days since last edit
- **Runtime:** deferred

## Representation comparison

| Option | Pros | Cons | Verdict |
| --- | --- | --- | --- |
| A. Tabular | Strong baselines, interpretable, fast | Limited multi-hop reasoning | **Required** (XGBoost/logreg ladder) |
| B. Dependency graph | Natural for structure | Ignores history unless featurized | **Required** substrate |
| C. Heterogeneous graph | Typed relations match software | Complexity; easy to overfit | **Use if** tabular+homo graph insufficient |
| D. Temporal graph | Models evolution | Heavy; needs proof of need | **Conditional** after C/B |
| E. Bipartite change-candidate | Directly matches ranking | Must still encode repo context | Attractive for query-conditioned models |

## Decision

**Canonical store:** relational tables (Parquet/DuckDB/PostgreSQL)-entities, edges, features, commits.  
**Model views derived as needed:**
1. Tabular candidate-change feature rows (default)
2. Homogeneous projection for message passing
3. Heterogeneous graph only if justified by ablation
4. Query-conditioned bipartite or starred graph: changed nodes ↔ candidates

Do **not** require Neo4j for research correctness.



# 7. Baseline Ladder

| ID | Baseline | Hypothesis tested | Why necessary | If it wins | In final paper? |
| --- | --- | --- | --- | --- | --- |
| B0 | Random / popularity | Sanity | Calibration of metrics | Data bug | Yes (appendix) |
| B1 | Frequency | “Hot files/tests fail often” | Strong naive prior | History of failures dominates | Yes |
| B2 | Direct deps | Local structure suffices | Industry default | ML unnecessary for neighbors | Yes |
| B3 | Transitive k-hop | Reachability ≈ impact | Classic CIA | Structure ceiling high | Yes |
| B4 | Historical co-change | Evolution beats structure | Core scientific foil | Coupling is main signal | Yes |
| B5 | Structure∪history heuristics | Simple fusion | Often hard to beat | Complex models unjustified | Yes |
| B6 | Logistic regression | Linear signal | Interpretable floor | Features ~ linearly separable | Yes |
| B7 | Gradient boosting (XGBoost/LightGBM) | Nonlinear tabular | **Critical** | Featurization > architecture | **Yes, starring role** |
| B8 | MLP on same features | Soft nonlinear | Neural baseline without graph | Graph inductive bias useless | Yes |
| B9 | GNN (e.g., GraphSAGE/GAT) | Relational MP helps | Test graph hypothesis | Proceed to temporal/query models | Yes |
| B10 | Temporal / query-conditioned GNN | Time + change conditioning | Research ceiling | Justifies ambitious model | Yes if built |
| B11 | LLM ranker (few-shot / RAG) | Code LLM knows impact | Fashion control | Redefine product; still keep evidence ML | Optional, limited sample |

**Do not assume GNN wins.** Beating B7 is the bar for claiming relational deep learning value.



# 8. Modeling Strategy

## Conditioning information

Model must condition on: \(\Delta\) (what changed), candidate \(c\), and \(R_T\) context (structure, history ≤ T, tests ≤ T).

## Prediction level

**Candidate scoring / ranking** (node-level w.r.t. query), not graph-level classification.

## Diff representation

Yes-explicitly. Encode changed entities + edit features; do not only embed “repository fragility” independent of \(\Delta\).

## Interaction mechanism

Changed entities act as **query seeds**:
- Feature path: reachability/co-change stats from seeds to \(c\)
- Graph path: seed-conditioned message passing / attention from seeds

## Query-conditioned?

**Yes** for any model beyond pure heuristics. Impact is not an intrinsic node property.

## Temporal information

- As features (decayed counts, age, churn) first
- As sequence over snapshots only if features fail

## History encoding

Offline aggregated tensors/tables joined at train/inference time; avoid raw commit sequences initially.

## Message passing / attention / sequences / code embeddings

| Technique | Default |
| --- | --- |
| Message passing | Only after B7/B8 ceiling |
| Attention (query-candidate) | Preferred GNN alternative if building neural relational model |
| Sequence models over commits | Low priority |
| Code embeddings | Optional lexical channel; ablate; watch leakage/cost |

## LLM value

Explanation and evidence synthesis only (§17)-not core \(\hat{p}\).

## Model progression

1. **Simplest credible:** B5 heuristics + B7 gradient boosting on candidate-change features (including reachability + co-change + test graph features).
2. **Strongest practical:** Calibrated GBDT or MLP ensemble with rich features + abstention; ship this if it wins.
3. **Ambitious research:** Query-conditioned heterogeneous/temporal graph model with shared encoder and separate T3/T4 heads.

**Promotion rules:**
- Move to neural/GNN only if ≥ statistically meaningful gain on Bench-Core cross-repo for T3/T4 over B7.
- Move to temporal graph only if non-temporal GNN gains over B7 *and* time-ablation shows residual temporal signal.
- Otherwise ship GBDT + evidence engine as the flagship model with an honest finding.



# 9. Experiment Matrix

| Exp | Hypothesis | Setup | Metric | Expected interpretation | Design-changing result |
| --- | --- | --- | --- | --- | --- |
| E1 Structure | Reachability predicts I3 | B2/B3 vs B0/B1 | PR-AUC, R@K | Structure has signal but low recall for hidden coupling | If B3 ≈ oracle, abandon ML |
| E2 History | Co-change adds signal | B4/B5 vs B3 | ΔPR-AUC | History captures latent coupling | If no gain, drop historical GNN path |
| E3 Tests | Test graph features help T3/T4 | +test features | T3/T4 metrics | Direct label alignment | If no gain, fix label pipeline first |
| E4 Ownership | Ownership helps | +ownership | Δ metrics | Org signal weak/strong | Drop if ≈0 |
| E5 Lexical | Diff/code similarity helps | +embeddings | Δ metrics | Semantic edits matter | Keep only if > cost threshold |
| E6 Temporal feats | Recency/churn matter | +temporal | Δ metrics | Fresh code riskier | Encode as features; skip temporal GNN if enough |
| E7 Runtime | Traces help dynamic dispatch | public-artifact subset | stratified R@K | Helps only dynamic subset | Implement runtime only if stratified gain large |
| E8 Architecture | GNN > GBDT | B9 vs B7 | cross-repo PR-AUC | Inductive relational bias | If GBDT wins, freeze GBDT as primary |
| E9 Uncertainty | Abstention improves selective risk | calibration + coverage curves | Risk-coverage | Useful product behavior | If useless, don’t advertise abstain |
| E10 Cross-repo | Generalization possible | repo-disjoint | PR-AUC gap | Within-repo ≫ cross-repo expected | If gap catastrophic, prioritize per-repo adaptation |
| E11 Scale | Systems feasible | size sweep | latency/memory | Interactive updates possible | If incremental fails, redesign storage |

Ablations: remove one feature family at a time from best practical model; report deltas with bootstrap CIs.



# 10. Metrics

## Predictive (imbalanced)

| Metric | Use |
| --- | --- |
| Precision@K / Recall@K | Primary product view (K∈{1,3,5,10,20}) |
| PR-AUC | Primary threshold-free ranking quality |
| NDCG@K | Graded relevance if multi-tier labels |
| F1 / P / R at tuned threshold | Secondary; threshold tuned on val only |
| ROC-AUC | Secondary only; imbalance-aware interpretation |
| MRR | If single most-critical test/component matters |

**Do not** lead with accuracy.

## Calibration / uncertainty

| Metric | Use |
| --- | --- |
| Brier score | Probability quality |
| ECE + reliability diagrams | Calibration |
| Selective prediction risk-coverage | Abstention |

## Systems

| Metric | Use |
| --- | --- |
| Indexing throughput (entities/s) | Ingestion |
| Incremental update latency | Edit loop |
| Prediction latency p50/p95 | IDE UX |
| Peak memory | Feasibility |
| Artifact size on disk | Reproducibility cost |



# 11. Uncertainty and Abstention

**Yes-the system may say “Insufficient evidence.”**

## Design

1. **Confidence:** calibrated \(\hat{p}\) plus uncertainty \(u\) (ensemble variance or conformal-style nonconformity).
2. **Calibration:** isotonic / Platt on validation; report ECE before/after.
3. **Selective prediction:** abstain if \(u > \tau_u\) or \(\max(\hat{p},1-\hat{p}) < \tau_c\) or evidence count < \(\tau_e\).
4. **Thresholds:** chosen on val for target coverage (e.g., answer on 60% of queries).
5. **Evaluation:** risk-coverage curves; never tune \(\tau\) on test.

Cold-start entities (new files, sparse history) should default toward abstain + structural fallback listing.



# 12. Evidence Engine

## Structured evidence object (per candidate)

```json
{
  "candidate_id": "...",
  "task": "T4",
  "p_hat": 0.81,
  "uncertainty": 0.22,
  "abstain": false,
  "evidence": [
    {"type": "structural_path", "weight": 0.18, "detail": {"path": ["a","b","c"], "hops": 2}},
    {"type": "historical_cochange", "weight": 0.31, "detail": {"count": 8, "pmi": 1.2, "last_days": 40}},
    {"type": "test_link", "weight": 0.19, "detail": {"tests": ["test_pay"], "fail_rate_hist": 0.04}},
    {"type": "ownership", "weight": 0.04, "detail": {"overlap": 0.7}},
    {"type": "change_similarity", "weight": 0.09, "detail": {"cosine": 0.62}},
    {"type": "coverage", "weight": 0.05, "detail": {"line_cov": 0.41}}
  ],
  "evidence_source": {
    "model_derived": ["weight"],
    "retrieved": ["detail"]
  }
}
```

## Model-derived vs retrieved

- **Retrieved:** paths, counts, coverage numbers, ownership stats (deterministic queries).
- **Model-derived:** contribution weights / attributions (feature importances, attention, or Shapley-style on tabular model).

LLM consumes this JSON only; must not invent edges or counts.



# 13. System Architecture

## Pipelines (separated)

```text
OFFLINE:  clone → snapshot → parse → graph → history index → label → splits → train → eval
ONLINE:   index repo → watch diff → incremental update → predict → evidence → (LLM) → IDE/API
```

## Components and justification

| Component | Why |
| --- | --- |
| Git worktree / object store | Snapshot truth |
| tree-sitter parser | Entity/edge extraction |
| Feature/history indexer | Train + serve parity |
| DuckDB/Parquet (+ optional PostgreSQL) | Analytical store; reproducible benches |
| Training jobs (Python) | Offline ML |
| FastAPI inference | Thin predict/evidence API |
| VS Code extension | Developer loop |
| Optional LLM service | Explanation only |
| Docker Compose | Repro of API+DB |

## Technology decisions

| Tech | Decision |
| --- | --- |
| PostgreSQL | **Optional** for online metadata; Parquet/DuckDB sufficient for bench |
| Neo4j | **No** for v1; revisit only if graph query product needs it |
| Redis | **No** unless measured cache miss pain |
| Object storage / S3 | Optional for large artifacts; local disk fine first |
| Queues | Only if async indexing of large repos needs it |
| Lambda / API Gateway / K8s / AWS-heavy | **No** |
| Docker | **Yes** for repro |
| Caching | Process-local + on-disk feature cache; justify Redis later |



# 14. Incremental Processing

```text
Initial index → entity/edge/feature tables + embedding cache
Developer edits function → parse delta → invalidate entity + 1-hop dependents
Recompute local features → update coupling queries as needed
Predict on candidate frontier (seeds ∪ k-hop ∪ top historical partners)
```

| Concern | Design |
| --- | --- |
| Invalidation | Content-hash per file; entity IDs stable via qualified names + file |
| Propagation | Dirty set = changed ∪ structural neighbors ∪ tests linked |
| Cache | Memoize reachability from seeds; LRU on candidate scores |
| Graph updates | Edge table surgery, not full rebuild |
| Embeddings | Re-embed changed entities only |
| Consistency | Generation counter; predictions stamped with index gen |
| Failure recovery | Rebuild file subtree on checksum mismatch |

### Systems benchmarks

| Repo size | Measure |
| --- | --- |
| ~1k / 10k / 100k files | cold index time, incremental edit latency, predict p95, RSS memory, disk |



# 15. Scale Targets (realistic)

| Target | Feasibility | Measure |
| --- | --- | --- |
| 10k files | Required | Full online path |
| 100k files | Stretch systems goal | Index + incremental |
| ~1M entities | Stretch | Memory + sharding of feature tables |
| Multi-million edges | Expected on Django-scale | Storage + neighbor sampling |
| Years of history | Required (3-10y) | History index build time |

Student-feasible flagship: **solid at 10k-50k files**, credible demo at Django-class repo, honest limits documented beyond that.



# 16. VS Code Experience (minimum useful)

```text
Edit / save / command “SCIA: Analyze Impact”
→ changed entities
→ ranked impacted tests + components
→ probability + confidence/abstain
→ expandable evidence
→ optional “Explain” (LLM)
```

**Show:** ranked list, paths, co-change counts, linked tests, abstain reason.  
**Omit:** 3D graphs, heatmaps-as-product, team dashboards, risk gauges, file poetry summaries, always-on keystroke spam (debounce / on-command first).



# 17. LLM Role

Predictive core **must work with LLM disabled**.

| Option | Verdict |
| --- | --- |
| No LLM | Default until explanation UX needed |
| LLM explanation | **Narrowest defensible yes** - render evidence JSON |
| LLM retrieval UI | Optional NL query over evidence store |
| LLM evidence synthesis | Allowed only if faithfulness checks pass |
| LLM as predictor | **No** for core scores |

**Inclusion experiment:** human preference / comprehension study or faithfulness rate (claims supported by evidence JSON). If faithfulness < threshold, keep raw evidence UI only.



# 18. Failure Analysis Taxonomy

| Failure mode | Analysis method |
| --- | --- |
| Dynamic dispatch / getattr | Stratify by duck-typing patterns |
| Reflection / plugins | Entry-point graphs missing |
| Weak tests | Correlate miss rate with coverage |
| Hidden coupling | Co-change+/structure− cases |
| Generated code | Path heuristics audit |
| Config dependencies | Config-edge absence study |
| External services | Out-of-repo effects |
| Architectural boundaries | Package-level confusion matrix |
| Unusual refactors | Tagged subset |
| Sparse history / new components | Cold-start metrics |
| Repo-specific patterns | Cross-repo gap analysis |

Deliverable: failure notebook + quantitative strata tables + 10-20 worked qualitative case studies-not screenshots alone.



# 19. Surprising Result Targets

| # | Hypothesis | Why interesting | Experiment | Surprising | Boring | System change |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | History ≫ structure for I3 | Challenges CIA orthodoxy | E1-E2 | Large gap | Structure wins | Emphasize coupling index |
| 2 | GBDT ≥ GNN cross-repo | Challenges graph narrative | E8/E10 | GBDT wins cross-repo | GNN wins big | Ship GBDT |
| 3 | GNN wins only cross-repo | Inductive bias story | E8×E10 | Interaction effect | Flat | Dual models |
| 4 | Test features dominate | Labels align to tests | E3 | Structure/history redundant for T3 | Small gain | Test-graph-first product |
| 5 | Abstention recovers trust | Selective prediction | E9 | Big risk drop @80% cov | No change | Promote abstain UX |
| 6 | Ownership ≈ 0 | Org signals overrated | E4 | Near-zero | Strong | Drop ownership |
| 7 | Embeddings hurt OOD | Lexical overfit | E5×E10 | Negative transfer | Mild gain | Within-repo only |
| 8 | Hidden coupling subset is where ML wins | Residual value of ML | strata | ML≈heuristics on reachable set | ML wins everywhere | Hybrid router |
| 9 | Per-repo finetune closes gap | Adaptation necessary | E10 variant | Huge lift | None | Offer local calibrate |
| 10 | Runtime helps only dynamic subset | Justifies runtime work narrowly | E7 | Stratified-only gain | Global gain/none | Conditional runtime |



# 20. What “10/10” Means - Quality Gates

| Category | Minimum | Strong | Exceptional |
| --- | --- | --- | --- |
| Research | Clear RQ + honest labels | Cross-repo + ablations + surprising finding candidate | Publishable SCIB + robust finding |
| Systems | Works on medium repo | Incremental indexing benchmarks | 100k-file credible path |
| ML | Beats structure baselines | Beats GBDT or explains why not | Query-conditioned model with gains |
| Data | 5+ repos gold/silver labels | Bench-Core complete + versioned | Bench-Full + held-out surprise repos |
| Evaluation | Temporal split metrics | +calibration +failure strata | Pre-registered splits + CIs |
| Engineering | Tests for leakage invariants | CI + typed core + docker repro | Perf regression budgets |
| DX | VS Code ranked impact + evidence | Abstain + command UX | Faithful optional explanations |
| Reproducibility | One-command bench subset | Full metric tables regenerable | External repro by stranger |
| Documentation | Method + limits | Leakage + label tiers | Research findings section with negatives |



# 21. Final Build Order (dependency graph)

| Step | Objective | Prerequisite | Deliverable | Validation | Kill criterion |
| --- | --- | --- | --- | --- | --- |
| 1 | Freeze task defs T3/T4/T2 | - | This spec approved | Review sign-off | Ambiguous labels remain → stop |
| 2 | Tiny synthetic fixture repo | 1 | End-to-end sample schema | Unit tests | Schema unstable |
| 3 | Snapshot+parse one real repo | 2 | Entity/edge tables | Parse coverage ≥ threshold | Unparseable → change repo |
| 4 | Label pipeline I3 silver/gold | 3 | Labeled tiny bench | Manual audit 50 samples | Label noise intolerable |
| 5 | Deterministic baselines B0-B4 | 4 | Metrics v0 | Beats random | If labels random-like → fix labels |
| 6 | Expand Bench-Core | 5 | Versioned dataset | Split auditor passes | Can’t find test signal → narrow to T2+structure only (downgrade ambitions) |
| 7 | Tabular features + B6/B7 | 6 | GBDT results | > B5 | If no ML gain, ship heuristics + systems only |
| 8 | Calibration + abstain | 7 | ECE + coverage curves | Reliability useful | If useless, drop claims |
| 9 | Cross-repo eval | 7 | Generalization report | Gap quantified | - |
| 10 | GNN/query model | 7-9 | B9/B10 results | ≥ meaningful gain or abort | **No gain → do not build temporal GNN product path** |
| 11 | Evidence engine | 7 | JSON evidence | Faithfulness checks | - |
| 12 | Incremental indexer + API | 3,7 | Systems bench | Latency targets on 10k files | If must full-rebuild always, redesign storage |
| 13 | VS Code MVP | 11-12 | Extension | Dev workflow demo | - |
| 14 | Failure analysis | 9-10 | Taxonomy report | Strata tables | - |
| 15 | LLM explain (optional) | 11 | Toggleable explain | Faithfulness gate | Fail gate → omit LLM |
| 16 | Bench-Full + surprise repos | 9 | Final tables | Locked test | - |
| 17 | Public artifact polish | 16 | README+repro | Stranger can run subset | - |



# 22. Repository Structure (monorepo)

```text
scia/                      # or repo root with package name scia
  README.md
  pyproject.toml
  configs/                 # experiment + data configs
  schemas/                 # sample/evidence JSON schemas
  src/scia/
    parse/                 # tree-sitter extraction
    graph/                 # tables → edges/graphs
    features/              # feature families
    history/               # co-change indexing
    labels/                # I1-I4 labelers
    models/                # baselines + ML
    calibrate/             # calibration/abstention
    evidence/              # evidence assembly
    index/                 # incremental indexer
    serve/                 # FastAPI
  bench/
    scib/                  # Software Change Impact Benchmark builders + manifests
    splits/
  experiments/             # runnable experiment entrypoints
  scripts/                 # data acquisition helpers
  tests/
  extension/               # VS Code extension (TypeScript)
  docker/
  docs/                    # user/research docs (public)
  ref_docs/                # design freeze docs (this)
```

No cloud-provider folders. No dashboard app folder in v1.



# 23. Engineering Quality Gates

Must be true before “complete”:

- Type checking (mypy/pyright on core) + lint
- Unit tests: parsers, feature cutoffs, split auditor, labelers
- Integration: tiny repo → metrics
- E2E: index → predict → evidence JSON
- Deterministic experiment seeds + locked configs
- CI (GitHub Actions): tests + leakage invariants + smoke bench
- Docker Compose for API (+ optional DB)
- Config via typed files (no hidden globals)
- Structured logging
- Hard failures on temporal cutoff violations
- Benchmark scripts producing tables/figures
- Experiment tracking: simple `experiments/runs/` JSONL or MLflow-light-not mandatory SaaS
- Documentation: methodology, limits, repro

Substance > ceremony: no Kubernetes, no coverage theater without label audits.



# 24. Final GitHub Artifact

Public repo must contain:

1. **README** - problem, RQ, results teaser, quickstart, limits (not screenshot-first)
2. Architecture diagram (systems + offline bench)
3. Benchmark docs (SCIB methodology)
4. Reproducibility instructions (CPU-feasible subset)
5. Experiment tables (within-repo, cross-repo, ablations, calibration)
6. Dataset methodology + repo pins
7. Leakage methodology + auditor
8. Model docs (what won / what lost)
9. Failure analysis
10. Demo GIF/video of VS Code flow (secondary)
11. Performance benchmarks (index/incremental/predict)
12. Limitations (causal honesty, label noise, Python-first)
13. Research findings (including negative results)

README hook for sophisticated readers: lead with **temporal evaluation + cross-repo generalization + baseline ladder**, not “AI blast radius.”
