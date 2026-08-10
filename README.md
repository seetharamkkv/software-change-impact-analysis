# Software Change Impact Analysis (SCIA)

**SCIA** ranks which software components a proposed change is likely to affect, using only information available at repository time T.

**Benchmark:** Software Change Impact Benchmark (SCIB) v0.2  
**Language:** Python  
**Locked results:** `experiments/results/` (index: `experiments/results/scib_v0.2.json`)

This repo is a research evaluation stack: temporally valid labels and features, tabular ranking models, calibration/abstention, structured evidence, plus a local FastAPI demo and a thin VS Code client. The numbers under `experiments/results/` are the product; the API/UI show the same pipeline end-to-end.

## Problem

Given a change set at time T, practitioners want to know which tests and components are likely impacted. Common approaches fail in different ways:

1. Static reachability finds graph neighbors, not what will actually co-evolve or fail.
2. Fused "risk" scores mix structural, historical, and behavioral notions into one opaque number.
3. ML on repositories often leaks the future through history features, snapshots, or labels.

SCIA separates those notions and evaluates them under a hard temporal rule: features and snapshots may use only information at or before T; labels may use post-T outcomes.

## Approach

```text
Offline                              Online
clone / snapshot @ T                 working tree / named Delta
parse (tree-sitter) -> entities      incremental index update
history <= T                         frontier expansion
labels (post-T allowed)              score + calibrate / abstain
feature matrix <= T                  structured evidence JSON
train / eval                         local API + VS Code client
```

**Tasks (evaluated separately):**

- T1: structural reachability (definitional baseline; not a learned target with reachability features)
- T2: near-future co-change ranking (observational bronze; main ML tables)
- T3: test-failure impact (fault-injection and synthetic behavioral tracks; mutation mapping is comparison-only)
- T4: non-test components implicated via failing tests

**Modeling:** heuristic baselines, logistic regression, histogram gradient boosting, with validation-tuned abstention and isotonic calibration. A GNN was not promoted.

**Leakage controls:** parent snapshots, fail-closed history SHA cutoffs, feature allowlisting, forbidden label keys, and automated leakage tests (`tests/test_leakage_invariants.py`). Detail: `ref_docs/LEAKAGE.md`.

## Architecture

```text
                 Delta (changed paths)
                         |
                         v
              Repo index (cold or incremental)
                         |
          +--------------+--------------+
          |              |              |
     structure       history        test links
      (k-hop)       (co-change)     (tests edges)
          |              |              |
          +--------------+--------------+
                         |
                 candidate feature matrix
                         |
              LogReg / GBDT / heuristic score
                         |
            calibrated p_hat + abstain policy
                         |
              evidence bundle (retrieved facts
              + model-derived attributions)
                         |
              FastAPI /analyze  ->  VS Code client
```

Stack: Python, tree-sitter, Parquet, scikit-learn, FastAPI, optional Docker, VS Code extension in `vscode-scia/`.

## Corpora (SCIB v0.2)

```text
repo                 samples   role
psf/requests            30     core (+ fault-injection T3)
pallets/flask           17     core
encode/httpx            25     core
pallets/click           17     surprise holdout (no model selection)
synthetic behavioral     5     behavioral T3 sandbox
```

## Results (locked numbers)

Full tables: `experiments/results/`. Reproduce commands below rewrite those JSON files.

### Within-repo T2 (`psf/requests`, temporal test)

```text
model              PR-AUC
B5 heuristic         0.53
B6 LogReg            0.73
B7 HistGBDT          0.64
```

Under a temporal protocol on requests, tabular models improve co-change ranking versus heuristic fusion. This is a within-repo result on a 30-sample slice with a small test fold.

File: `experiments/results/within_repo_t2.json`

Calibration (T2 requests): ECE about 0.35 before isotonic validation calibration, about 0.24 after.

### Cross-repo T2 (LogReg PR-AUC)

```text
train\test     requests  flask  httpx  click*
requests            -    0.11   0.34   0.07
flask            0.62      -    0.43   0.08
httpx            0.47   0.16      -    0.08
click            0.42   0.15   0.21     -
```

`*` holdout column: transfers to click are about 0.07 to 0.08.

Within-family transfer can be moderate (flask->httpx 0.43; httpx->requests 0.47). requests->flask stays hard (0.11). Holdout click is near floor. The gap is part of the reported result.

File: `experiments/results/cross_repo_t2.json`

### Behavioral T3 (non-circularity)

```text
track                         P(y=1 | k1=0)
mutation-gold (comparison)           0.00
requests fault-injection             0.40
synthetic behavioral                 0.50
```

Mutation-mapped T3 is structurally circular and is kept only for comparison. Fault-injection and synthetic behavioral labels produce positives outside 1-hop structure. These tracks use constructed labels, not mined CI-red failures at organizational scale.

File: `experiments/results/behavioral_t3.json`

### Seed hygiene (production seeds vs all seeds)

LogReg T2 PR-AUC deltas after dropping non-production-only changes:

```text
corpus      all -> prod     delta
flask      0.13 -> 0.17    +0.043
requests   0.73 -> 0.63    -0.105
httpx      0.47 -> 0.47     0.000
```

Seed hygiene changes conclusions. On flask PR-AUC rises (docs/examples-style seeds removed). On requests PR-AUC falls after removing easier rows. It is not a universal score boost. NDCG@K and bootstrap CIs are in the same artifact.

File: `experiments/results/seed_hygiene_metrics.json`

### Systems latency

```text
scale                         cold      inc p50   inc/cold
real library checkouts
  (~56-83 .py files)        1.5-7s     0.14-0.45s  0.04-0.13
synth ~10k files              244-257s   1.2-4.6s   0.005-0.019
```

Single-file incremental update is much cheaper than cold reindex. Real SCIB subject checkouts used for ML are small; the 10k row is the medium-scale systems stress point. Wall-clock varies by machine.

File: `experiments/results/systems_latency.json`

### Evidence faithfulness

```text
bundles audited (top-K=10)                 50
retrieved-item match vs feature matrix   1.000
structural BFS spotcheck                 1.000
```

Retrieved evidence fields match the matrix/graph used for scoring. LLM explanation is not shipped; structured evidence is the interface.

File: `experiments/results/evidence_faithfulness.json`

Per-sample bundle dumps are written locally under `experiments/results/evidence_bundles/` when you reproduce the audit (gitignored).

## What the numbers support

1. Temporally valid within-repo co-change ranking can improve with tabular models on requests (0.53 -> 0.73 PR-AUC).
2. That lift does not automatically transfer; holdout and requests->flask results document the gap.
3. Behavioral T3 can be labeled without forcing all positives into 1-hop structure.
4. Evaluation hygiene (seed filters, NDCG, bootstrap CIs) changes conclusions and should be reported.
5. Incremental indexing sustains interactive update costs relative to cold reindex, including at synth 10k.
6. Evidence can be audited for faithfulness without an LLM.

## What the numbers do not support

1. Blanket cross-repository generalization of the requests lift.
2. Treating mutation-gold T3 near-perfect scores as solved behavioral test prediction.
3. Equating observational T2 co-change with causal production CI impact.
4. Claiming medium scale on real SCIB checkouts without citing the synth 10k systems row.
5. Claiming a GNN win (not earned; not shipped).
6. Claiming LLM explanations (not shipped).
7. Treating T1 ML with reachability features as a meaningful learned task (T1 is definitional).

## Scope notes

The evaluation protocol, baselines, negatives, calibration/abstention, and JSON artifacts are the core of the work. The API and VS Code client are a local demo of the same stack; they are not a substitute for the numbers.

Batch training platforms, distributed serving, search/recommendation stacks, and modality-specific systems are outside this repository.

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev,serve]"
pytest -q

python -u scripts/run_within_repo_eval.py
python -u scripts/run_cross_repo_eval.py
python -u scripts/run_behavioral_t3_eval.py
python -u scripts/run_seed_hygiene_eval.py
python -u scripts/run_systems_eval.py
python -u scripts/run_evidence_audit.py

python scripts/serve_api.py
```

Optional: set `SCIA_PYTHON` to pin the interpreter used for pytest replay labeling. Default is `sys.executable`.

### Local API

- Health: `http://127.0.0.1:8080/health`
- Docs: `http://127.0.0.1:8080/docs`
- Auth: set `SCIA_API_TOKEN` and send `Authorization: Bearer <token>`. On localhost, `serve_api.py` allows anonymous mode unless a token is set.
- Repo sandbox: `SCIA_REPO_ROOTS` (path-separator list). Default is the project root.
- Model dir is server-only via `SCIA_MODEL_DIR` (clients cannot supply a pickle path).

### Subject repositories (gitignored)

```bash
mkdir -p data/repos
git clone https://github.com/psf/requests.git data/repos/requests
git clone https://github.com/pallets/flask.git data/repos/flask
git clone https://github.com/encode/httpx.git data/repos/httpx
git clone https://github.com/pallets/click.git data/repos/click
```

Build slices with `scripts/build_requests_slice.py`, `scripts/build_flask_slice.py`, and `scripts/build_repo_slice.py` plus configs under `configs/repos/`.

### VS Code client

1. Start `python scripts/serve_api.py`
2. Install the extension from `vscode-scia/`
3. Open a subject repo (for example `data/fixtures/synthetic_repo`)
4. Command Palette: **SCIA: Analyze Impact**
5. Pick the changed `.py` file
6. If the server uses a token, set `scia.apiToken` in VS Code settings

Docker: `docker compose up --build`

## Results layout

```text
experiments/results/
  scib_v0.2.json
  within_repo_t2.json
  cross_repo_t2.json
  behavioral_t3.json
  seed_hygiene_metrics.json
  systems_latency.json
  evidence_faithfulness.json
```

Internal design notes live under `ref_docs/`. Public discussion of claims belongs in this README and the locked JSON under `experiments/results/`.

## Future work

1. Expand real corpora beyond four libraries while keeping the surprise-holdout protocol.
2. Stronger behavioral T3 from CI-red mining when Actions access is available.
3. Deeper transfer and representation work aimed at the measured cross-repo gap.

## License

MIT (see `pyproject.toml`). Upstream subject repos retain their own licenses; clones are not redistributed here.
