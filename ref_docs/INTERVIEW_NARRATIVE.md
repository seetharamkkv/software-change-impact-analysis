# Interview notes (private)

Not part of the public front door. Align claims with root `README.md` and `experiments/results/scib_v0.2.json`.

## 30-second summary

SCIA ranks components likely impacted by a code change under a temporal protocol. Main results: within-repo tabular lift on co-change, a measured cross-repo and holdout gap, behavioral T3 labels that are not structure-circular, structured evidence without an LLM, and incremental indexing much cheaper than cold reindex at synth 10k scale.

## Outline

1. Problem: structural graphs are not behavioral impact; co-change is not causality
2. Labels: T1 to T4 separated; T2 for ML tables; behavioral T3 for science
3. Leakage: parent snapshots, history cutoffs, allowlisted features, auditor tests
4. Models: heuristics to LogReg/GBDT; GNN not promoted
5. Positive: requests T2 LogReg 0.53 to 0.73; behavioral T3 P(y=1|k1=0) 0.40 / 0.50
6. Negative: requests to flask about 0.11; click holdout about 0.07 to 0.08; seed hygiene can lower PR-AUC
7. Systems and evidence: synth 10k inc/cold 0.005; evidence audit 50 bundles at 1.0; no LLM Explain

## One-line result

Within-repo co-change ranking improves with tabular models on `requests`, but that lift does not transfer to the surprise holdout (`click` near floor) and stays hard on `flask`.

## Resume bullets

- Built SCIB v0.2: temporally constrained change-impact benchmark with leakage controls, four real Python corpora plus surprise holdout (`click`), and separated T1 to T4 labels.
- Within-repo T2 on `psf/requests`: heuristic PR-AUC about 0.53 to LogReg about 0.73; cross-repo and holdout collapse (requests to flask about 0.11; to click about 0.07).
- Behavioral T3 via fault-injection and synthetic labels (P(y=1|k1=0) about 0.40 / 0.50); mutation-gold kept as comparison only.
- Seed hygiene changes conclusions (flask up, requests down); NDCG@K and bootstrap CIs in JSON artifacts.
- Incremental indexing and structured evidence (50-bundle faithfulness audit at 1.0); FastAPI and VS Code client; systems benches through synth about 10k.

## Likely questions

| Question | Answer |
| --- | --- |
| T3 near 1.0 means tests are solved? | That was mutation-gold (comparison only). Behavioral tracks are reported; P(y=1|k1=0) > 0. |
| Why no GNN? | No earned residual after LogReg/GBDT and protocol fixes. |
| Co-change is not impact | Agreed. T2 is observational. |
| Does it generalize? | Within-repo yes on requests T2; cross-repo mixed; holdout click near floor. |
| Did seed filtering inflate scores? | No. Requests PR-AUC fell by about 0.105. |
| Where is the LLM explainer? | Not shipped. Structured evidence is the interface. |
| Is 60 files medium scale? | No for the ML corpora. Cite synth 10k for systems scale. |

## How to present it

For research-oriented interviews, lead with protocol, numbers, and negative results. Mention the API/VS Code client as the runnable surface of the same system.
