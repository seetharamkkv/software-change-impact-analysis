# SCIB v0.1 — `psf/requests` slice

| Field | Value |
| --- | --- |
| Repo | `psf/requests` @ `data/repos/requests` |
| Config | `configs/repos/requests.yaml` |
| Samples | 30 (`samples/*.json`) |
| Snapshots | `snapshots/<parent_sha12>/` (entities/edges parquet) |
| Manifest | `manifest.json` |

## Label policy (read this)

| Task | Tier | Meaning |
| --- | --- | --- |
| T1 | gold | Deterministic k-hop structural reachability at parent |
| T2 | bronze | Observational co-change in next 5 commits (not behavioral) |
| T3 | **bronze proxy** | Static test↔changed linkage at \(T\) — **NOT observed failures** |
| T4 | **bronze proxy** | Derived from T3 proxy / changed seeds |

**Do not claim behavioral impact prediction results from T3/T4 in this slice.**  
Gold/silver T3 (pytest replay or CI@SHA) is required before behavioral claims.

## Reproduce

```bash
python scripts/build_requests_slice.py
python scripts/run_requests_baselines.py
python scripts/build_audit_pack.py
```

## Baseline summary (summary)

See `experiments/baselines/requests_baselines.json`.

Expected sanity: **T1 / B3_khop mean PR-AUC ≈ 1.0** (labels defined by the same reachability).
