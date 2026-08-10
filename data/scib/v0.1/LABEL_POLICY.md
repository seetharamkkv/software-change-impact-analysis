# SCIB v0.1 label policy

## Synthetic fixture (`synthetic/`)

| Task | Tier | Source |
| --- | --- | --- |
| T3 | **gold** | Known behavioral failure (`test_login_ok`) after authenticate break |
| T4 | gold | `tests` edges from failing tests at parent |
| T1 | gold | k-hop reachability |

This is the clean behavioral sandbox.

## Requests slice (`requests/`)

| Task | Tier | Source |
| --- | --- | --- |
| T1 | gold | k-hop reachability |
| T2 | bronze | Future path co-change (next 5 commits) |
| T3 | **gold (mutation)** or bronze proxy | See below |
| T4 | gold/silver from T3, else fallback | Derived |

### T3 details (requests)

1. **Production-overlay replay** — apply child production files onto parent; run offline pytest suite; new failures = gold. Rare on green mainline.
2. **Import-break mutation gold** — break changed production modules with `SCIA_MUTANT`; confirm suite crash; map impacted tests via import/`tests` edges. **Primary positive source in v0.1** (15/30 samples).
3. **Bronze static proxy** — if no mutable production paths (version/setup-only commits).

### Caveat

Mutation-gold T3 positives are **behaviorally validated** (suite breaks) but **structurally mapped**. Do not interpret B2≈0.98 on requests T3 as a solved learning problem.

## Promotion path (optional later)

- Silver: CI results at child SHA  
- Gold behavioral (non-mutation): parent vs child pytest with failing tests on real regressions / failed CI commits  
