# SCIB Leakage Methodology (benchmark setup)

## Principle

For a sample at parent commit \(T\), **features and snapshots may only use information available at or before \(T\)**. Labels may use post-\(T\) outcomes. The model must never see label fields as inputs.

## Pathways and controls

| Source | Prevention | Verification |
| --- | --- | --- |
| Future history in features | `HistoryIndex.assert_no_future` / cutoff | `tests/test_leakage_invariants.py` |
| Snapshot built on child tree | `build_snapshot(repo, parent_sha)` | Parent/child `tree_hash` must differ when code changed; sample stores parent paths |
| Label columns in features | Forbidden key set | `assert_feature_allowlist` |
| Commit messages as features | Excluded from v1 feature allowlist | Documented; allowlist test |
| Train/test repo contamination | Split auditor (later) | later splits |

## Synthetic fixture

The synthetic sample uses **known gold T3 labels** from the fixture definition (not model features). Parent snapshot tables are written under the parent SHA directory only.

## Rule for contributors

If a change makes a leakage test fail, **fix the pipeline** — do not delete the test.
