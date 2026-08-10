# SCIA feature allowlist

Pointwise rows are `(sample_id, candidate_entity, y)` with features from parent snapshot R_T and history t <= T only.

## Groups

`structure`: `reachable_k1/2/3`, `min_hops`, `cand_deg`, `seed_max_deg`, `same_path`, `same_dir`, `n_seeds`, `n_changed_paths`, `cand_in_changed_paths`, `seed_overlap_name`

`history`: `cochange_count`, `cochange_cond`, `cochange_recency_days`, `path_churn`

`test`: `is_test`, `tests_edge_to_seed`, `n_tests_edges`

Source of truth: `src/scia/features/matrix.py` (`FEATURE_ALLOWLIST`, `FEATURE_GROUPS`).

## Forbidden

Anything in `FORBIDDEN_FEATURE_KEYS` (`src/scia/features/temporal.py`): post-T labels, future fails, child-commit artifacts.

## Deferred

Ownership and lexical/embedding features remain out of the reported matrix until a clear residual justifies them.
