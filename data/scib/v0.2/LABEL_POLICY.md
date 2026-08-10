# SCIB v0.2 label policy (eval tracks)

v0.1 mutation-gold remains under `data/scib/v0.1/` for comparison.  
v0.2 adds **behavioral** tracks that do not use structural mapping for T3 positives.

## Tracks

| Track | Path | T3 definition |
| --- | --- | --- |
| Synthetic behavioral suite | `synthetic_behavioral/` | Child pytest fails named tests (5 scenarios) |
| Requests fault-injection | `requests_behavioral/` | Runtime fault in changed prod modules; **observed** suite impact (incl. collection-break) |
| Requests natural breaks | `behavioral_breaks/` | Parent vs child pytest new failures (often empty on green mainline) |
| Requests mutation (v0.1) | `../v0.1/requests/` | Suite crash + **structural** test map (comparison only) |

## Pass criterion for “non-circular” T3

Primary behavioral tracks should satisfy:

\[
P(y=1 \mid \mathrm{reachable\_k1}=0) > 0
\]

Mutation-gold fails this (\(P\approx 0\)).

## Caveats

- Natural break mining on green history often yields **zero** commits.
- Fault-injection collection-breaks label offline-suite test files impacted when imports die — observed, but coarse.
- Do not merge mutation and behavioral metrics into one vanity number.
