# TODO
- [ ] nice short form for GI op strings. 
- [ ] fully canoncilize single particle database across ss, mhi, and lqcd-qns; with their sector properties. include the many aliases needed
- [ ] the `CorrelatorIndex.keys()` is kind of odd of any output. the times arent always ordered. we should see how this is already used.
- [ ] need to use sector info more extensively.
- [ ] `idx.correlator(sink = corr info)` is weird. maybe default to corr info 


## 2026-12-10: correlator averaging

Added the public symmetry-averaging plan/reducer, typed Sigmond recipes and
`ss average`, including required sum/mean normalization, operator/sample
alignment, construction/orbit checks, coverage policies, complex coefficients,
optional joint resampling and atomic Sigmond output with embedded manifests.
`write_averaged_matrices` is the public publication boundary for project adapters.
The MDWF producer reader, recipe and tests live in spectrum_analysis/projects/mdwf/averaging.

Validation: blue job 1932414 completed 0:0 (one CPU, 4 GB, ten-minute limit):
1979 package tests passed, 32 skipped, including the live native Sigmond oracle;
all four project-owned MDWF adapter tests also passed. Logs and submitted script:
`~/raid/spectrum_analysis/logs/sigmond-average-integration-20261210/`.
