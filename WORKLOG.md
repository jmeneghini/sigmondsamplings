# TODO
- [ ] nice short form for GI op strings. 
- [ ] fully canoncilize single particle database across ss, mhi, and lqcd-qns; with their sector properties. include the many aliases needed
- [ ] the `CorrelatorIndex.keys()` is kind of odd of any output. the times arent always ordered. we should see how this is already used.
- [ ] need to use sector info more extensively.
- [ ] `idx.correlator(sink = corr info)` is weird. maybe default to corr info 


## 2026-12-16: release 0.5.2

Version 0.5.1 → 0.5.2. kbfit and fvspec need these changes; kbfit's pin moves
to `sigmondsamplings>=0.5.2,<0.6`.

- `slat.correlators`, `slat.io`, `slat.sampling`, `slat.fitting` and
  `slat.energy` re-export the sigmondsamplings classes (same objects, so class
  identity survives HDF5 reload), including `SigmondWriter`/`SigmondSampling`
  for spectroscopy export.
- `slat.files.atomic_replace`: shared atomic writer with a private unique
  temporary file in the destination directory, fsync and `os.replace`
  (`docs/slat_atomic_replace_migration.md`).
- `FitResult.from_hdf5` resolves the effective per-resample records once
  (`records_file`, `records=` or both, explicit records authoritative) and
  derives `n_fits`, `n_failed` and the `failures` map from them; supplied
  metadata that conflicts with the records emits a warning. Counts supplied
  without records (older kbfit runs, `keep="none"`) are preserved.
- `FitResult.from_hdf5` tolerates an unreadable SQLite trace and still reloads
  the remaining HDF5 data.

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
