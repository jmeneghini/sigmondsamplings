# Handoff: channel averaging of correlators in sigmondsamplings / `ss`

Historical handoff: the channel stage below was implemented in `7622743`.
For the current task, including source-time alignment and averaging, use
[the full averaging handoff](full_correlator_averaging_handoff.md). Statements
below about what is not implemented describe the older baseline.

Goal: add averaging of correlator matrices over equivalent momentum frames and irrep rows
(-> one `PSQ=n`, row-less channel), reproducing Sigmond's `CorrelatorMatrixSuperposition`
exactly, with explicit normalisation. Today neither the library nor `ss` can do this.

Repos (all under `~/code/lqcd`): sigmond `7cbe268`, sigmond_scripts `496e4c9`,
PyCALQ `2275a26`, sigmondsamplings `061e811` (+ working tree).

---

## 1. Facts from the reference code (verified by reading, line refs current)

### Sigmond: Hermitian averaging on read (HermMat keys)
- `sigmond/src/sigmond/cpp/data_handling/corr_data_handler.cc:124` `BLCorrelatorDataHandler::getSymData`
  per config: both directions -> `0.5*(C + conj(C_flip))`; only flip -> `conj(C_flip)`;
  only direct -> `C`; diagonal (sink == source) -> stored value, no averaging.
- `data_handling/bins_handler.h:136` `getSymDataMaybe` and `samplings_handler.h:150`: same rule per
  bin / per resampling on separate Re/Im keys; flipped Im gets `*= -1`.
  `isImagDiagOfHermCorr()` (Im part of a HermMat diagonal) -> returns **all zeros**.
- `observables/mcobs_info.cc:216-229` `isImagDiagOfHermCorr`, `hasNoRelatedFlip`, `getTimeFlipped`
  (swap sink/source).

### Sigmond: CorrelatorMatrixSuperposition
- XML doc: `tasks/task_obsfunc.cc:97-134`; parsing `:935-1075`;
  impl `tasks/task_utils.cc:3192` (bins), `:3285` (samplings); pybind `pybind/pysigmond.cc:77-103, 1107-1124`.
- Formula: `R[i,j](t) = sum_k d_k[i] * d_k[j] * C_k[i,j](t)`.
  - k = one `<OperatorOrderedList>` (one raw channel); each list has one raw op per result op,
    same order as `<ResultOperatorOrderedList>`.
  - `d` real, default 1.0. **No 1/N anywhere.** A mean needs `d = 1/sqrt(N)`.
  - Only same-term cells: never C(op from term a, op from term b).
  - `herm=true`: build only `col >= row`; each term key is built `HermMat`, so each term is
    Hermitian-averaged by the read path above before summing. Result keys are `HermMat`.
  - Per (row, col, t): all terms or nothing. Any missing term throws; with `IgnoreMissing` the
    cell is skipped (no partial sum). Re and Im done separately with the same weights.
  - `erase_orig` (XML task: always true) erases term data from memory after use.
- Example input: `sigmond/tests/inputs/input_avgmom.xml` (3 frames P=(1,0,0),(0,1,0),(0,0,1), all coeff 1.0).
- `LinearSuperposition` (`task_obsfunc.cc:51,598`; `task_utils.cc:3003`): scalar `sum_k c_k O_k`, also unnormalised.

### sigmond_scripts `average_corrs` (Sigmond XML generator)
- `src/sigmond_scripts/analysis/tasks/average_corrs.py`; writer `sigmond_input.py:1366` (coeff default 1.0).
- Grouping: `channel.py:103` `Channel.averaged` = delete `irreprow`; replace `momentum` with
  `momentum_squared`. All raw channels with same averaged channel = terms.
- Averaged op name `_getAveragedOperator` (bottom of average_corrs.py):
  - 1 hadron: `f"{NAME_MAP[flavor]}-{spatial_type}_{spatial_id}"`, id 0.
  - n hadrons: concat of `f"{NAME_MAP[flavor]}({|p|^2}" + (f"_{spat_type}{spat_id}" if use_spatial_info)
    + (lg_irrep if use_irrep_info) + ")"`, id = `getLGClebschGordonIdNum()`.
  - full op = `averaged_channel.getGIOperator(obs_name, obs_id)` -> e.g.
    `isotriplet S=0 PSQ=1 A1 P(1)P(0) 0`.
  - `NAME_MAP = {pion:P, eta:e, phi:p, kaon:K, kbar:k, nucleon:N, delta:D, sigma:S, lambda:L, xi:X, omega:O}`.
  - GI raw ops not supported. Name collisions only logged.
  - Defaults here: `use_spatial_info=False`, `use_irrep_info=False`, `hermitian=True`.
- Mismatched op sets between terms -> interactive menu to pair; unpaired dropped.
- Special case: single-op raw channel at PSQ=9 skipped unless `|p_x| in {0,3}`
  (keeps (2,2,1)-type out of (3,0,0)-type).
- Output = **sum over N raw channels** (coefficients 1).

### sigmond_scripts converters (NumPy, before Sigmond)
- `data_conversion/general/to_hdf5.py --ave-equiv`: group by (psq, irrep, isospin, S);
  `np.mean` over channels x sources per replica -> **true mean**.
  Op names via `average_op_list` (`to_hdf5.py:367`): `P=(..)` -> `PSQ=n`, drop `_row`.
- `get_data`: `0.5*(C + conj(C_flip))` per bin when both exist; antiperiodic sign flip for wrapped baryons.
- `--ave-sources`: mean over sources only. `D200/to_sigmond.py:143`: `sum/len`.

### PyCALQ `average_corrs`
- `fvspectrum/sigmond_average_corrs.py`. Same grouping (`Channel.averaged` from sigmond_scripts),
  copy of `_getAveragedOperator` (GI ops skipped with warning; unknown flavour keeps its name).
- Code defaults: `average_hadron_spatial_info=True`, `average_hadron_irrep_info=True`, `tmin=0`, `tmax=64`,
  `average_by_bins=True`, `erase_original_matrix_from_memory=True`, `ignore_missing_correlators=True`.
  (The module docstring says `average_by_bins: false`, `erase...: false` -- docstring is wrong.)
- `hermitian=True` hard-coded: `fvspectrum/sigmond_project_handler.py:74`.
- Calls `sigmond.doCorrelatorMatrixSuperpositionByBins/BySamplings` with all coeffs 1.0 -> **sum**.
- Terms assembled **positionally**: term i = i-th raw op appended per averaged op, in raw-channel order.
  If a frame lacks an op, later terms mix frames; with `ignore_missing_correlators` the bad cells are
  silently skipped. (Read from code, not tested.) No PSQ=9 filter.
- Logs: `channels_combined_log.yml`, `operators_combined_log.yml`.

### sigmondsamplings today
- Hermitian completion: `sigmondsamplings/correlators/matrix.py` module docstring (lines 1-32) and
  `_assemble` gather (538-590): `(C_ij + conj(C_ji))/2` per sample when both stored; lone flip ->
  conj; provenance `derived_ref("hermitian_average", [d, f])` / `("flip", [f])`
  (`_gathered_ref`, line 227). **Diagonal keeps recorded complex value** (Sigmond zeroes Im).
- `_kernels.py:238` `hermitian_upper`: pivot-only, copies upper triangle, no averaging.
- Parses averaged ops: `correlators/operators.py` (`row=None`, `PSQ=` label), e.g.
  `parse_operator("isotriplet S=0 PSQ=1 A1 P(1)P(0) 0")` works.
- `io/pycalq.py:157-191` understands PyCALQ `PSQn` / `Pxyz` paths.
- Entry points to build on: `CorrelatorIndex.channels` (`correlators/index.py:180`),
  `.matrix(...)` (`:256`), `.correlator(...)` (`:356`); `assemble` (`matrix.py:645`);
  `CorrelatorMatrix` (`matrix.py:824`), `.transform` (`:1041`, = T^H C T on ONE matrix -- includes
  cross-frame cells, so NOT the same operation), `.write` (`:1366`);
  `derived_ref` (`sigmondsamplings/observables/identity.py:322`).
- CLI: `sigmondsamplings/cli/main.py` (`app.command()` registrations ~line 40; `pivot` at :328 is a
  good template for a command that reads a matrix and writes HDF5).
- Sigmond parity tests use marker `sigmond_oracle` (`tests/test_pivot_oracle.py`, helper `sigmond_oracle`).

---

## 2. What to build

### Library
`average_matrices(matrices, coefficients=None, *, normalise, result_operators) -> CorrelatorMatrix`
(name/placement up to you; probably `correlators/average.py`, re-exported from `correlators/__init__.py`
and `sigmondsamplings/__init__.pyi`).

- Input: K `CorrelatorMatrix` objects, each assembled with `hermitian=True`, each with an operator
  ordering aligned to `result_operators` (n ops).
- `coefficients`: optional per-term per-op real `d_k[i]`, default 1.0.
- `normalise`: `"sum"` -> `w_k = 1`; `"mean"` -> `w_k = 1/K`. **No default; required.**
- `R[i,j](t) = sum_k w_k * d_k[i] * d_k[j] * C_k[i,j](t)`, sample by sample (full + resamplings).
- Times: intersection of term times; a cell/time missing in any term -> not produced; collect and
  report skipped (cell, t) instead of silently dropping. `strict=True` -> raise.
- All terms must share ensemble and sampling_info; else raise.
- Provenance: new derived op, e.g. `derived_ref("channel_average", [...term refs...])` with params
  `{normalise, coefficients}`.
- Result: Hermitian `CorrelatorMatrix` over `result_operators`, writable with `.write`, keys `HermMat`.
- Diagonal Im: add `zero_diagonal_imag: bool` (Sigmond parity = True). Default True.

### Grouping + naming helper
`averaging_plan(index, *, spatial_info=True, irrep_info=True) -> {averaged_channel: [(raw_channel, {avg_op: raw_op})]}`
- Group like `Channel.averaged`: drop row, momentum -> PSQ, keep isospin, strangeness, irrep.
- Split non-equivalent frames sharing a PSQ (first case: PSQ=9, (3,0,0) vs (2,2,1)) by frame
  orbit under the cubic group (sorted |components|), not by the sigmond_scripts single-op hack.
- Averaged op names exactly as `_getAveragedOperator` (same NAME_MAP, same format) so keys match
  PyCALQ output files. `spatial_info`/`irrep_info` default True (PyCALQ defaults).
- Pair by averaged name, never by position. Name collision within a raw channel -> raise.
  Averaged op missing from some raw channel -> raise listing (avg op, raw channel), or with
  `allow_missing=True` drop that op from the result entirely (all terms).
- GI raw operators: raise (unsupported, same as reference).

### CLI
`ss average FILE -o OUT --normalise {sum,mean} [--channel ...] [--tmin --tmax] [--no-spatial-info]
[--no-irrep-info] [--allow-missing] [--sampling ...] [--overwrite] [--dry-run]`
- `--dry-run` prints the plan (averaged channel -> raw channels -> op mapping), like PyCALQ's two logs.
- Bins input needs `--sampling` (or averages bins directly -- linear, either is fine; pick one, document).
- Write averaged HermMat keys to OUT (HDF5), one group like `pivot --write-rotated`.

---

## 3. Acceptance

1. Unit: K=3 synthetic matrices with known values; `sum` == elementwise sum, `mean` == sum/3,
   coefficients apply as `d_i*d_j`; errors propagate (jackknife of mean == mean of jackknifes).
2. Hermitian: term stored only flipped -> conj used; both stored -> averaged before summing;
   diagonal Im zeroed when `zero_diagonal_imag`.
3. Missing: one cell absent in one term -> that (cell, t) absent + reported; `strict` raises.
4. Pairing: frame missing an operator -> raises with a clear message (regression for the PyCALQ
   positional bug).
5. Naming: generated names match `_getAveragedOperator` for single- and two-hadron ops with each
   spatial/irrep switch combination (port the function into a test as the oracle).
6. PSQ=9 frames (3,0,0) and (2,2,1) land in different averaged channels.
7. `sigmond_oracle` test: run Sigmond on an XML like `tests/inputs/input_avgmom.xml` (all coeffs 1)
   and compare to `normalise="sum"` to float tolerance, Re and Im.
8. CLI test in `tests/test_cli_*` style: `--dry-run` plan output and a written file readable by
   `ss query corr`.

## 4. Do not
- Do not use `CorrelatorMatrix.transform` for this (brings in cross-frame cells).
- Do not change existing Hermitian completion behaviour of `assemble`.
- Do not pick a default normalisation silently: summed (PyCALQ / sigmond_scripts `average_corrs`)
  and averaged (`to_hdf5 --ave-equiv`) files differ by exactly N and nothing in the file says which.
