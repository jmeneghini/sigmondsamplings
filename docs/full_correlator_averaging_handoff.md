# Full correlator averaging handoff

## Goal

Extend `ss average --recipe` and the Python `average_file` entry point to
average source-resolved Sigmond bins over source measurements, equivalent
momentum frames, and irrep rows. A user supplies one file or HDF5 group per
source with correlators keyed by source-sink separation. The package applies
any declared boundary correction per configuration and writes standard
Sigmond HDF5 that can be read by `ss query corr` and `SigmondLoader`. Each input
configuration has one output value per matrix element and separation.
Optional resampling runs after the average.

Use BasicLapH (BL) operators with the same raw channels and operator
constructions across sources. Average momentum frames and irrep rows within
each cubic orbit, with a separate output group for every orbit even when
their `PSQ` and other channel labels agree. The existing `ss average FILE`
and version-1 mapped recipes continue to serve channel-only and manually
mapped inputs, including aligned bins and samplings.

## Converter behavior at `496e4c9`

- **Inputs and bin order.** `to_hdf5.py` discovers numbered BL correlator
  files under each `ensemble/replica/src<offset>/<fwd|bwd>` directory. It
  uses Sigmond to get bins at stored separations, applying replica-specific
  omissions with rebin factor 1. It uses `config_indices` in bin order for
  the phase correction and to write `cfg_list`. `--ave-equiv` takes the
  equal mean over source and channel terms separately in each replica.
  [Discovery and reduction](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L37-L107)
  [Bins and output IDs](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L145-L182)
- **Source origin and phase.** The effective origin is the nominal source
  offset plus the configuration entry in `source_lists`, with the entry
  reduced modulo `source_mods` for C103. The converter applies the wrap sign
  and the extra backward minus sign only when the sink BL operator passes
  `isBaryon()` or `isMesonBaryon()`. At this revision `source_lists` covers
  C103, while the script selects N203 by default. The phase branch has no
  missing-table fallback. Use C103 or another case with verified source
  metadata for any upstream phase comparison.
  [Default ensemble](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L20)
  [Source definitions](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/defs.py#L59-L101)
  [Phase correction](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L208-L270)
- **Other modes and output.** `--ave-sources` averages sources within each
  raw momentum and row. With both flags omitted, each source is written
  separately after Hermitian completion and phase handling, with operator
  labels made forward by `setForwards()`. The converter's HDF5 uses `cfg_list`,
  group `op_list` attributes, and dense `data` arrays ordered by bin, then
  operator axes when present, then separation. The source-list recipe takes
  standard Sigmond bins and publishes standard Sigmond HDF5. For raw BL
  input, document a native Sigmond `WriteToFile` bins export per source using
  the same omissions and original plain correlator keys, including separation,
  direction, and available real and imaginary components.
  [Converter modes and layout](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L110-L155)
  [Forward output labels](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L272-L283)

Keep the package's existing orbit groups, naming, and coverage rules. The
converter groups by `PSQ`, irrep, isospin and strangeness, strips momentum and
row details from its own labels, and checks the resulting ordered operator
lists. It uses the first correlator's time range and leaves missing cells and
leading unused separations as zeros in its dense output. The package validates
operator identities and construction, separates distinct cubic orbits at the
same `PSQ`, and requires measured coverage at each selected separation. Its
explicit `mean` matches the intended converter normalization. `sum` remains
available and corresponds to unit-coefficient native `CorrelatorMatrixSuperposition`.
[Grouping and list checks](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L69-L107)
[Dense array handling](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L184-L276)
[Operator labels](https://github.com/andrewhanlon/sigmond_scripts/blob/496e4c9/src/sigmond_scripts/data_conversion/general/to_hdf5.py#L367-L388)

## Input and numerical contract

- Add one source-list form to [average_spec.py](../sigmondsamplings/average_spec.py)
  and use the existing `--recipe` flag. Process one replica per recipe. Each
  entry declares a unique source ID, file/group, and ordered IDs of retained
  configurations. Use replica-qualified IDs. Require identical, unique IDs in
  the same order and check their count against the stored bins after
  omissions. Validate the ensemble and its binning metadata. The IDs are
  producer assertions. Reject resampled or genuinely rebinned inputs and
  repeated resolved file/group pairs. A source ID can include a hit label
  when two sources share a time.
- Use stored separations directly. A recipe declares whether to use values as
  stored or apply the converter's phase rule to raw values. In the raw case,
  use the structured BL hadron types to identify a single baryon or an
  ordered meson-baryon pair. Require a common phase rule and propagation
  direction within each raw matrix. Different channels in the same recipe
  can follow different phase rules. That check supports applying one factor
  to an entire Hermitian matrix at each configuration and separation.
  Require the temporal extent `Nt` and effective origins `t0[config]` for
  sources with channels that need correction. The origins are in retained
  configuration order, with any dataset-specific offset and modulo already
  applied. Check `Nt` against the ensemble when recorded and require origins
  and separations in `[0, Nt)` for this single-wrap rule.

  ```text
  direction = +1 for forward, -1 for backward
  sink = t0[config] + direction * tsep
  wrap_sign = -1 if sink < 0 or sink >= Nt else +1
  antiperiodic_factor = direction * wrap_sign
  ```

  Apply the factor only to the selected raw baryon and meson-baryon matrices.
  Use values directly for the other raw channels and for inputs declared
  corrected. Apply `tmin` and `tmax` to `tsep`. The matrix axis named
  `source` indexes source operators.
- Require complete coverage across the declared sources and observed raw
  channels. For each output group, use the union of observed separations in
  the selected range to check that every term has every required Hermitian
  cell. Common sparse separations are valid. Report mismatches with the
  source, channel, and missing operators or separations. Zero is a valid
  measurement.
- For each configuration, separation, and matrix cell, sum the Hermitian,
  boundary-corrected values over the `K` channel terms in that orbit group
  and the `Ns` sources.
  `--normalise mean` divides by `K * Ns`. `--normalise sum` uses divisor
  1. A term is one raw channel at one source. Keep the full configuration
  axis and use only within-term correlators.

## Implementation

1. In [io/average.py](../sigmondsamplings/io/average.py), load each declared
   group lazily with `SigmondLoader`. Run `averaging_plan` from
   [correlators/average.py](../sigmondsamplings/correlators/average.py) on the
   first source's operator identities after removing the direction flag for
   matching with `with_backwards(False)`. Require matching normalized
   identities at every source, and retain the original operators for reads.
   Reuse the planner's name-based mappings, construction checks, and cubic
   momentum orbits. The orbit key is the sorted absolute momentum components.
   At `PSQ=9`, `(3,0,0)` has key `(0,0,3)` and `(2,2,1)` has key `(1,2,2)`.
   Keep each key attached to its plan and use the existing `AveragingGroup`
   group name, including the orbit suffix, when publishing HDF5.
2. Account for replica omissions when reading native bins metadata. In
   [EnsembleInfo](../sigmondsamplings/observables/context.py), `num_bins`
   currently makes the constructor infer rebinning from nominal measurements
   divided by retained bins, overwriting any declared factor. For example,
   10 measurements with six omissions and four bins currently give factor 2.
   Sigmond uses factor 1 when `Rebin` is absent. Preserve the native header's
   rebin factor alongside its retained bin count and omissions on this path.
   Cover native readback and joint resampling with such a fixture.
3. Validate separation coverage and any correction metadata in the same
   plan used by dry-run and execution. Use `CorrelatorIndex.coverage` and
   `CorrelatorIndex.matrix`. Hermitian assembly averages both stored
   operator orders with conjugation or uses the available order. The real
   correction factor commutes with that assembly and can be applied to the
   assembled matrix before reduction. Use the existing diagonal projection
   for parity and keep the package's support for native real-only records.
   The converter queries both real and imaginary parts and symmetrizes a
   diagonal with its own conjugate.
4. Pass the aligned matrices and configuration IDs to `average_matrices`
   once per output group. Give terms distinct channel/source IDs. Reuse its
   diagonal-imaginary policy and explicit normalization, then the existing
   optional resampling and atomic `write_averaged_matrices` publication.
   Protect all recipe inputs from overwrite. Share small helpers where the
   existing paths need the same logic.
5. Use the current JSON dry-run and `AveragingManifest`. Record the resolved
   sources, ordered configuration IDs, directions, phase rules and origins
   where applicable, and each output group's orbit key, separations, term
   count and divisor. Dry-run checks the plan from metadata and writes nothing.
   Value checks run when executing the plan. Add a source-list example and
   the corresponding command to the [averaging guide](correlator_averaging.md).

Use the source-list form for a complete, equal-coverage source grid. Let a
concrete dataset drive any follow-up for producer-specific import,
absolute sink-time keys, open-boundary alignment, or unequal source coverage.
A standalone source-only mode would need to retain the raw momentum and row
labels. Add it when a workflow needs that intermediate output. The existing
mapped recipe and lower-level reducer already cover explicit maps,
coefficients, and weights.

## Verification

- Generate a small source-resolved BL bins fixture with two momentum
  directions, two rows, two sources, two operators, and distinguishable
  configurations. Use sparse separations, a nonconstant signal, and complex
  off-diagonal values. Compare output bins to a direct NumPy sum and mean
  over the eight contributions. Give two configurations different effective
  origins at the same source so a wrap flips one at a given separation. Include backward
  propagation, its extra phase, a channel that receives no phase correction,
  and a run with already corrected values. Check that both forms give the
  same output within the selected bounds.
- Exercise the source recipe end to end. Check dry-run metadata and absence of
  writes, the manifest, and `ss query corr` plus numerical readback. Confirm
  that a missing channel, cell, or separation, a repeated source, and a
  permuted configuration order are rejected at planning time. Check that a
  measured zero contributes to the mean and one joint jackknife uses the
  averaged configuration bins.
- Exercise both `PSQ=9` orbits in one source-list recipe with matching
  irrep, isospin and strangeness. Give the orbits distinct input values and
  different channel counts. Verify two groups in dry-run and HDF5, their
  orbit keys and individual divisors in the manifest, and the expected
  numerical mean from each group on readback.
- If the old Python bindings and a complete raw BL fixture are available,
  compare the converter's `--ave-equiv` output with the same source bins
  exported by Sigmond. Compare pre-resampling values by replica,
  configuration ID, operator identity, and shared separation in a channel
  where the two grouping rules agree. Record the numerical comparison across
  output formats separately from the source audit.
- Run the existing averaging tests for mapped recipes, operator pairing,
  Hermitian cases, orbit separation, atomic writes, and native Sigmond
  interoperability. Baseline on `3dad649` was 29 passed, including the native
  Sigmond channel-stage oracle.

  ```bash
  python -m pytest tests/test_correlator_average.py tests/test_cli_average.py -q
  ```

Done when the documented recipe takes source-resolved bins through the full
average, including per-configuration boundary correction where needed, and
the existing averaging tests pass.
