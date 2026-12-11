# Observable keys and metadata design handoff

Proposed design · 2026-12-09 · revised after design review the same day · steps 0–4
implemented by 2026-12-10, with the deviations recorded in [Implementation status, deviations,
and findings](#implementation-status-deviations-and-findings)

Use immutable, domain-specific observable keys, one composed `ObservableInfo`, and a Sigmond
codec that preserves exact native record identity. Keep analysis centered on `filter`,
`group_by`, `matrix`, `sel`, and `.ts`. Importers and analysis operations construct the keys.
Analysts can supply a key when declaring a physical target or performing an exact lookup.

This handoff selects a smaller first implementation from the [consolidated key
proposal](key_info_redesign_proposal.md). It keeps the distinction between quantity, estimate,
and storage identity and starts with typed correlator and energy keys. Generic coordinate
schemas and a broader data-model rewrite can be evaluated against the first implementation. The
API examples describe the target behavior.

## Decisions settled in review

1. **Every observable key carries an `EnsembleKey`.** It is the canonical ensemble ID, not an
   `EnsembleInfo`. Lattice extents, measurement count, binning, and weighting are sample context,
   so a level at two rebinnings has one key and two estimates. A result that combines ensembles
   carries a joint key over its members.
2. **`SigmondData` equality is (key, estimate ref).** Collections preserve occurrences, `+`
   concatenates, and dictionary conversion raises on a duplicate key. `str(info)` keeps the
   native `name index` spelling.
3. **Estimate refs are derived from inputs wherever the inputs are known.** Imports hash their
   artifact fingerprint and native key. Deterministic producers, including the pivot solve, hash
   their operation, input refs, and parameters. Fits use a derived ref when the model source is
   available and a persisted run ID otherwise.
4. **Sample buffers become read-only after a warning period.** `with_data`, `named`, and
   `reinterpret` replace the in-place edits that research code uses today.

Each decision is detailed in the section it affects. The order of work now settles identity
before the codec.

## Why this change

The current code gives `ObservableInfo` responsibility for storage spelling, physical meaning,
labels, and sample context. Six reproduced failures define the first implementation's
regression cases.

| Current behavior | Required behavior |
| --- | --- |
| Renaming an info changes its hash and can make it unreachable in a set. | Hashable keys keep stable identity. An info edit returns a new snapshot. |
| A collection can discard one of two estimates with equal metadata and different samples. | Collections preserve order and occurrences. Exact lookup reports ambiguity. |
| Re and Im records with the same name and index can fuse across different simplicity flags. | Component pairing uses canonical native identity and validates sample and scientific metadata. |
| Matrix export can lose pivot bindings that are present in the same matrix's array cells. | Matrix and array export read the same authoritative cell metadata. |
| Two `EnsembleInfo` values can compare equal and hash differently, because equality ignores lattice extents and the hash includes them. A set keeps both. | Keys hold only the canonical `EnsembleKey`. Descriptions are validated against it. |
| A metadata-only view shares a writable sample buffer. Writing into a copy made by `obs.replace(name=...)` changes the original's samples. | Sample buffers are read-only. New samples make a new snapshot. |

The relevant entry points are [info equality and hashing](../sigmondsamplings/observables/info.py#L480),
[collection construction](../sigmondsamplings/observable_collection.py#L334), [component
grouping](../sigmondsamplings/io/loader.py#L425), [matrix
export](../sigmondsamplings/correlators/matrix.py#L1145), [ensemble equality and
hashing](../sigmondsamplings/observables/context.py#L445), and [metadata-only
views](../sigmondsamplings/data.py#L421).

### Alternatives considered

- Freezing identity fields on the existing info subclasses offers a short migration. The
  subclasses still duplicate how scalar, matrix, and derived-series metadata represent meaning.
- Using native `MCObsInfo` everywhere gives exact Sigmond lookup. Complex Python values, pivot
  namespaces, and assigned physical levels still require additional identity.
- A generic definition, component, and coordinate model supports more kinds of arrays. It
  needs parameter schemas and more constructor machinery up front. Typed time and energy
  fields give the first analysis paths direct attributes and focused validation.

## Identity and ownership

| Value | Owns | Equality and lifetime |
| --- | --- | --- |
| `EnsembleKey` | The canonical ensemble ID, or a joint key over member IDs for a result that combines ensembles | Exact equality over the ID or the member set. Every observable key carries one. |
| `ObservableKey` | The scientific meaning of a scalar on an ensemble, including its component and evaluation time when applicable | Exact equality over recursively immutable fields. Hashable within Python. |
| `ObservableInfo` | A key, presentation overrides, typed analysis associations, and namespaced user annotations | Structural equality for inspection. Unhashable. Annotations are detached from caller-owned mutable containers at construction. |
| `EstimateRef` | One typed sampled output | Derived from inputs as described below. Preserved by views and persisted on enriched export. |
| `NativeObservableKey` | One canonical Sigmond `MCObsInfo` record key | Exact native equality. Canonical aliases compare equal. Correlator orientation, flags, time, and component remain distinct. |
| `StorageAddress` | An original native record's artifact, group, key, and locator | Scoped to the artifact and group. Retain the original serialized locator for inspection and unchanged export. |
| Sample context on `SigmondData` | Ensemble description, bin selection and weighting, sampling plan, and available draw-alignment evidence | Validate descriptions and sample compatibility separately. A description must name the same ensemble as the key's `EnsembleKey`. |
| `SigmondData` identity | The (key, estimate ref) pair of a scalar, or the aligned pairs of an array's cells | Hashable. Never reads samples. Two loads of the same unchanged record compare equal. |

Today an info's equality includes the full `EnsembleInfo`, and a rebinned copy compares unequal.
Keys instead hold only the ID, so `filter`, `group_by`, and exact lookup see one quantity across
binnings and distinguish the estimates. Cross-ensemble comparison uses facet queries such as
`filter(irrep="A1g", psq=0)`, which do not involve the ensemble, or the key's ensemble-free
projection `key.definition` for an exact join. A multi-ensemble fit's outputs carry a joint
`EnsembleKey`, which replaces the `indep` placeholder ensemble.

### Derived estimate refs

An estimate ref is a stable digest (SHA-256 over canonical JSON), never Python's `hash()`.

| Producer | Ref is derived from |
| --- | --- |
| File import | Artifact fingerprint, group, and `NativeObservableKey`. The fingerprint is a UUID attribute that SigmondSamplings writes on its first enriched write. A file without one, including every Sigmond-written file, uses its absolute path, size, and modification time. |
| Deterministic operation | Operation, input refs, canonical parameters, and output selector. This covers component projection, Hermitian completion, connected assembly, basis rotation, effective energies, and generic arithmetic. |
| Pivot solve | The input matrix's refs plus the solve settings. The pivot ID is this digest. |
| Fit | Model identity, parameter specification, input refs, fit range, and minimizer settings including seeds. Model identity is the qualified name plus a digest of `inspect.getsource`. A model without retrievable source (a lambda, closure, or compiled function) gets a persisted run ID instead. |
| User-supplied samples | A digest of the buffer, the key, and the sample context, so a rerun reproduces the ref. The buffer is already in memory, so no lazy record is read. |

Loading the same unchanged file twice therefore gives equal refs, and rerunning a notebook
reproduces its refs. A copy at another path, or a file regenerated in place, gets new refs.

The current [pivot identifier](../sigmondsamplings/correlators/pivot.py#L347) hashes the
ensemble, basis, settings, and labels but no input data, so two pivots solved from different
data with the same settings collide. Deriving the ID from input refs removes that collision, and
re-solving the same inputs reproduces the same ID. The short form remains a display label. A
legacy pivot file records settings and labels but not input refs. Its outputs keep an unknown
pivot identity until the caller supplies the input matrix, from which the ID can be
re-derived.

## First key types

| Type | Identity fields and rules |
| --- | --- |
| `OperatorKey` | Existing immutable BL/GI operator value, resolved `SectorInfo`, and optional pivot reference plus local mode index. The native operator retains momentum direction, irrep row, and other operator details. Sink and source are independently qualified. |
| `CorrelatorSeriesKey` and `CorrelatorKey` | A family contains sink, source, ordered or Hermitian convention, raw or connected definition, and represented part. `.at(t)` returns a point key with validated integer source time. |
| `VEVKey` | Operator and represented part. A VEV has a component and an operator, with no time binding. |
| `EffectiveEnergySeriesKey` and its point key | Source correlator family, algorithm, step, and prescription parameters such as the subtracted constant or required temporal extent. `.at(t)` binds source time. Plotting offsets are computed from the prescription. |
| `EnergyKey` | Sector, state, frame, and any shift or normalization reference that defines the reported quantity. State distinguishes a single hadron, a pivot-local mode, and a level under a named assignment scheme. An unresolved state needs a scoped source token if it is exposed as an energy key. |
| `NonInteractingEnergyKey` and `MomentumSquaredKey` | A noninteracting energy is defined by its constituent particles and momenta, frame, and normalization. A `qcmsq` value has momentum-squared meaning and carries the sector, state, and kinematic inputs that define it. |
| `OverlapKey` | Qualified operator, pivot ref with rotated level, and normalization convention (`Z2` or row-normalized `Z2N`). The pivot ref fixes the solve times. A `NamedKey` would drop the pivot ref, which is why overlaps get their own type. |
| `NamedKey` | Namespace, token, applicable index, component, and declared estimation contract. Use for generic fit parameters, fit χ² and theory values, and user-defined observables. A named family can bind a coordinate through `.at()`, which covers prediction series and generic series. A bare native `E` record loads under its native name until a model, importer, or analyst supplies the physical meaning. |

Every key type except `OperatorKey` carries an `EnsembleKey`. An `OperatorKey` with a pivot ref
is ensemble-specific through that ref.

Keep `SectorInfo` and its convenient facet access. Exact equality uses validated known fields
and treats missing fields as part of the stored value. Filtering uses directional matching
against supplied fields. Enrichment combines compatible knowledge and produces a new key. A
correlator's sector summary contains fields known and equal at both endpoints. Queries such as
`filter(irrep="A1g", psq=0)` use that summary. Endpoint-specific filters can inspect `sink` and
`source` directly. [Current physical facets](../sigmondsamplings/observables/info.py#L371) · [Energy
collection helpers](../sigmondsamplings/energy/collection.py#L341)

For a spectrum energy, retain the existing `energy_type`, `level_index`, particle, and reference
queries through projections. A noninteracting assignment associated with an ordinary energy is a
typed analysis association on its info. Editing that association preserves the key and estimate.
The reference becomes part of identity for the corresponding energy shift. If two validated fits
on one ensemble declare the same energy target, their keys match and their estimate references
differ.

Use `VALUE`, `RE`, and `IM` as the represented parts. `VALUE` is complete in the quantity's
declared codomain. A known real quantity has a complete real value. For a definition that can be
complex, a Re-only import remains `RE` until the complete value is established. Retain the
native part even when a complete Python value projects to a single native Re record.

### Existing types

Several frozen, versioned types in [series.py](../sigmondsamplings/observables/series.py) already
implement parts of the first key types, and 17 library and test files use them. Evolve them
instead of building a parallel hierarchy. Step numbers refer to the [implementation
sequence](#implementation-sequence).

| Current type | Becomes | Step |
| --- | --- | --- |
| `ObservableInfo` | The composed `ObservableInfo`. A plain name and index becomes a `NamedKey`. | 1 adds computed `.key` and `.estimate`. 5 removes the setters. |
| `EnsembleInfo` | A description in sample context. Its ID becomes the `EnsembleKey`. Equality and hash must agree. | 1 |
| `SamplingInfo` | Sample context, unchanged. | — |
| `_KeyedObsInfo`, `CorrelatorObsInfo`, `VEVObsInfo` | A `NativeObservableKey` from the codec, mapped to `CorrelatorKey` or `VEVKey` on import. Their `.key` attribute returns a native `CorrelatorAtTimeInfo` or `VEVInfo` today. Rename it `.native_key` so that `.key` returns the observable key. | 1 renames. 2 adds the codec. 3 adds the semantic keys. |
| `CorrelatorAtTimeInfo` | The native correlator record inside `NativeObservableKey`. | 2 |
| `CorrelatorInfo`, `VEVInfo`, operators, `Channel` | Retained and reused inside `OperatorKey` and the correlator keys. | — |
| `CorrelatorMatrixInfo` | Retained as a validated basis plus an assembly request. It is not a key. | 3 |
| `CorrelatorSource` | `CorrelatorSeriesKey`. Its rotation bindings move into the qualified `OperatorKey` endpoints. | 3 |
| `RotationBinding` | The pivot ref and local mode inside `OperatorKey`. `pivot_id` becomes the derived pivot ID (the full 64-character digest; `SinglePivot.label` is the 8-character display form). | 3 |
| `EffectiveEnergyInfo` | `EffectiveEnergySeriesKey`. Its `target` becomes an analysis association on the info, not identity. | 3 |
| `SeriesInfo` | `NamedSeriesKey`, a named family with coordinate bindings. | 3 |
| `AtObsInfo` | Removed. Replaced by `PointObsInfo`, whose identity is the `PointKey` from the family's `.at()`. The family's descriptor rides along as an analysis association. Version-1 `"at"` records still load. | 3 (done) |
| `ArrayObsInfo`, `ArrayElementObsInfo` | Removed. An array's own info is a plain `ObservableInfo`. Placeholder cells along a labeled `time` dim are points of the array's generic series; other placeholder cells are plain infos named `name[i,j]`. Per-cell refs travel beside per-cell infos. | 3 (done) |
| `OverlapObsInfo` | `OverlapKey`. | 3 |
| `EnergyObsInfo`, `SHEnergyObsInfo` | `EnergyKey`, `NonInteractingEnergyKey`, or `MomentumSquaredKey`. Constructor and accessor spellings stay as adapters. | 4 (part 1 done) |
| `EnergyTarget` | `EnergyKey`. Its embedded `EnsembleInfo` JSON is replaced by the key's `EnsembleKey`; the description stays beside the key, uncompared, to rebuild `.energy`. | 4 (part 1 done) |
| `DerivedElement`, `DerivedObsInfo` | A derived key over the operation, operand keys, and parameters. Operand refs go to provenance. Step 3 added `DerivedSeriesKey` for time-aligned results; step 4 identifies every operand by a digest of its key and gives scalar results a `DerivedKey`. | 3 (family), 4 (part 2 done) |
| `PredictionSeriesInfo` | `PredictionSeriesKey`, a family named by its prediction series ID. | 3 (done) |
| Fit parameter infos from [params.py](../sigmondsamplings/fitting/params.py) | `NamedKey` in the fit's namespace, carrying the fit's `EnsembleKey`. | 4 (done; no namespace field) |
| `SectorInfo`, `Particle` | Retained. | — |

Files written today hold version-1 element records (`metadata_version`, `element_kind`) and
`obs_kind` tags in `ObsMeta`. The codec reads both and writes only the new version.

## Analysis and editing contracts

```python
matrix = loader.correlators.matrix(operators, times=range(3, 25))
mode = pivot.rotate(matrix).diagonal(component="real").isel(operator=2)

point = mode.sel(time=8)
assert point.key == mode.ts.key.at(8)

effective = mode.ts.effective_energy(kind="forward", step=1)
assert effective.sel(time=8).key == effective.ts.key.at(8)
assert effective.ts.axis.offset == 0.5

pretty = point.with_display(latex=r"C_{22}(8)")
assert pretty.key == point.key
assert pretty.estimate == point.estimate

a1g = levels.filter(irrep="A1g", psq=0).group_by("level_index")

# Replacements for editing a deep copy in place
elab = delab.reinterpret(energy_type="elab", data=elab_samples)  # new key, new ref
threshold = (m_K + m_pi).named("threshold_K_pi", latex=r"E_{K\pi}")  # NamedKey
fixed = level.with_data(recomputed_samples)  # same key, new ref
```

- **Scalar and array access.** Scalar `SigmondData` exposes `.info`, `.key`, and `.estimate`.
  Arrays expose aligned `.infos`, `.keys`, and `.estimates`, plus `.obs` facet access. `.ts.key`
  returns a family for a single validated series. `.ts.keys` can expose the family field for a
  matrix or a diagonal with multiple operators. A layout axis for fit trials can repeat keys
  while holding separate estimates.
- **One source for cells.** Bind semantic time and operator fields to layout coordinates. Store
  shared families, coordinates, and references once where practical, with a dense fallback for
  heterogeneous cells. Selecting, transposing, or permuting a matrix preserves the selected
  keys, refs, and origins. A dimension rename updates the binding and preserves source time.
  Flat exports share the same cell metadata and retain missingness.
- **New meanings.** Component projection obtains the requested component key and an output ref,
  reusing the original component ref and origin when available. A lone native Im row represents
  the imaginary component even in a real-valued NumPy buffer. Hermitian completion, basis
  rotation, effective energies, and fits record the outputs they produce. A model can declare an
  energy target. Generic arithmetic has a derived key based on the operation, operand keys, and
  parameters, with input estimate refs in provenance. It defaults to a nonsimple result unless
  the operation establishes a valid bin-level contract.
- **Snapshot edits.** Label and annotation replacement preserve the key, estimate, and origins.
  A validated reinterpretation produces a new key and a new typed estimate ref linked to the
  input and its origins. The replacement can share samples through immutable storage. A
  caller-supplied writable array or nested annotation must be detached before sharing. An
  explicit mutable editor can batch work and validates before returning an independent snapshot.
- **Read-only samples.** Sample buffers are read-only, so an estimate ref always describes the
  numbers it labels. Three methods return new snapshots:
  - `with_data(array)` copies the array, keeps the key, and derives a ref from the buffer.
  - `reinterpret(**fields, data=...)` changes scientific fields and optionally the samples, and
    links the new ref to the input.
  - `named(token, latex=...)` gives a result such as an arithmetic sum a `NamedKey`.

  Internal producers build snapshots through the existing `_new` path and never assign `.data`.
  Removing the setter is staged:
  - During the warning period, assigning `.data` warns and derives a ref from the new buffer.
  - Afterwards, `.data` has no setter and buffers carry `writeable=False`, so
    `obs.data[i] = x` raises. NumPy offers no hook for element writes, so they keep working
    silently until that flag is set, and the release notes must say so.
  - Lazy records apply the same flag when they materialize.
- **Collection operations.** Keep filters, groupings, `find()` as first-match, and the
  established bulk `obs.replace(...)` forms for scalar, per-row, and callable replacements.
  Evaluate callbacks against original rows and publish only after all validation succeeds.
  Provide a separate unique lookup that reports candidate estimates or bases on ambiguity.
  - `+` concatenates and keeps both operands' occurrences. Today the right operand overrides
    matching infos. The research notebooks and scripts reviewed only combine disjoint
    collections, so they are unaffected. An accidental overlap now surfaces as a duplicate at
    export instead of silently replacing rows.
  - `-` removes rows whose (key, estimate) pair appears in the other operand, and `in` tests the
    same pair.
  - `to_dict()` and `return_type="dict"` key by `ObservableKey` and raise on a duplicate key,
    naming the competing estimates. Native export applies the same rule.
- **Correlator lookup.** Index by qualified operators, correlator form, time, and component
  within a compatible sample context. Exact native lookup is scoped to an origin or file group.
  Basis discovery and coverage inspect metadata without reading sample datasets. Matrix assembly
  reports competing forms or estimates and accepts a caller's explicit choice.

## Sigmond codec and file contract

Use a single metadata codec for HDF5 eager and lazy paths, the existing legacy stream reader,
and the writer. Reuse the existing immutable operator and correlator values where they match the
native contract. The pure-Python HDF5 path should continue to work independently of compiled
Sigmond bindings. Compare the codec against real Sigmond input and output in parity tests.
[Sigmond correlator descriptors](../sigmondsamplings/correlators/native_keys.py) ·
[Scientific correlator keys](../sigmondsamplings/correlators/observable_keys.py) · [HDF5
layout](sigmond_hdf5_structure.md) · [Reference test harness](../tests/sigmond_oracle.py)

| Native case | Reader, lookup, or writer rule |
| --- | --- |
| Long and short XML | Canonicalize accepted wrapper aliases, BL/GI forms, `CorrT` flags, VEV, named `Info` and `ObsName`, vacuum, and component defaults. Validate native names, indices, and time limits against Sigmond. Keep malformed known inputs diagnostic and give strict reads a way to fail before materialization. |
| Exact and Hermitian lookup | Preserve sink/source order and form flags in exact keys. A Hermitian request can use the conjugated reverse entry, average a conjugate pair, or supply the structural zero on an imaginary diagonal. Keep a synthesized zero distinguishable from a stored record. Record the selected input form separately when an operation produces a different output form. |
| Re/Im pairing | Pair only rows in the same declared sample space with matching native fields apart from component and compatible shared semantic metadata. Reject conflicting enrichments and report duplicate canonical components with their source locators. A lone Re or Im row retains its component identity. |
| Native classifications | Preserve primary/secondary and simple/nonsimple independently. VEVs and raw correlators are primary/simple. Connected correlators are primary/nonsimple. Named secondary records retain their native simplicity flag. Native bins require a simple key and valid bin context. |
| Connected estimates | Compute a connected estimate from jointly resampled raw correlator and VEV estimates. Preserve the stored or computed origin and distinguish each form in coverage and selection. |
| Real and complex builds | Validate the intended native numeric mode. Emit real component datasets required by that build. A structural or explicitly synthesized component can be written under an explicit policy. Availability of a component comes from its key and metadata. |

Use native ensemble, binning, and sampling metadata to validate count, omissions, rebinning,
weighting, generator convention, seed, and skip as applicable. A validated file group supplies
the format's declared common sample space for its rows. Cross-file joint calculations require
evidence of draw alignment or an explicit caller assertion. Equal bootstrap headers alone leave
alignment unknown. Keep already binned input distinguished from configuration-level values.
Check existing resampling behavior against native fixtures before expanding numerical parity
claims. [Prior Sigmond source
audit](observable_info_redesign_review.md#sigmonds-contracts-as-design-constraints)

### Persistence and collisions

1. **Read.** Parse the native key first. Read existing `ObsMeta` and legacy dataset attributes,
   decode typed meaning and component origins, then validate consistency. Merge compatible
   shared fields during pairing. For example, a group's Re row can carry a label omitted by its
   Im row. Contradictory known scientific fields produce a diagnostic with the group and record
   names.
2. **Store enriched metadata.** Version the metadata payload alongside existing native `Values`.
   Persist semantic kind and fields, component presence, pivot and estimate refs, presentation,
   annotations, and origins. Preserve unknown extension payloads for a lossless enriched round
   trip and surface them as opaque until decoded. Start with a per-observable record linked from
   the component rows. Intern shared metadata later if fixture sizes or benchmarks warrant it.
   The first enriched write to a file also stores the artifact UUID that import refs use as
   their fingerprint.
3. **Allocate destinations.** Project to valid native keys and preflight the entire target group
   before writing. Reuse an original key where its meaning still agrees. A writer option can
   supply an explicit name mapping or a different group when two pivots share a native label.
   For derived secondary quantities, prefer a readable suggested name with an explicit collision
   check. Native-only export reports semantic metadata that would be lost and requires an
   explicit choice when that loss matters.
4. **Write and verify.** Prepare the payload before changing the destination. Append and
   overwrite checks include both native component keys and the existing semantic metadata.
   Reject an overwrite that would replace one pivot's qualified mode with another. The enriched
   round trip recovers Python keys and refs. The native read verifies record keys and sample
   values. An unsupported key can be copied opaquely when the destination permits an exact
   record copy.

## Implementation sequence

Step 1 settles the identity contract that every later step depends on. Step 2, the codec,
needs only `NativeObservableKey` and can start alongside step 1.

| Step | Deliverable and likely entry points | Exit condition |
| --- | --- | --- |
| 0. Regression tests (done: `c52f0e4`) | Commit the six failures in [Why this change](#why-this-change) as strict expected-failure tests. | Each test fails for the documented reason. Later exit conditions name the tests they turn to passing. |
| 1. Identity contract (done: `c52f0e4`) | Add `EnsembleKey`, the key types built from the existing frozen types, and the `EstimateRef` derivation for imports and user-supplied samples. Give each existing info class computed `.key` and `.estimate` adapters, and rename the native `.key` to `.native_key`. Switch `SigmondData` identity and the collection operations in [observable_collection.py](../sigmondsamplings/observable_collection.py) to (key, estimate). Add `with_data`, `named`, and `reinterpret`. Start warnings on `.data` assignment and on setters of identity fields. | The dropped-estimate and ensemble-hash tests pass. The rename test passes through the snapshot methods. In-place setters still carry the hazard, with a warning, until step 5. Loading one file twice gives equal `SigmondData`. Rebinned data shares a key. `+` concatenates, and dictionary conversion raises on a duplicate key. |
| 2. Canonical native records (done: `a43c14f`) | Add immutable native component keys and one pairing routine. Route the existing [loader](../sigmondsamplings/io/loader.py), [writer](../sigmondsamplings/io/writer.py), and [metadata table](../sigmondsamplings/io/obsmeta.py) through them while adapting the current constructors. Read version-1 element records. | The simplicity-flag pairing test passes. Eager/lazy pairing agrees. Long/short fixtures, lone Im, duplicate components, and legacy attrs have regression coverage. Discovery reads no samples. |
| 3. Correlator path (done: `e018564`, `b394bd8`, `2f88838`) | Add family and point keys, operator qualification, `OverlapKey`, and derived pivot IDs. Route the [index](../sigmondsamplings/correlators/index.py), [matrix](../sigmondsamplings/correlators/matrix.py), [pivot](../sigmondsamplings/correlators/pivot.py), and [time-series view](../sigmondsamplings/time_series.py) through one cell metadata path. Retire `AtObsInfo` and the array infos. | The matrix-export test passes. Native import → matrix → pivot diagonal → selection → export preserves both endpoint bindings, source time, component, and refs. Two pivots solved from different data get different IDs, and re-solving one input reproduces its ID. Two pivots with identical native labels coexist in Python, with deterministic ambiguity and export diagnostics. |
| 4. Energy path, fits, and arithmetic (done: `abed502`, `3d46618`, `5f1d4a7`, `6bf066a`) | Derived and prediction series already have family keys from step 3. Map [energy metadata](../sigmondsamplings/energy/levels.py), [collection queries](../sigmondsamplings/observable_collection.py), fit outputs, derived arithmetic, and [PyCalQ import](../sigmondsamplings/io/pycalq.py) onto typed keys and snapshots. Add fit refs, including the persisted-run-ID fallback. Retain existing constructor and accessor spellings as adapters during migration. | Single hadrons, CM/lab energies, shifted and normalized levels, `qcmsq`, and particle assignments round-trip. Two fits of one target on one ensemble survive in one collection. A multi-ensemble fit's outputs carry a joint `EnsembleKey`. Scoped edits have explicit ownership, failed batches leave the original intact, and presentation edits preserve identities. |
| 5. Native integration and migration (done, see deviations 11–14) | Fold `PointObsInfo` and the other key-bearing info classes into the composed `ObservableInfo`. Run the real and complex Sigmond cases, exercise older files and CLI workflows, and document the move from write-through `obs.update` and in-place edits to the snapshot methods. After the warning period, remove the `.data` setter and mark buffers read-only. Retire the legacy setters and internal equality paths. | The rename test passes with setters removed, and the buffer-alias test passes. Sigmond reads Python output in each exercised native mode and Python reads Sigmond output. Existing energy notebooks keep their filters and groupings. The active research code paths listed under [Tradeoffs](#tradeoffs-and-open-decisions) run without warnings. Any unsupported native capability is documented next to its fixture or validation rule. |

### Verification checklist

- Extend [index tests](../tests/test_correlator_index.py) and [lazy loader
  tests](../tests/test_lazy_loader.py) with exact versus Hermitian lookup, orientation,
  per-component origins, and same-name/different-simplicity records.
- Extend [observable element tests](../tests/test_observable_elements.py) with the same rotated
  matrix exported through both paths, two independently solved pivots with identical settings
  and labels, and selection before and after transpose or an axis rename.
- Extend [collection mutation tests](../tests/test_collection_mutation.py), [energy role
  tests](../tests/test_energy_roles.py), and [PyCalQ tests](../tests/test_pycalq_levels.py) with
  independent estimates, snapshot isolation, failed batch validation, and legacy-to-typed round
  trips.
- Use the [pivot oracle tests](../tests/test_pivot_oracle.py) with the real and complex builds,
  plus Sigmond-produced task XML, to prove native read and write compatibility. Test raw and
  connected data, explicit Re/Im, a Hermitian diagonal, and the bins-versus-samplings
  restrictions. Include cross-file same-header and different-draw cases before tightening
  compatibility checks.
- Compare metadata-only load and basis discovery against the existing [matrix
  benchmark](../benchmarks/correlator_matrix.py). Inspect sample reads and metadata allocation
  separately as the time span and basis grow.
- Test estimate-ref derivation:
  - The same file loaded twice gives equal refs, and a copy at another path gives different
    refs.
  - A fit whose model source changes gets a new ref, and a lambda model falls back to a run ID.
  - User-supplied samples reproduce their ref across runs.
  - Refs are equal across Python processes, which catches any use of `hash()`.
- Test the multi-ensemble cases:
  - A collection holding one level from two ensembles keeps both, and exact lookup by one
    ensemble's key finds one row.
  - A level at two rebinnings shares a key and keeps both estimates.
  - A multi-ensemble fit's outputs carry a joint `EnsembleKey`.
- Test the deprecation path: `.data` assignment and identity setters warn during the warning
  period, and once buffers carry `writeable=False`, element writes on eager and materialized
  lazy data raise.

The first design review ran 210 focused current tests and reproduced the first four failures
above. The second review reproduced the ensemble-hash and buffer-alias failures directly. Those
results describe the starting branch. Live Sigmond executable parity is an implementation
acceptance check.

## Implementation status, deviations, and findings

Updated 2026-12-10. Steps 0–5 are done on `pycalq-levels-convert`:

| Commit | Content |
| --- | --- |
| `c52f0e4` | Steps 0 and 1: regression tests, `EnsembleKey`, keys and estimate refs, (key, estimate) identity, snapshot methods. |
| `a43c14f` | Step 2: one native codec for reading and writing Sigmond record keys. |
| `e018564` | Step 3, part 1: typed correlator-path keys, operator qualification, derived pivot IDs, matrix bindings, index ambiguity diagnostics. |
| `b394bd8` | Step 3, part 2: per-cell estimate refs from import to export. |
| `2f88838` | Step 3, part 3: `PointObsInfo` replaces `AtObsInfo` and the array infos. |
| `abed502` | Step 4, part 1: typed energy keys and a key-based `EnergyTarget`. |
| `3d46618` | Step 4, part 2: derived arithmetic keys, operand keys and derived refs. |
| `5f1d4a7` | Step 4, part 3: validated collection edits, `rebind` and `lookup`. |
| `6bf066a` | Step 4, part 4: fit refs, fit-parameter keys and joint output ensembles. |
| `6d5f2b7` | Step 5, part 1: points and derived results become composed `ObservableInfo`s. |
| `55d8258` | Step 5, part 2: in-place identity and sample edits raise; buffers are read-only. |
| `357b244` | Step 5, part 3: research scripts migrated; `update_name`, `replace` and `SigmondData.ensemble_info` close the remaining in-place routes. |
| (uncommitted) | Step 5, part 4: Sigmond parity, older files and CLI workflows checked; no library change. |

Step 4 was split into four parts: energy keys, derived arithmetic, collection edits, and fits.
The fit part needed no change to `fitting/model_func.py` or `fitting/result.py`.

Step 5 is split by the decisions taken at its start (2026-12-10):
1. Fold only the generic infos (`PointObsInfo`, `DerivedObsInfo`) into the composed
   `ObservableInfo`. The energy and correlator classes stay as typed adapters over their keys.
2. Remove the `.data` setter and the identity setters now, and make buffers read-only.
3. Migrate the active research scripts (the NN_C103 level builders and the tetraquark
   `get_data.py`) to the snapshot methods in their own repositories.
4. Run the live Sigmond oracle with the complex build only, and the golden pivot tests against
   fixtures taken from `HEAD`. No real-number Sigmond build is installed.

After each commit the full test suite failed on exactly the tests that failed before this
work, compared by test ID. Those failures come from fixtures or a `sigmond_query` missing in
the development environment.

### Deviations from this plan

1. **`AtObsInfo` became `PointObsInfo`, not the composed info.** Removing `AtObsInfo` in step 3
   needed an info for points before step 5's composed `ObservableInfo` exists.
   - `PointObsInfo` is one generic subclass for a point of any non-correlator family.
   - Its identity is the `PointKey`: family, coordinate value, index, type, and component.
   - The family's descriptor (`EffectiveEnergyInfo`, `SeriesInfo`, `DerivedElement` or
     `PredictionSeriesInfo`) is an analysis association. It holds the effective-energy target
     and the presentation labels.
   - Editing `re_im` or the ensemble rebuilds the key, with the usual snapshot-edit warnings.
   - Step 5 should fold it into the composed info.
2. **Two step 4 keys moved into step 3.**
   - `DerivedSeriesKey` covers time-aligned arithmetic, and `PredictionSeriesKey` covers
     prediction series.
   - A time-aligned point operand is identified by its family and context, without its time,
     so every time of one series shares one derived family.
   - Other operands are still canonical records that embed the full ensemble description.
     Turning them into operand keys remains step 4.
3. **The new point record is a new kind, not a new version.**
   - Writes use obs kind `"point"` at metadata version 1. The record stores the element record,
     coordinate, value, labels, and `point_key`, a digest of the key that the reader verifies.
   - Version-1 `"at"` records still load. They are checked against their stored identity record
     and storage name, and they re-export under the point key's generated name.
   - The writer's collision check compares `point_key` as well as legacy identity records.
4. **Placeholder cells became series points.**
   - A user array's own info is a plain `ObservableInfo`.
   - Along a labeled `time` dim, a placeholder cell is a point of the array's generic series.
     The series is named by the array's ensemble-free record (`series_parent_record`) and the
     cell's non-time coords.
   - The time-series view and time-wise arithmetic therefore read every cell through keys, with
     no special case for placeholders.
   - A cell keeps the series it was created in, so stacking two copies of one generic series
     gives cells with equal keys. Before, each copy took an identity from its new position.
     `name_fn` remains a `from_data` argument for placeholder cells without a labeled time dim.
5. **The pivot ID is the full digest.**
   - `SinglePivot.identifier` is the 64-character digest of
     `derived_ref("single_pivot", input refs, settings and source coefficients)`.
   - `SinglePivot.label` is the 8-character display form used in overlap names.
   - Pivot files persist `input_refs`. A pivot read from an older file keeps its 8-character
     legacy ID until `with_inputs(matrix)` re-derives it.
6. **Array estimate refs come from cell refs.**
   - An N-D array whose cells all carry refs derives its own ref from them, with no hashing of
     samples.
   - Eager and lazy loads of one file therefore give equal matrix refs, and pivots solved from
     either have one ID.
   - Matrix assembly derives cell refs for the mirrored half of a Hermitian matrix (`flip`,
     `conjugate`), averaged pairs (`hermitian_average`), resampled bins (`resample`) and
     connected cells (`subtract_vev`).
   - A basis change keeps the refs of cells copied by unit selection. It derives the other cells'
     refs from the input matrix, the coefficients, and the pivot's ref, selected by
     (time, sink, source).

7. **Energy keys (step 4, part 1).**
   - `EnergyObsInfo.key` is an `EnergyKey`, a `NonInteractingEnergyKey` for an NI sum, or a
     `MomentumSquaredKey` for `qcmsq`. All three carry the sector, pivot-local `mode`
     (`rot_idx`), `normalization` (`ref_particle`), index, component and contract. Each projects
     back to `energy_type`, `rot_idx`, `ref_particle` and `sector_info`.
   - `EnergyKey` holds `frame` (`lab`, `cm`, or unknown), the single-hadron state, the level
     index, and the `shift` reference of `delab`/`decm`. The `qcmsq` key holds the decay
     `channel`, and the NI key its constituents.
   - The NI assignment of an unshifted level is an association, as planned. Assigning
     `ni_particles` on such a level no longer warns, and `with_observable_info` keeps its key
     and estimate. Two infos that differ only in that assignment now share a key; before, they
     had distinct generic keys.
   - A level whose name is not its canonical name keeps that name as the key's `token`, the
     scoped source token the plan names for an unresolved state. A canonically named level's
     key does not depend on its name.
   - `EnergyTarget` holds an `EnergyKey` and an uncompared ensemble description. Targets on
     rebinned copies of one ensemble are equal. Its persisted record is unchanged, so earlier
     effective-energy and prediction records load. `EnergyTarget.of(sector, ensemble, ...)`
     replaces the positional constructor.
   - File formats are unchanged: energies still persist their fields in `ObsMeta`.
8. **Derived arithmetic (step 4, part 2).**
   - An operand is identified by a digest of its observable key, not by its full record. A
     time-aligned operand drops its time, using its family or correlator series key. Rebinned
     copies of an operand therefore give one derived identity, and an energy's NI assignment no
     longer enters it.
   - A scalar `DerivedObsInfo` has a `DerivedKey`: operation, operand identities (constants
     included as their records), sector, index, component and contract. The contract stays
     nonsimple.
   - A result over several ensembles keeps the `indep` description but carries the joint
     `EnsembleKey`, persisted as an `ensemble_key` attr.
   - The derived identity record, and so the generated storage name, holds the ensemble IDs
     rather than the description. A record written before step 4 embeds the description; it is
     verified against itself, its storage name and everything but that description, and it
     re-exports under the new name. Its operand identifiers keep the old record-based form, so
     its key differs from the key of the same arithmetic recomputed now.
   - Arithmetic refs are `derived_ref(operation, input refs, constant records)`, and an array
     result derives each cell's ref from the operand cells' refs, selected by cell. No result
     samples are hashed.
9. **Collection edits (step 4, part 3).**
   - `obs.replace` and `obs.update` resolve every value, callables included, against the
     original rows, so keyword order no longer matters. The whole batch is validated on copies
     first: a rejected value raises with every row unchanged.
   - `obs.update` still writes through shared rows, which the analysis contract keeps for the
     warning period. An update that changes a key now warns (`SnapshotEditWarning`), and the
     row's ref becomes a `reinterpret` ref of the old one. A presentation update neither warns
     nor changes refs.
   - `collection.rebind(scope, replacement)` is the explicit-ownership form: it returns a new
     collection with the scope's rows, matched by object and in order, replaced. A scope not
     drawn from the collection raises.
   - `collection.lookup(key, estimate=None)` is the unique lookup. An ambiguous key raises,
     naming the competing estimates; `find()` stays first-match.
   - `samp.replace` used to set attributes on the `SamplingInfo` that copies share with the
     original, changing the original. It now replaces a copy.
10. **Fits (step 4, part 4).**
    - A run's ref is `derived_ref("fit", input refs, config)`. The config holds the objective,
      `use_correlation`, the resolved parameter set (start values, bounds, constraints), both
      minimizer configs, `x`, the sampling plan, the method (resampled, or Jacobian-synthetic
      with its draw seed) and the model identity. Each parameter, `chi_squared` and theory
      output is a `fit_output` ref of the run, selected by output.
    - Model identity covers `CallableModel` and `CallableXModel` around a plain function: its
      qualified name, a digest of its source, the parameter names and the bound `x`. A lambda,
      a closure, a function without source and any other `Model` class use
      `SamplingFit.run_id`, generated once per `SamplingFit`. The run ID is "persisted" only in
      the output refs; a written output reads back with an import ref. Unseeded synthetic draws
      get a fresh ID per run.
    - Parameter keys stay the `NamedKey` of the parameter name on the output ensemble. There
      is no namespace field, so same-named parameters of two fits on one ensemble share a key
      and keep distinct estimates, which is the "two fits of one target" case.
    - The output ensemble is the fit's ensemble, or, for a fit described by `indep` (the
      `from_model` default), the joint key over the fitted observables' ensembles.
    - The joint ensemble key moved from `DerivedObsInfo` to `ObservableInfo`
      (`ensemble_key`), so any info described by `indep` can carry one. Every kind persists it
      as an `ensemble_key` attr, and the decoder restores it.
11. **Composed infos (step 5, part 1).**
    - `ObservableInfo.of(key, association=..., ensemble_info=..., latex_str=...)` builds an
      info around a stored key. A `PointKey` or `DerivedKey` gives a composed info whose
      family descriptor or derivation is its `association`; a `NamedKey` gives a plain info.
    - What depends on the key type (generated name, context fields, default label, records,
      equality) lives in a role registered per key type by `metadata.py` and `arithmetic.py`.
      `type(info)` is `ObservableInfo` for both.
    - `PointObsInfo` and `DerivedObsInfo` remain as names, not subclasses. Calling them, or
      `PointObsInfo.of`, builds an `ObservableInfo`, and `isinstance` tests the stored key's
      type. Their obs kinds and records are unchanged, so files written before still load.
    - A composed info refuses attributes other than its context fields, display label and
      ensemble description, and its sector comes from its key.
12. **Setters retired (step 5, part 2).** The warnings of step 1 became errors with no
    further warning period, as decided at the start of step 5.
    - From code outside the library, setting an identity field of an info, moving an info to
      another ensemble, assigning `SigmondData.data` (eager or lazy), and an `obs.update` that
      would change keys all raise `SnapshotEditError`. It subclasses `AttributeError`, so code
      that probes for read-only attributes keeps working. `SnapshotEditWarning` is still
      importable but nothing emits it.
    - Library code still edits objects it is building; the check looks at the calling module,
      as the warning did. Editing the ensemble description to the same ensemble (a rebinning),
      the display label, and analysis associations such as an unshifted level's
      `ni_particles` remain allowed.
    - `.data` returns a read-only view of the buffer, so writing into it raises `ValueError`.
      No library code wrote into `.data`; tests that build fixtures in place use
      `tests/buffers.py`.
    - New `ObservableInfo.replace(**fields)` returns a changed copy. It is the info-level
      counterpart of `SigmondData.reinterpret`, which now uses it, and the replacement for
      editing a copied info.
    - The step 0 tests `rename_keeps_set_membership` and `replaced_view_does_not_alias_samples`
      now pass; their expected-failure markers are removed.
13. **Research migration (step 5, part 3).**
    - Two in-place routes ran through library code and so escaped part 2's check.
      `EnergyObsInfo.update_name()` now raises from user code when it would rename, and
      `SigmondData.ensemble_info = ...` raises when it would move to another ensemble.
    - `EnergyObsInfo.replace` keeps a canonical name canonical, so
      `level.reinterpret(energy_type="ecm")` renames `..._elab_0` to `..._ecm_0`.
    - The edited research files live outside this repository. None of them is committed, and
      copies of the originals are in the session scratchpad.
      - NN_C103: `levels/scripts/create_kbfit_levels.py`,
        `levels/scripts/build_levels_from_fullspectrum.py` and
        `levels/notebooks/create_all_levels.ipynb`. These files are untracked in that
        repository.
      - Tetraquarks: `common_analysis_code/src/tetraquarks/get_data.py`, which also holds
        earlier uncommitted edits.
    - The recipe applied:

      | Before | After |
      | --- | --- |
      | `new = deepcopy(obs)`; `new.observable_info.energy_type = t`; `update_name()`; `new.data = d` | `obs.reinterpret(energy_type=t, name=..., data=d)` |
      | `new = deepcopy(obs)`; `new.data = 0 * new.data`; `new.data[i] = ...` | build `d = np.zeros_like(obs.data)`, then `obs.with_data(d)` |
      | `info.name = "threshold_K_pi"`; `info.latex_str = ...` on an arithmetic result | `result.named("threshold_K_pi", latex=...)` |
      | `samp.observable_info.name = p`; `samp.observable_info.latex_str = l` | `samp.reinterpret(name=p).with_display(latex=l)` |
      | `samp.ensemble_info = other` | `samp.reinterpret(ensemble_info=other)` |
      | `info = info.copy()`; `info.re_im = "im"` | `info = info.replace(re_im="im")` |

    - Checks:
      - `build_levels_from_fullspectrum.py` ran with `FutureWarning`s as errors. Its outputs
        match the original script's run on the pre-step-5 library (`6bf066a`): the same 930
        levels by name, key and samples, and the same non-interacting level YAML.
      - `create_kbfit_levels.py` and the notebook are only compile-checked. They import
        `kbfit.kmatrix` and `kbfit.kbproject`, which the installed kbfit no longer has.
      - The tetraquark parser loaded both sectors with warnings as errors. Threshold naming
        and `mrefL` were exercised.
      - Three tetraquark paths fail for reasons that predate this work:
        - The joblib sampling cache holds infos pickled before `_sector_info` existed, and it
          fails on `6bf066a` too.
        - `DecayChannelInfo.get_channel_latex_str` no longer exists in kbfit.
        - `load_fit_results` passes `enable_caching`, which `SigmondLoader` no longer
          accepts.

14. **Sigmond parity, older files and the CLI (step 5, part 4).** No library change was
    needed. The checks ran on a copy of `tests/` in the session scratchpad, with the pivot
    fixtures taken from `HEAD`. The deletion of `tests/fixtures/pivot` in the working tree
    was left alone.
    - Sigmond binaries came from the local build at
      `~/code/lqcd/sigmond/build/cp311-cp311-macosx_27_0_arm64` (complex numbers). It is newer
      than `/opt/homebrew/bin/sigmond_batch`, and it also supplies `sigmond_query`.
    - Passed with `SS_REQUIRE_SIGMOND=1`:
      - the live complex build-and-rotate, connected-mode, overlap, mask, cut, reverse and
        improved-operator cases, and the empty-write case;
      - all 20 golden pivot cases (`cn_*` and `rn_*`), including the native read of a file
        that SigmondSamplings rotated;
      - the effective-energy kernel against Sigmond per sample.
    - Not exercised: the 9 live `rn_*` cases. They need a real-number Sigmond build, and
      none is installed.
    - With fixtures and `sigmond_query` present, the remaining suite failures come from test
      data missing in this checkout (`tests/data`, which also holds the fstream inputs), not
      from code. The full suite in the repository still matches the baseline failure IDs.
    - Real files were each read eagerly and lazily, with the same keys, refs and samples both
      ways. Each was rewritten, and the rewrite read back with the same keys and samples;
      `sigmond_query` reads every rewrite.
      - Sigmond rotated samplings (tetraquark a1g, 1089 correlator records).
      - Sigmond bins (tetraquark a1g, 17028 correlator records).
      - SigmondSamplings energy files written in June and November 2026 (930 and 184
        levels).
    - The `ss` CLI on real files, with `FutureWarning`s as errors:
      - `query info`, `query energy` and `query corr` work.
      - `convert` works on two fstream `.smp` files, using Sigmond's `sigmond_query`.
      - `edit` works for pruning, scoping, and retag with `--rename`. The retag gives the same
        keys and samples as on `6bf066a`.
      - `combine` merges two files with the same sampling.
      - Refusals that are correct: retagging every psq=0 level to `ecm` collides with the
        stored `ecm` levels; combining files with different samplings; `--add-ref` without
        `--tag-energy`.
    - Two behaviours predate this work and were left. See the findings.

- **Some refs still come from sample buffers.** Rebinning and `from_data` give buffer-derived
  refs, so their inputs are not recorded. Component projection is covered:
  `component()` keeps a real array's cell refs and derives a `component` ref from each complex
  cell's ref.
- **Ensemble descriptions remain in some identities.** `observable_record`, used for series
  wrapped from non-placeholder cells, still embeds the full `EnsembleInfo`. A `DerivedSeriesKey`
  takes its `time_extent` from the operands' description when their elements give none.
- **Time-aligned results over several ensembles have no joint key.** A `PointObsInfo` takes
  its ensemble from its description, so such a result is keyed on `indep`.
- **An energy's state has no assignment scheme or pivot ref.** The energy infos record
  `rot_idx` but not the pivot that defines it, and no named level-assignment scheme. Modes of two
  pivots with equal sector and `rot_idx` on one ensemble therefore share a key, as their
  generic keys did before.
- **A prediction's identity still compares its target record.** `PredictionSeriesInfo` equality
  uses its whole record, which includes the target's ensemble description. Rebinned copies of
  one prediction therefore compare unequal there, though their targets are equal.
- **Fit refs leave some inputs out.** An `x0` passed to a fit call is not in the ref, nor is
  model state outside the wrapped function's source (globals it reads, helpers it calls).
  Predictions and model functions built in `fitting/model_func.py`, and the `chi_squared`
  that `fitting/result.py` builds, keep buffer-derived refs.
- **A model cannot yet declare an energy target for a parameter.** Parameters are
  `NamedKey`s; an energy key comes only from reinterpreting the output.
- **The edit check is by calling module.** Code in `sigmondsamplings` or `slat` may still set
  identity fields, so a library bug could still rekey a shared info in place. The `.data`
  view is read-only, but the private buffer behind it is not.
- **A `samp.replace` keeps the row's estimate ref.** Changing the sampling plan of a row with
  a buffer-derived ref does not derive a new ref.
- **Collection queries still read info attributes.** `filter` and `group_by` work as before.
  Energy keys expose the same facet names, but no query runs on keys yet.

### Findings

- **Bug, predates this work: a file loses a lone lattice extent.** `EnsembleInfo.short_str`
  writes the packed header only when both extents are known and the bare ID otherwise. Writing
  an ensemble with one extent therefore reads back with neither. Two failures follow:
  - A time-aligned derived record stored in such a file fails its own identity check on read.
    This happens before step 3 as well (checked against commit `b394bd8`). Not fixed.
  - `INDEP_ENSEMBLE` is `EnsembleInfo("indep", 1, 1)`, whose third positional argument is
    `spatial_extent`. A scalar arithmetic result over two ensembles could therefore never be
    read back (checked against commit `abed502`). Part 2 fixes this case by keeping the
    description out of the derived identity record; the header behaviour is unchanged.
- **`ObsMeta` reserves the field name `key`.** It joins a row to its dataset and silently
  overwrites any metadata field of that name. This is why the point record's digest is stored
  as `point_key`.
- **`decode_metadata` checks every record against the single module `VERSION`.** A record kind
  cannot have its own version number without changing that check. That is why the `"point"`
  record is version 1.
- **Predates this work: a fit-spectrum file with one root `Info` over nested groups is not
  loadable.** Sigmond wrote such a file in June 2025 (`two_scalar_fields/.../3fit_spectrum/
  data/samples/*.hdf5`): an `Info` group at the root, beside `isosinglet_S0` and
  `single_hadrons`. The loader calls it "not a valid Sigmond HDF5 file" for every group
  choice. Commit `73df3b9`, before step 2, does the same. The later SigmondSamplings copies of
  these files load.
- **Predates this work: `ss edit --only` re-applies its scope after `--set`.** A retag such as
  `--where energy_type=delab --set energy_type=elab --only` therefore removes every
  observable, and the command refuses to write. Commit `6bf066a` does the same.
- **Python `==` merges `8` and `8.0`.** `PointKey` carries a `value_type` field so that integer
  and floating coordinates stay distinct keys, as the old identity records did.

## Tradeoffs and open decisions

- **Partially annotated files need reconciliation.** Exact equality keeps changing scientific
  knowledge visible. Comparing across differently enriched inputs may require an explicit merge
  of known fields before an exact join.
- **Scientific types take maintenance.** New quantity types need identity, projection, and codec
  rules. A named key and opaque extension preservation cover early uses while the semantics
  mature.
- **Research code edits copies in place.** A review of the 40 research notebooks and 92 scripts
  that import SigmondSamplings found no use of `return_type="dict"`, `obs.update`, or
  `obs.replace`. It found one `to_dict()` call, re-keyed immediately by `str(info)`. Every `+`
  combined disjoint collections. The dominant pattern is deep-copying an observable and then
  editing it:
  - About 113 lines in 32 files assign info fields such as `name`, `latex_str`, and
    `energy_type`.
  - 31 lines in 9 files assign `.data` or write into it.

  Many of these files are archived (`.old_rho`, `luscher_old`). The active paths are the
  NN_C103 level builders (`levels/notebooks/create_all_levels.ipynb` and
  `levels/scripts/create_kbfit_levels.py`, among others) and the tetraquark `get_data.py`.
  Migration examples should translate those idioms into `reinterpret`, `named`, `with_data`,
  and `with_display`. They should also show a filtered replacement rebinding the parent
  explicitly, and an explicit deduplication operation when desired.
- **Derived refs depend on fingerprints and source text.** A Sigmond-written file's fingerprint
  is its path, size, and modification time, so a copy gets new refs. A fit's model identity
  includes its source text, so a cosmetic edit changes the ref, while an edit to a helper the
  model calls leaves it unchanged. The persisted run ID covers models without retrievable
  source.
- **Historical files can lack pivot IDs and draw identities.** Browsing, plotting individual
  rows, and exact native lookup can still work. Combining those rows or qualifying a mode can
  require a user-supplied identity or alignment decision.
- **Two decisions belong to the first implementation review.** Choose how callers express a
  cross-file alignment assertion, and agree on the length of the warning period before `.data`
  and the identity setters are removed. The mechanism is settled above. The codec and
  correlator path can be developed while those interface decisions are reviewed.
