# Correlator averaging

`ss average` constructs symmetry-averaged correlator matrices in Sigmond HDF5
format. It preserves the configuration/bin axis. Source times and irrep rows
are measurements within a configuration, not independent statistical samples.
Bins inputs stay bins; samplings retain their draw axis. Optional resampling of
bins happens jointly after averaging.

Use a source-list recipe to combine source-resolved BL bins and equivalent
momentum frames and irrep rows in one run. The file form averages equivalent
channels within one file or group. A version-1 mapped recipe accepts explicitly
aligned bins or samplings with user-provided operator maps.

```bash
ss average raw.hdf5 -o averaged.hdf5 --normalise mean --dry-run
ss average raw.hdf5 -o averaged.hdf5 --normalise mean
ss query groups averaged.hdf5
ss query corr averaged.hdf5 --group GROUP --channels
```

`--normalise` is required: `mean` divides by the number of terms, `sum` does
not. With fixed complete coverage, `sum = K * mean`. This difference changes
correlator amplitudes and overlaps, even when a common factor cancels in a
GEVP. No normalization is inferred from a filename or chosen silently.

## Scientific contract

For aligned inputs the reducer computes, sample by sample,

    R_ij(t) = sum_k w_k d_ki conj(d_kj) C_k,ij(t) / Z,

where `Z = sum(w)` for a mean and `Z = 1` for a sum. Defaults are unit weights
and coefficients. Coefficients describe operators, so both matrix indices
participate. They are not cell-specific corrections or fitted signs.

Rows of the same irrep can be averaged when the interpolators use consistent
representation and embedding conventions. Momentum directions must belong to
the same orbit of the lattice symmetry group. Equal momentum squared alone
is insufficient: (3,0,0) and (2,2,1) at PSQ=9 are kept in separate groups.
Automatic planning assumes a cubic spatial lattice with full cubic symmetry
and a common Sigmond BL construction convention. It does not establish those
assumptions from numerical agreement.

Different operator constructions remain distinct basis elements, including
single-hadron/multi-hadron cross correlators. Spatial IDs, irrep occurrence
(CG) IDs and constituent order must not disappear in a many-to-one map.

The implementation follows the supplied averaging findings: explicit term
identity, name-based pairing, a separate matrix reducer, reference-compatible
names, required normalization, and native Sigmond parity tests. It does not
use one basis transform across frames, which would introduce cross terms.

References: [Basak et al., row averaging and variational analysis](https://arxiv.org/pdf/0709.0008),
[Bulava et al., source/row/direction averaging and configuration binning](https://arxiv.org/html/2307.13471v2#S2),
and the reference [sigmond_scripts naming function](https://github.com/andrewhanlon/sigmond_scripts/blob/master/analysis/tasks/average_corrs.py).

## Automatic Sigmond input

The simple file form groups BL operators by isospin, strangeness, full irrep,
momentum orbit and row. It pairs them by their averaged names, independently
of input ordering. Names follow `_getAveragedOperator` in sigmond_scripts,
including its NAME_MAP and CG index. Constituent spatial and irrep information
are included by default. `--no-spatial-info` and `--no-irrep-info` can remove
them; a collision within a raw channel is always an error.

The sample axis is the common ordered axis of one input file/group. Files
with independently constructed bootstrap draws must use the explicit recipe
form with actual draw identities, or be reduced from aligned configuration bins.

The planner also checks construction invariants beyond abbreviated names:
displacement, isospin coupling, constituent identities, and the simultaneous
cubic orbit of all constituent momenta. A matching display name cannot silently
combine different constructions in different frames.

Defaults are strict. An operator absent from any term raises with its channel;
`--basis-policy intersection` drops that operator everywhere. Missing cells or
unequal time coverage raise; `--time-policy intersection` retains only times
where every requested cell exists in every term. The report lists omissions.
Measured zeros count as data. No cell is zero-filled or given a smaller divisor.

`--tmin` and `--tmax` select inclusive separation bounds. `--channel` chooses
one averaged channel by its plan number or a unique label substring.
`--key-form` resolves ambiguous plain/HermMat stored forms. Automatic connected
or VEV averaging is not performed.

Off-diagonal Hermitian assembly uses `(C_ij + conj(C_ji))/2` when both directions
are stored, or the available direction/conjugate when only one is measured.
`--diagonal-imag zero` (default) projects the diagonal to real for Sigmond parity;
`preserve` keeps recorded complex diagonals for diagnostics. Existing matrix
assembly behavior is unchanged. Neither mode projects the whole matrix to real.
Inspect unprojected inputs for symmetry violations before discarding them.

Each orbit has its own HDF5 group. Orbit identity is preserved in its name and
manifest, since native PSQ-only labels cannot themselves distinguish all orbits.
Do not merge such groups solely by PSQ/irrep labels.

## Source-resolved BL bins

A version-2 recipe describes one replica and one HDF5 file or group per source
measurement. Every group must contain the same BL operator identities and raw
channels. Directions may differ across sources and channels. Use the same
configuration order, ensemble metadata, and omissions in every export, with
rebin factor 1. Supply the retained configuration IDs in actual bin order as
`REPLICA:CONFIG`. These IDs are assertions about the producer's bin order.

```toml
version = 2
kind = "sigmond"
replica = "r001"
phase = "raw"
nt = 128

[[sources]]
id = "t0-hit0"
file = "r001-src0.hdf5"
group = "bins"
key_form = "plain"
config_ids = ["r001:100", "r001:104", "r001:108"]
t0 = [1, 32, 125]

[[sources]]
id = "t16-hit0"
file = "r001-src16.hdf5"
group = "bins"
key_form = "plain"
config_ids = ["r001:100", "r001:104", "r001:108"]
t0 = [17, 48, 13]
```

Paths are relative to the recipe. Omit `group` when a file has a single data
group. Include a hit label in the unique source ID when multiple hits use the
same source time. Set `key_form` when the input stores both plain and HermMat
keys.

`phase = "raw"` applies an antiperiodic wrap sign and an extra backward minus
sign to matrices of single-baryon or ordered meson-baryon operators. Each raw
matrix must have a common propagation direction and phase rule. For matrices
requiring the correction, supply the temporal extent `nt` and one effective
origin `t0` per retained configuration, with the nominal offset and any
dataset-specific modulo already applied. The origin and selected separation
must lie in `[0, nt)`. Use `phase = "corrected"` for values to be used as
stored. In that case `nt` and `t0` may be omitted.

```bash
ss average --recipe sources.toml --normalise mean --tmin 2 --tmax 32 --dry-run
ss average --recipe sources.toml --normalise mean --tmin 2 --tmax 32 -o averaged.hdf5
ss query groups averaged.hdf5
ss query corr averaged.hdf5 --group GROUP --channels
```

The bounds are inclusive and apply to the stored source-sink separations.
Every source and raw momentum/row term must cover every selected separation in
its orbit, using either stored order of each Hermitian cell. Shared sparse
separations are valid. The matrix axis named `source` indexes source operators.
The mean divides by the product of the number of source measurements
and raw channels for that orbit. The dry-run and output manifest list the
resolved inputs, directions, phase rules, and each orbit's separations and
divisor. Add `--sampling jackknife` to jackknife the averaged configuration bins.
For the same workflow in Python, call
`average_file(recipe="sources.toml", output="averaged.hdf5", normalise="mean")`
from `sigmondsamplings`.

### Export raw BasicLapH records with Sigmond

Run one native Sigmond job per source using the corresponding BL correlator
files. Use the replica's common `MCBinsInfo` with the same `Omissions` and rebin
factor 1. Export the original plain `MCObservable` keys, with the stored
separations and the forward or backward flag on each original BL operator.
List every available real and imaginary component at each separation. For
example, this task exports one real part at separation 2.

```xml
<Task>
  <Action>WriteToFile</Action>
  <FileType>bins</FileType>
  <FileFormat>hdf5</FileFormat>
  <FileName>r001-src0.hdf5[bins]</FileName>
  <MCObservable>
    <CorrT>BL{nucleon P=(0,0,0) G1g_1 SS_0} BL{nucleon P=(0,0,0) G1g_1 SS_0} time=2</CorrT>
    <Arg>Re</Arg>
  </MCObservable>
</Task>
```

Use the retained configuration order from that export in `config_ids`.
The [implementation handoff](full_correlator_averaging_handoff.md) describes
the reference converter's origin and phase conventions.

## Explicit Sigmond maps and coefficients

GI names alone are insufficient for automatic equivalence inference. A recipe
can provide an explicit result-to-input map and configuration/draw identities:

```toml
kind = "sigmond"
basis_convention = "aligned"
result_operators = ["isotriplet S=0 PSQ=1 A1 AVG 0"]

[[terms]]
file = "row1.hdf5"
group = "bins"
sample_ids = ["streamA:100", "streamA:104", "streamA:108"]
operators = { "isotriplet S=0 PSQ=1 A1 AVG 0" = "isotriplet S=0 P=(0,0,1) A1_1 RAW 0" }
coefficients = { "isotriplet S=0 PSQ=1 A1 AVG 0" = [0.0, 1.0] }
```

Add one `[[terms]]` table per contribution. Every map must cover every result
operator exactly once, with unique raw operators from one channel. A complex
coefficient is `[real, imaginary]`; a real coefficient is a number. Each term
must have the identical ordered sample IDs, ensemble/binning context and
sampling plan. For samplings the IDs identify actual draws, including the full
estimate; merely numbering unrelated bootstrap samples does not align them.
Explicit recipes currently require complete common basis/time coverage.

## Python API

```python
from sigmondsamplings import average_matrices, averaging_plan

plan, = averaging_plan(index)
terms = [index.matrix(term.operators) for term in plan.terms]
result = average_matrices(
    terms,
    normalise="mean",
    result_operators=plan.result_operators,
    sample_ids=[configuration_ids] * len(terms),
    term_ids=[str(term.channel) for term in plan.terms],
)
result.matrix.write("averaged.hdf5", group="averaged", overwrite=True)
print(result.report)
```

The numerical API assumes the supplied basis orders were explicitly aligned.
It accepts complex per-term/per-operator `coefficients`, nonnegative `weights`,
`time_policy`, and `diagonal_imag`. It rejects nonfinite values, mixed momentum
orbits, attached VEVs and qualified pivot labels. Ensemble/SamplingInfo equality
alone is not accepted as evidence of sample alignment.

## Publication and verification

The file task stages all output groups in one sibling temporary file and
publishes only after every group is written successfully. Existing outputs
require `--overwrite`; input files cannot be overwritten. Dry-run writes
nothing. The JSON report is stored in `GROUP/AveragingManifest`, outside
`Values`; the standard Sigmond header and observable records remain unchanged.
The dataset form supports large input manifests without HDF5 attribute-size limits.

Optional `--sampling jackknife` or `--sampling bootstrap:N:SEED` resamples the
averaged bins jointly. Omit it to retain bins and choose statistical blocking
later. A GEVP/effective-energy fit remains a separate task.

The tests compare source-list means and sums against synthetic bins with
per-configuration phases, replica omissions, sparse separations, and a joint
jackknife. They also cover mapped coefficients, missing coverage, name
collisions, PSQ=9 output groups, and CLI roundtrips. The optional
`sigmond_oracle` test runs native CorrelatorMatrixSuperposition and reads an
SS output containing its manifest.

## Project adapters

Producer-specific raw file readers belong to their analysis projects. They can
construct `CorrelatorMatrix` instances and call the public
`write_averaged_matrices([(group, matrix)], output, manifest=report)` helper.
The helper publishes all groups atomically and records a JSON manifest; it
expects matrices whose averaging and diagonal policy have already been applied.
Explicit input recipes can set `key_form = "plain"` or `"HermMat"` per term
when a source contains both stored forms.
