# sigmondsamplings

`sigmondsamplings` is a python package for manipulating and analyzing lattice QCD Monte-Carlo data in `sigmond` format. The package provides python-native plotting, statistical analysis, and data management features not present in the [C++ `sigmond` software suite](https://github.com/jmeneghini/sigmond)..  This package is also useful for those who wish to work with or convert `sigmond` files without the overhead of the full C++ `sigmond` library.

# Features

- **File Loading/Writing**: View and manipulate `sigmond` binary fstream (`.smp`) and HDF5 (`.hdf5`) file formats. Both Monte Carlo *bins* and *samplings* file types are supported. Note: only HDF5 files can be written to, and reading fstream files requires `sigmond_query`, which is packaged with `sigmond` (this is the only use of `sigmond` in this package).

- **NumPy-Style Arithmetic Ops**: Sampling/bin data is stored in `SigmondSampling`/`SigmondBins` objects, which wrap `np.ndarray` while preserving convenient `ufunc` arithmetic and enforcing observable/resampling compatibility checks. Complex observables are stored in `sigmond` files as separate real and imaginary parts, but are merged into a single NumPy array when loaded.

- **Statistical Ops**: Core `SigmondSampling`/`SigmondBins` objects provide basic statistical information such as resampling means, confidence intervals, and standard errors. Metrics involving multiple observables are computed with `SamplingStats` (e.g. covariance and $\chi^2$). Multi-ensemble analysis is also supported, with covariance between different ensembles automatically set to zero.

- **Convenient Many-Observable Data Structures**: In-memory `ObservableCollection` objects act as queryable containers, providing batched accessors along with `filter`, `find`, `group_by`, and `sort` methods. `EnergyObsInfo` can be constructed by flexibly parsing observable names and extracting level info, which can then be stored in specialized `Single/MultiEnsembleEnergyCollection` objects with accessors like `irreps`, `psq_values`, and `group_by_irrep()`.

- **Operators and Correlation Matrices**: Sigmond's BL/GI operator labels, `CorrT` correlator keys and VEV keys parse into immutable, hashable objects (`BasicLapHOperator`, `GenIrrepOperator`, `CorrelatorAtTimeInfo`, `VEVInfo`) that print Sigmond's canonical short form. Loaded correlators carry typed infos, so they filter and group like other observables. A metadata-only `CorrelatorIndex` (`loader.correlators`) finds them, and `index.matrix(operators)` assembles a complete, labeled `(time, sink, source)` matrix with Hermitian completion, VEV subtraction (bins are resampled jointly before subtracting) and complex basis changes. See `docs/operators_correlators_api_design.md`.

- **Plotting**: General observable plots, such as histograms and corner plots, are provided by `SamplingPlotter`. Spectrum plotting of energy levels is provided by `SpectrumPlotter`, and `plot_fit_result` (in `fitting/fit_plotter.py`) draws data, error ellipses and a fitted model band on either backend.

- **Runtime Configuration**: Global `rcparams` support package-level defaults for plotting behavior, metric selection, confidence levels, color/marker palettes, and the `KnownEnsembles` XML database path. Settings can be temporarily overridden or saved/loaded from TOML config files.

- **CLI Utilities**: The package installs a single `ss` command. `ss query` inspects/queries files (`groups`, `info`, `obs`, `energy`, `corr`); `ss convert`, `ss combine`, and `ss edit` write HDF5 (convert an fstream/HDF5 file, combine several sampling files, or edit an observable set).

  `ss edit` retags observables as energy levels, rewrites attributes, adds derived observables, and prunes, all on the way to a new file:

  ```bash
  # interpret energy attrs and attach non-interacting pairs
  ss edit in.h5 out.h5 --tag-energy --ni-yml ni.yml --ref-particle N

  # add E/M_N reference levels for every level
  ss edit in.h5 out.h5 --tag-energy --add-ref N

  # fix a mis-parsed observable and resync its canonical name
  ss edit in.h5 out.h5 --tag-energy -w name=badname_0 --set psq=2 --set irrep=E --rename

  # prune to a spectrum captured earlier by `ss query energy --save`
  ss edit in.h5 out.h5 --spec spectrum.toml --only
  ```

  Selection (`-w/--where`, `--contains`, `--regex`, `--spec`) is the same filter language `ss query` uses. A scope says which observables an operation *touches*; everything else passes through untouched, and only `--only`/`--drop` change what reaches the output. For multi-step edits that need different scopes per operation, write them to a TOML recipe and pass `--recipe`; `--save-recipe` records what a flag invocation ran, for provenance and replay.


## Installation

`sigmondsamplings` is currently intended to be installed from source.

### Using `pip`

For a normal editable install:

```bash
git clone <repository-url>
cd sigmondsamplings
pip install -e .
```

For development, install the optional developer tools as well:

```bash
pip install -e ".[dev]"
```

### Using `conda`

If you prefer to manage the Python environment with `conda`, create and activate
an environment first, then install the package with `pip` inside that environment:

```bash
conda create -n sigmondsamplings python=3.11
conda activate sigmondsamplings

git clone <repository-url>
cd sigmondsamplings
pip install -e .
```

For development:

```bash
conda create -n sigmondsamplings-dev python=3.11
conda activate sigmondsamplings-dev

git clone <repository-url>
cd sigmondsamplings
pip install -e ".[dev]"
```

The core Python dependencies are installed automatically by `pip` from
`pyproject.toml`:

- `numpy`
- `scipy`
- `uncertainties`
- `h5py`
- `xarray`

### `sigmond_query`

HDF5 workflows are pure Python. Reading binary fstream (`.smp`) files
requires the `sigmond_query` executable, which is packaged with
[`sigmond`](https://github.com/jmeneghini/sigmond/tree/pip). Make sure
`sigmond_query` is on your `PATH` before loading `.smp` files:

```bash
which sigmond_query
```

`sigmond_query` is only needed for reading fstream files; it is not required for
writing or manipulating HDF5 files.

## Quick Start

The examples below use the small HDF5 fixtures committed under `tests/data/`.
Replace the path with your own `.hdf5` file in normal use.

### Load and Inspect Data

```python
from pathlib import Path

from sigmondsamplings import SigmondLoader

filename = Path("tests/data/energy_levels_samplings.hdf5")

loader = SigmondLoader(str(filename))
observables = loader.observables

print(loader.file_kind)        # "samplings"
print(loader.group)            # auto-detected HDF5 root group, if unique
print(len(observables))

ensemble_info, sampling_info, observable_infos = loader.get_file_info()
print(ensemble_info)
print(sampling_info)
print(observable_infos[0])
```

`loader.observables` is an `ObservableCollection`, so it can be queried without
re-reading the file:

```python
energy = observables.find(name="K(0)_elab")
kaons = observables.filter(lambda obs: obs.name.startswith("K"))

print(len(kaons))
print(energy.pdg_format())
```

### Work with Individual Observables

Each element is a `SigmondSampling` or `SigmondBins` object, depending on the
file type. These objects wrap the underlying NumPy data while keeping the
observable and resampling metadata attached.

```python
sampling = observables[0]

print(sampling.observable_info.name)
print(sampling.full_sample_value)
print(sampling.mean)
print(sampling.error)
print(sampling.confidence_interval(0.68))

shifted = sampling - sampling.mean # creates a new observable
scaled = 2.0 * sampling
```

Arithmetic between observables checks that the resampling data are compatible.
For example, two samplings from the same file can be combined directly:

```python
ratio = observables[0] / observables[2]
print(ratio.mean, ratio.error)
```

### Compute Multi-Observable Statistics

Use `SamplingStats` for quantities that involve more than one observable, such
as covariance matrices, correlation matrices, residuals, and $\chi^2$ values.

```python
import numpy as np

from sigmondsamplings import SamplingStats

subset = [observables[i] for i in [0, 2, 3, 4, 5]] # any iterable, including collections
stats = SamplingStats(subset)

print(stats.cov_matrix)
print(stats.corr_matrix)

theory_values = np.array(stats.val.mean)
chi2 = stats.chi_squared(theory_values)
print(chi2)
```

Covariances between observables from different ensembles are automatically set
to zero, while same-ensemble observables use the usual resampling covariance.

### Use Energy-Level Metadata

Sampled model predictions can be wrapped as coordinate-aware series:

```python
predictions = model.series([0.5, 1.5, 2.5], dim="time")
predictions.ts.at(1.5)
theory = fit_result.theory_series()  # wraps stored predictions; no reevaluation
```

Each prediction cell is a `PointObsInfo` whose key is a point of the prediction
series' family, with the immutable `PredictionSeriesInfo` attached. The series ID distinguishes prediction sets using coordinates,
normalized sample values and identity fields. Labels remain outside identity.
Coordinates retain fractional values for selection and plotting; effective
energies still require integer times. Optional `sector_info` and `target` provide
explicit physical context; parameter names do not establish it. The existing
model `__call__` still returns a scalar or list. Written prediction cells can be
reloaded and rebuilt with `SigmondData.from_collection(..., shape_by=["time"])`.
`FitResult.write_theory()` records prediction order alongside its coordinates,
so restored theory remains aligned even when storage keys sort differently.

Arithmetic creates `DerivedObsInfo` metadata, even for unary operations,
scalar scaling, or equal operands: `E` and `-E` remain distinct collection
entries. Generated identity includes the operation, ordered operand identifiers,
exact scalar arguments and numeric-array fingerprints; labels are separate.
Unary/scalar results retain source sector context. Multiple data operands retain
only sector fields known and equal in every operand. Arithmetic clears energy,
level and pivot-mode classification. Time-aligned results carry derived elements
and at-time cells, so `.ts` selection and SS HDF5 reconstruction remain available.
Matching source time offsets/extents survive; conflicting source offsets reject
a common offset query. Explicit domain methods such as `create_ref_sampling()`
establish their intended typed output metadata.

Energy-level observables can be parsed into `EnergyObsInfo` and stored in
specialized energy collections:

```python
from sigmondsamplings import SingleEnsembleEnergyCollection

energy_levels = SingleEnsembleEnergyCollection.from_collection(observables)

print(energy_levels.irreps)
print(energy_levels.psqs)
print(energy_levels.group_by_irrep().keys())
print(energy_levels.filter(irrep = 'A1g', psq = 0))
print(energy_levels.filter(irrep = ['A1', 'A2'], psq = 1)) # returns collections

```

Energy roles are explicit: `SHEnergyObsInfo(hadron="pi", psq=0)` describes a
single hadron (`particle` remains an alias). `EnergyObsInfo` uses
`ni_particles=(Particle("pi", 0), Particle("pi", 0))` for NI constituents or a
shift baseline; `non_interacting=True` marks an NI sum. The read-only `particles`
view remains available. Constituent order and repetitions are retained, and
constituent momenta do not determine the total sector momentum. For example,
an NI sum with unknown total PSQ is named `elab_ni_pi(0)_pi(0)`.

For a collection of explicitly described interacting fitted energies,
`ranked = fitted_energies.with_level_indices()` assigns ascending full-sample
ranks within each ensemble and exact sector. It returns the same collection
kind with independent metadata, preserves input order and resample values, and
keeps `rot_idx` distinct from `level_index`. Existing level assignments require
`overwrite=True`. Unknown PSQ/irrep, mixed energy/reference conventions,
nonfinite or complex full-sample values, repeated rotation indices, SH entries
and NI sums reject ranking. Generic collection deduplication still uses metadata
identity, so give distinct fitted estimates distinct identities before collection
construction.

### Plot an Energy Spectrum

Spectrum points use the full-sample value. By default their uncertainty is the
statistical error; bootstrap percentiles provide asymmetric bounds:

```python
from sigmondsamplings import plotting as ssp

reference = ssp.HMarker.from_sampling(
    energy_levels[0], percentiles=(16, 84), label="reference",
    ni_pair="N(0)N(0)",
)
axes = ssp.SectorSpectrumPlotter(energy_levels).plot(
    energy_type="ecm",
    percentiles=(16, 84),
    markers=[reference],
    backend="plotly",
)
axes.figure.save("spectrum.html")
```

Plotly HTML exports and embedded plots enlarge markers gently as you zoom in,
using the fifth root of the zoom factor up to 1.5 times their initial size.
Resetting the axes restores the initial sizes. This callback is included by
`save` and `embed_html`; direct use of the native Plotly figure does not include it.

`HMarker.hover` supplies interactive hover text without a visible annotation;
`label` supplies the visible annotation independently. This works on spectrum
and series overlays. Slat's `axes.hlines(..., hover=...)` also accepts a shared
string or one string per segment; Matplotlib ignores hover text.
In Plotly HTML exports, horizontal-line hover targets cover the visible line
and are refreshed on zoom, pan and resize to keep their screen spacing small.

`HMarker.from_sampling` retains the sampling and automatically shows its
full-sample energy in PDG notation with the Gaussian statistical error, followed
by the percentile bounds. Spectrum points use the same summary. `ni_pair` adds
the compact particle pair to a marker's summary; explicit `hover` overrides it.

`confidence_level=0.68` is an alternative to explicit percentiles. Both levels
and `HMarker.from_sampling` also honor `plot.error_metric="confidence_interval"`
and `plot.confidence_level`. Percentiles use bootstrap resamples, excluding the
full-sample entry, and are unavailable for jackknife data. The point remains at
the full-sample value even when it lies outside the percentile interval.

`energy_type=` filters the plotted data. All plotted groups must share the same
energy type and reference-particle normalization; labels come from those groups.
Colors follow `level_index`, so reordering or filtering levels preserves their
colors (missing indices use the first color). Columns are evenly spaced, with
vertical separators between outer groups rather than extra horizontal gaps.
`SpectrumStyle.group_separator_color`, `group_separator_linewidth`, and
`group_separator_linestyle` control the separators. They extend below the x-axis
as larger ticks; `group_separator_tick_length` sets that extension in points
(default 10). Automatic y limits include marker
lines and bands. Existing explicit axes limits are preserved; pass `xlim=` or
`ylim=` to override them.

### Work with Correlation Matrices

The loader gives every `<CorrT>` correlator and `<VEV>` observable a typed
info (`CorrelatorObsInfo`, `VEVObsInfo`), so correlators can be queried like
any other observable (`filter(obs_kind="correlator", time=8)`,
`ss query obs f.hdf5 --where obs_kind=correlator psq=0`). Building the index and
listing its contents never reads samples. A matrix request reads only the
selected cells and times, and never zero-fills a missing cell.

```python
from sigmondsamplings import SigmondLoader

loader = SigmondLoader("corrs.hdf5", lazy=True)
at_t8 = loader.observables.filter(obs_kind="correlator", time=8)
index = loader.correlators                        # CorrelatorIndex, metadata only
print(index.channels)                             # candidate bases, by channel

ops = ["pion P=(0,0,0) A1um_1 SD_5 D4", "pion P=(0,0,0) A1um_1 SS_1"]
matrix = index.matrix(ops, times=range(4, 21))    # Hermitian by default
c01 = matrix.correlator(ops[0], ops[1])           # 1-D SigmondData over time
print(c01.sel(time=8).full_sample_value)
print(matrix.diagonal().mean)                     # xarray over (time, operator)
print(matrix.at(8).as_xarray())                   # the (sink, source) matrix at t=8
print(matrix.key_form, matrix.stored.sel(time=8).values)  # how the cells were read
```

`matrix.values` is an ordinary N-D `SigmondSampling`/`SigmondBins`, so
statistics, arithmetic, `.sel`/`.isel` and `.to_collection()` work as usual.

For resampled matrices, `.ts` computes time-series behavior from coordinates
and cell metadata:

```python
from sigmondsamplings import SigmondData

eff = matrix.diagonal(component="real").ts.effective_energy(kind="forward", step=1)
print(eff.ts.axis.offset, eff.ts.axis.extent)  # display offset and calculation extent
print(eff.ts.elements)                       # one immutable element per operator
cell = eff.ts.at(8).isel(operator=0)          # source time 8, drawn at 8.5
window = eff.ts.window(6, 12)                 # inclusive, preserving input order
eff.isel(operator=0).ts.plot()

cells = eff.isel(operator=0).to_collection()
rebuilt = SigmondData.from_collection(cells, shape_by=["time"])
print(rebuilt.ts.axis.offset)                # recovered from cells; no stored axis state
```

Time coordinates must be unique finite real numbers. Floating coordinates stay
floating for selection and plotting; effective-energy calculations require
integer-valued times. A stack can contain series with different display offsets:
plotting resolves each series separately, while a common `.ts.axis.offset` query
raises. `x_offset=` explicitly overrides the plotting offset. SS HDF5 preserves
the cell metadata needed to recover these views after reading.
Operators may be given as short strings or as `BasicLapHOperator`/`GenIrrepOperator`
objects. One stored key form (`"HermMat"`, `"plain"`, `"SubVEV"`, ...) is used
per request; if a file holds several for the basis, the request raises and
`key_form=` chooses. Connected correlators use `subtract_vev=True` (pass
`sampling_info=` when the file holds bins), basis changes use
`matrix.transform(T, new_gi_operators)` (`C_new = T^H C T`), and
`matrix.write("out.hdf5", group=...)` writes keys that Sigmond reads back. To
fit a correlator, pass the 1-D series to `SamplingFit.from_data` with a model of
`x`. It uses the series' `time` coord as `x` (`x=` picks the dim by name). Complex
data must be projected to a real component first:

```python
from sigmondsamplings import CallableXModel, ParamSetSpec, ParamSpec, SamplingFit

series = matrix.diagonal(component="real").sel(operator=matrix.operators[0].coordinate)
model = CallableXModel(lambda t, theta: theta[0] * np.exp(-theta[1] * t), ("A", "E"))
param_set = ParamSetSpec(values={"A": ParamSpec(initial=1.0), "E": ParamSpec(initial=0.3)}).resolve()
fit = SamplingFit.from_data(series, model, param_set)   # fit.x holds the times
result = fit.fit_resampled()
```

The runnable [matrix example](examples/correlator_matrix.py) needs no fitting
library. `index.matrix(channel)` accepts a discovered channel, and
`index.correlator(op)` requests its diagonal. Single-correlator requests follow
the unique stored form; conflicting forms require `key_form=` (CLI:
`--key-form`). `matrix.transform(T, name="ROT")` generates GI labels from the
channel. `sel()`, `at()` and `correlator()` return ordinary `SigmondData`;
`select()` and `sel_times()` preserve the matrix wrapper and its provenance.

Indices snapshot mutable metadata. After renaming observations, call
`loader.refresh_correlators()` to rebuild; existing indices keep their original
metadata. Coverage and available bases check metadata, including usable real
parts, VEVs and compatible directions; assembly may still require a bins
resampling plan or encounter a read failure. Channels group physical quantum
numbers, so discovery can return separate forward and backward sub-bases.

`key_form` describes stored keys; `info.hermitian` requests averaging and
completion. A Hermitian request has already erased off-diagonal disagreement;
use `hermitian=False` to inspect the original directions. Numerical diagnostics
reject non-finite data. Forward effective energies need a positive integer step
and exact neighbouring coordinates, but no lattice extent. Symmetric kinds
require the extent. Existing coordinates with invalid samples follow the chosen
`on_fail` policy.

Operator strings, coordinates, XML and pickle preserve Python identity.
`to_sigmond()` retains Sigmond's exact stored-key spelling, including its lossy
tetraquark displacement omission; compatibility key export uses that spelling.

From the command line, `ss query corr` shows the same index:

```bash
ss query corr corrs.hdf5                          # stored series: sink, source, key form, times
ss query corr corrs.hdf5 --operators              # numbered operators (also --channels, --vevs)
ss query corr corrs.hdf5 --sink 0 --source 1      # one correlator over time
ss query corr corrs.hdf5 --matrix 0 --time 8      # a channel's matrix at t=8 (Hermitian by default)
ss query corr bins.hdf5 --matrix 0 --subtract-vev --sampling jackknife
```

Operators and channels are picked by their number in the listings or by label
(a short operator string, or a unique substring of the channel). Complex values
are shown as `re ± im i`; bins need `--sampling jackknife` or
`--sampling bootstrap:N[:SEED]` to subtract VEVs.

The benchmark in `benchmarks/correlator_matrix.py` times loading, the index
build, a one-time request and full assembly on a synthetic file.

### Write HDF5 Output

Only HDF5 output is written by this package. Use `SigmondWriter` to write a
subset, round-trip converted data, or newly constructed observables:

```python
from sigmondsamplings import SigmondWriter

writer = SigmondWriter(create_backups=False)
writer.write_hdf5("subset.hdf5", observables[:5], group="samplings", overwrite=True)
```

### Create Synthetic Data

Synthetic samplings are useful for tests, examples, and checking analysis code
without touching file IO:

```python
from sigmondsamplings import ObservableInfo, SamplingInfo, create_gaussian_sampling

sampling_info = SamplingInfo("bootstrap", 1000, seed=1234)
observable_info = ObservableInfo("synthetic", index=0, op_type="n", re_im="re")

synthetic = create_gaussian_sampling(
    mean=1.0,
    std=0.1,
    sampling_info=sampling_info,
    observable_info=observable_info,
)

print(synthetic.pdg_format())
```

See the `examples/` directory for complete scripts using the committed test
fixtures.

## Sampling Compatibility

Samplings are compatible for arithmetic operations if they have:
1. **Same `sampling_info`** (method, number of resamplings, seed)
2. **Same data length**
3. **Different `ensemble_info` is allowed** (enables multi-ensemble analysis)

### Outputs

- Arithmetic operations will create names for the output observables, then the user can edit these if desired

```python
result = observables[0] + observables[1]
result.observable_info.name = 'some_new_samp'
```

- To copy an observable such that its state isn't tied to the original, use `.copy()`

## Multi-Ensemble Analysis

SigmondSamplings automatically handles covariance between different ensembles:
- **Same ensemble**: Normal covariance calculation
- **Different ensembles**: Covariance = 0.0 (automatic)
- **Diagonal elements**: Always return variance (error²)


## Work in Progress

The project is still a work in progress, and will not support all sigmond observables. However, the hope
is the code is structured such that adding new observables is not too painful. Nonetheless, for analyzing spectrum data,
it is unlikely you'll run into any hurdles.

Some features exist as code but not have been fully tested/used. I would not waste your time. These include
- `fit.py`
- `fit_plotter.py`

## Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test module
python -m pytest tests/test_loader_writer.py -v

# Run with coverage
python -m pytest tests/ --cov=sigmondsamplings --cov-report=html
```

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

### Correlator averaging

`ss average raw.hdf5 -o averaged.hdf5 --normalise mean` averages equivalent
rows/momentum directions within aligned bins or resampling draws. Normalization
is required; complete basis/time coverage is checked, and different momentum
orbits stay separate. Explicitly mapped BL/GI inputs use `--recipe` with
[an averaging TOML](examples/average.toml). See [the averaging guide](docs/correlator_averaging.md)
for the Python plan/reducer, sample alignment, output manifests and optional resampling.
Raw producer formats belong in project adapters, which can use the public
`write_averaged_matrices` output helper.
