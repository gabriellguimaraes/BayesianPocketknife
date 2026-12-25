# BayesianPocketknife

A small, configurable toolkit for emulator-based Bayesian inference.

You give it four things:
- simulation tables: simulator outputs at a set of design points;
- parameter priors: uniform, normal or lognormal, optionally truncated;
- measurements;
- a YAML configuration.

It then runs a reproducible analysis end to end and writes each run to its own directory:
- a validated emulator;
- posterior samples;
- diagnostics, figures and a Markdown report.

It connects established libraries (scikit-learn, emcee) rather than reimplementing them.

Features:

- **Emulator.** PCA on standardized outputs, plus one Gaussian process per retained
  component (scikit-learn, ARD Matérn-5/2). Predictions carry a full covariance across
  observables, including the PCA truncation error.
- **Choice of emulator.** The GP hyperparameters can be the best fit (default) or averaged over
  their uncertainty, which gives honest error bars with few runs. GPy and surmise are available
  as other emulator libraries, and `bpk compare-emulators` compares them all on your data.
- **Noisy training data.** Simulators that average over finitely many events can supply
  standard errors, optionally with a correlation between observables, or also between design
  points (common random numbers). The emulator then predicts the noise-free mean.
- **Multifidelity emulation.** Runs of a cheaper, possibly biased model, at their own design
  points, can help emulate the expensive one. The model is autoregressive co-kriging per PCA
  component, and its cross-validation checks the gain against the expensive runs alone.
  Emukit's linear and nonlinear models are available as an option.
- **Validation.** A reproducible holdout split, with calibration metrics for the predictive
  uncertainty, plus a cross-validated check that warns when the emulator error is larger
  than the likelihood assumes.
- **Likelihood.** Gaussian, with the measurement covariance (diagonal or full) plus the
  emulator covariance at each parameter point.
- **Scale parameters.** Parameters that are not simulator inputs, such as an overall
  normalization, multiply chosen observables analytically. They are sampled with the
  others, but they are not emulated.
- **Sampling.** emcee, with convergence and stranded-walker diagnostics. Walkers can start
  from the prior or from optimized positions.
- **Sensitivity analysis.** Sobol indices (with SALib) of every observable and observable
  group, and which observable groups constrain which parameters, from a fast linearized
  analysis or exact leave-one-group-out reruns.
- **Calibration checks.** `bpk closure` analyses held-out design points as mock data and
  tests whether the posteriors are calibrated.
- **Outputs.** Posterior summaries, a posterior predictive check, figures and a
  `summary.md` report.
- **Reproducibility.** Inputs are archived with hashes and all seeds are recorded. A run
  can be repeated bit for bit from its resolved configuration.

## Install

Python 3.10 or newer.

```bash
pip install git+https://github.com/gabriellguimaraes/BayesianPocketknife.git
```

For development, or to run the examples and tests from a clone:

```bash
git clone https://github.com/gabriellguimaraes/BayesianPocketknife.git
cd BayesianPocketknife
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

This installs the `bpk` command and the `bayesian_pocketknife` Python package. For
[multifidelity emulation](#multifidelity-emulation) with Emukit's models, add the `emukit`
extra: `pip install -e '.[dev,emukit]'`. It installs Emukit and GPy; BPK's own
multifidelity emulator needs neither. The other [emulator libraries](#emulator-libraries) are
the extras `gpy` and `surmise` (surmise needs Python 3.11 or newer).

## Quickstart

```bash
bpk validate examples/synthetic/config.yaml   # check configuration and inputs; writes nothing
bpk run examples/synthetic/config.yaml        # about 10 s on a laptop
bpk closure examples/synthetic/config.yaml --jobs 4   # calibration check (see "Closure studies")
bpk sensitivity examples/synthetic/config.yaml       # before any data (see "Sensitivity analysis")
```

The run is written to `examples/synthetic/results/synthetic_example/<UTC timestamp>/`. Open
its `summary.md` and `figures/`. To repeat the run from the archived copies of its inputs:

```bash
bpk run examples/synthetic/results/synthetic_example/<timestamp>/config/resolved.yaml
```

A run stopped with Ctrl-C or by a batch time limit continues with `bpk resume <run directory>`,
once its emulator has been saved (see [Interrupting, resuming and extending runs](#interrupting-resuming-and-extending-runs)).

Exit status:

| Code | Meaning |
| --- | --- |
| 0 | The run completed |
| 2 | Invalid configuration or inputs; the message names the file, key or identifier at fault |
| 3 | The sampler checks failed, with `on_diagnostic_flags: fail` (see [Sampler start and checks](#sampler-start-and-checks)); for `bpk closure`, calibration flags with `closure.on_diagnostic_flags: fail` |
| 4 | `bpk run` or `bpk resume` was interrupted (Ctrl-C or SIGTERM); the message gives the command that continues it |

**Performance tip.** For small problems, multithreaded BLAS wastes CPU on tiny matrices.
`OPENBLAS_NUM_THREADS=1 bpk run ...` takes about the same wall time and uses roughly 10×
less CPU.

## Examples

- [`examples/synthetic`](examples/synthetic/README.md): a two-parameter toy simulator with
  nine observables. It comes in two variants, diagonal and full measurement covariance,
  and is a closure test against a known truth.
- [`examples/synthetic_crn`](examples/synthetic_crn/README.md): the same toy simulator with
  noisy training data simulated with common random numbers, so the noise is correlated between
  design points.
- [`examples/synthetic_multifidelity`](examples/synthetic_multifidelity/README.md): the same toy
  simulator as the target model, run at 12 points, helped by a biased source model run at 60.
- [`examples/trento_pbpb`](examples/trento_pbpb/README.md): TRENTo Pb–Pb initial conditions
  with seven parameters (proton and neutron Woods–Saxon radii and diffusenesses,
  reduced-thickness p, nucleon width w, fluctuation k) and 35 centrality-binned
  observables. The training data have finite statistics and correlated noise. The data are
  included, so running it does not need TRENTo (about 1 min).

## Inputs

All paths are resolved relative to the configuration file.

| File | Content |
| --- | --- |
| `parameters.yaml` | `schema_version: 1`; a list of parameters with `name`, `label`, `unit`, `prior` (see [Priors](#priors)), and, for [scale parameters](#scale-parameters) only, `scales` |
| `design.csv` | `design_id` plus exactly one column per emulated parameter (every parameter without `scales`) |
| `observables.csv` | `observable_id,label,unit`, optional `group`; extra columns are kept as metadata |
| `simulations.csv` | Long form: `design_id,observable_id,value`, plus `standard_error` when training noise is modelled. Every design × observable pair is required; no other columns |
| `simulation_correlation.csv` | `correlated_standard_errors` only: `observable_id_i,observable_id_j,correlation`, every ordered pair. One training-noise correlation shared by all design points or, with an extra `design_id` column, one per design point (every design point required) |
| `simulation_correlation.h5` | `design_correlated_standard_errors` only: the training-noise correlation between all design points and observables, as a factor (see [Noise correlated between design points](#noise-correlated-between-design-points-common-random-numbers)) |
| `simulation_banks.h5` | `design_correlated_standard_errors` only, optional: per-bank values for [closure from held-out banks](#closure-with-noise-correlated-between-design-points-held-out-banks), when the noise comes from a factor or bootstrap replicates (same format as `simulation_replicates.h5`, `kind: banks`) |
| `simulation_replicates.h5` | `design_correlated_standard_errors` only, instead of `simulation_correlation.h5` and the `standard_error` column: replicates of every simulated value (banks or bootstrap replicates), from which BPK estimates both (see [From replicates](#from-replicates-banks-or-bootstrap)) |
| `measurements.csv` | `observable_id,value,standard_error` (diagonal mode), or `observable_id,value` (full mode) |
| `measurement_covariance.csv` | Full mode only: `observable_id_i,observable_id_j,covariance`, every ordered pair including the diagonal |
| `truth.yaml` | Optional, for closure tests: `schema_version: 1`, `parameters: {name: value}` |
| `validation_design.csv` | With `closure.truths: validation_points` only ([Closure at validation points](#closure-at-validation-points)): the columns of `design.csv`, for points simulated apart from the design; all inside the prior |
| `validation_simulations.csv` | Same: long form `design_id,observable_id,value`, every point × observable; no `standard_error` |
| `validation_replicates.h5` | Same: replicates of every value, in the format of `simulation_replicates.h5` (`kind: banks` or `bootstrap`), from which each point's noise covariance is estimated |
| `source_design.csv` | With `emulator.settings.multifidelity` only ([Multifidelity emulation](#multifidelity-emulation)): the source model's runs, in the format of `design.csv`; their own points, which may include the design's. A parameter may be constant over the source runs, also at a value outside the prior (a source model without it), with a warning: only the design's runs then inform its effect |
| `source_simulations.csv` | Same: the source runs' values, in the format of `simulations.csv` (`standard_error` with the noisy modes, except with source replicates). An observable may be constant over the source runs, with a warning |
| `source_simulation_correlation.h5` / `.csv` | Same, with `correlated_standard_errors` (CSV) or `design_correlated_standard_errors` (HDF5): the source runs' noise, in the format of `simulation_correlation` |
| `source_simulation_replicates.h5` | Same, with `design_correlated_standard_errors`, instead of the above: the source runs' replicates, in the format of `simulation_replicates.h5` |

Tables are joined by identifier, so their row order does not matter. Parameters follow the
order of `parameters.yaml` and observables the order of `observables.csv`.

### Priors

Each parameter has an independent prior:

```yaml
    prior: {distribution: uniform, minimum: 0, maximum: 1}
    prior: {distribution: normal, mean: 0.4, sd: 0.15, minimum: 0, maximum: 1}
    prior: {distribution: lognormal, median: 1.0, sigma: 0.05}   # sigma: sd of ln(value)
```

- **Truncation.** `minimum` and `maximum` truncate a normal or lognormal prior, which is
  renormalized. A lognormal prior is always positive.
- **Emulated parameters** need both bounds, whatever the distribution, so the emulator is
  never asked for values far outside a finite range. Ideally the design covers that range.
- **Scale parameters** may be left unbounded, but their prior must be positive: a lognormal
  prior, or a uniform or normal one with `minimum > 0`. A lognormal prior suits a
  normalization known to a few percent.
- **Where the prior shape enters.** The prior density goes into the posterior. Prior draws
  (walker starts, Sobol sampling, scale-parameter truths of closure mocks) follow the prior's
  shape, through its inverse cumulative distribution function.

The loader rejects:
- duplicate or unknown identifiers;
- missing or non-finite values;
- invalid priors (for example a normal prior on an emulated parameter without `minimum` and
  `maximum`);
- incomplete tables;
- constant observables or parameters (over the source runs they only warn);
- repeated design points (combine replicated runs into one value and its standard error);
- unsupported columns, such as a `standard_error` column while `training_noise` is
  `deterministic`. Uncertainties are never dropped silently.
- asymmetric or non-positive-definite covariances, and correlation matrices that are not
  symmetric, unit-diagonal and positive semidefinite.

## Configuration

Every section rejects unknown keys. Options marked "only" have a single supported value.
They are spelled out explicitly, and any other value is rejected. Each run records every
default in `config/resolved.yaml`.

```yaml
schema_version: 1
run:
  name: synthetic_example     # required; letters, digits, . _ -
  seed: 12345                 # required; all other random streams derive from it
  output_root: results        # default "results"
inputs:                       # parameters, design, observables, simulations, measurements required
  parameters: parameters.yaml
  design: design.csv
  observables: observables.csv
  simulations: simulations.csv
  measurements: measurements.csv
  measurement_covariance: null   # required iff likelihood.measurement_covariance is "full"
  simulation_correlation: null   # required iff training_noise is "correlated_standard_errors" (CSV)
                                 # or "design_correlated_standard_errors" (HDF5)
  simulation_replicates: null    # design_correlated_standard_errors only, instead of the above:
                                 # replicates from which BPK estimates the noise (HDF5)
  simulation_banks: null         # optional per-bank values for closure (HDF5, kind banks)
  truth: truth.yaml              # optional
  validation_design: null        # with closure.truths: validation_points, and only then:
  validation_simulations: null   #   points simulated apart from the design (CSV, CSV, HDF5)
  validation_replicates: null
  source_design: null            # with emulator.settings.multifidelity, and only then:
  source_simulations: null       #   the source model's runs (CSV, CSV)
  source_simulation_correlation: null  # their noise, as simulation_correlation
  source_simulation_replicates: null   #   or as simulation_replicates
emulator:
  backend: sklearn            # or: gpy, surmise (see "Emulator libraries"; surmise has its own settings)
  method: pca_gp              # only
  settings:
    pca_components: 3         # required; at most min(n_train - 1, n_observable)
    input_scaling: training_bounds   # only
    output_scaling: standard         # or: measurement_sd (see "Output scaling")
    kernel: matern52                 # only
    optimizer_restarts: 3
    training_noise: deterministic    # or: independent_standard_errors, correlated_standard_errors,
                                     #     design_correlated_standard_errors
    truncation_error: training_residual   # only
    jitter: 1.0e-8                   # numerical regularization, not noise
    hyperparameters: optimized       # or: averaged (see "Averaging over the GP hyperparameters")
    averaging: null                  # with averaged only; its defaults are
    #   prior: saas                  #   or: weak
    #   draws: 32                    #   hyperparameter sets averaged in every prediction
    #   steps: 1000                  #   emcee steps per PCA component
    multifidelity: null              # or a block (see "Multifidelity emulation"):
    #   model: linear                #   or: nonlinear (implementation emukit only)
    #   implementation: builtin      #   or: emukit (extra 'emukit'; deterministic runs only)
    #   samples: 100                 #   Monte Carlo samples per prediction, nonlinear only
validation:
  method: holdout             # only
  fraction: 0.2               # required
  seed: 24680                 # required
  refit_on_all_data: true     # inference uses the emulator refit on all design points
  cross_validation_folds: 5   # emulator-error check in the likelihood's metric; null to skip
  source_counterparts: drop   # multifidelity only: or keep (see "Multifidelity emulation")
likelihood:
  family: gaussian            # only
  measurement_covariance: diagonal_from_standard_errors   # or: full
  emulator_uncertainty: true
  emulator_inflation: none    # or: a number >= 1, or cross_validated (see "Emulator error ...")
  discrepancy: none           # only
inference:
  engine: direct              # only
  sampler: emcee              # only
  settings:
    nwalkers: 32              # at least 2 x n_parameter
    nsteps: 5000
    discard: 1000
    thin: 1
    initialization: prior     # or: optimized (see "Sampler start and checks")
    # optimization:           # only with initialization: optimized; these are the defaults
    #   candidates: 4096      #   prior draws scored by the log posterior
    #   starts: 16            #   best candidates refined by L-BFGS-B
    #   window: 20.0          #   nats below the best optimum
    #   initial_scale: 0.02   #   initial ball sd, as a fraction of each prior width
    #                         #   (normal, lognormal: x sqrt(12) prior sds)
    on_diagnostic_flags: warn # or: fail
    moves:                    # proposal mixture (see "Proposal moves"); default: stretch only
      - {type: stretch, weight: 1.0}   # types: stretch, de
predictions:
  posterior_draws: 500
closure:                      # optional; used by `bpk closure` only
  truths: design_points       # or: validation_points (see "Closure at validation points")
  mocks: 100                  # default: min(100, design points inside the prior, or validation points)
  folds: 5
  inference: {}               # overrides of inference.settings for the mocks, e.g. {nsteps: 3000, discard: 1000}
  on_diagnostic_flags: warn   # or: fail (exit code 3 on calibration flags)
  held_out_banks: null        # with per-bank values: banks held out per mock (default: automatic; 0: off)
sensitivity:                  # optional
  enabled: true               # stage of `bpk run`
  samples: 4096               # Sobol base sample size (power of 2)
  second_order: false
  bootstrap: 200
  emulator_draws: 0           # e.g. 20: emulator-uncertainty bands for the indices
  draw_samples: 256           # Sobol base sample size per emulator draw (power of 2)
  constraints: fast           # fast | exact | both (exact needs a posterior: prior-based
                              # `bpk sensitivity config.yaml` then computes fast only)
  constraint_points: 200
  by_observable: true         # linearized constraints per observable too, not only per group
comparison:                   # optional; used by `bpk compare-emulators` only
  emulators: null             # a list of {name, backend, settings}; null: a standard list
```

**Choosing `pca_components`.** Run with a few values and compare the validation section of
`summary.md`:
- the held-out z-scores should have RMS ≈ 1;
- the component χ²/dof should be consistent with 1;
- the truncation-energy ratio should be ≈ 1.

Then take the smallest value that keeps the emulator error small compared with the
measurement errors.

**Output scaling.** Before PCA, each observable is centred on its training mean and divided
by a scale:
- **`standard` (default).** The scale is the observable's spread over the training points,
  so every observable counts equally when PCA chooses the components.
- **`measurement_sd`.** The scale is the observable's measurement standard error, the square
  root of the measurement covariance diagonal. PCA then favours the variation that the data
  constrain tightly, and the GPs model the combinations of observables the likelihood is
  most sensitive to.

The GPs are unaffected by the change of units, because each component's GP normalizes its
own target.

In tests on noisy heavy-ion simulations, `measurement_sd` gave a 10–25% lower held-out
emulator error in measurement units, with the same calibration. Adding components under
`standard` did not close the gap: the difference lies in which combinations the GPs fit,
not in truncation.

Caveats:
- **What it uses.** It uses the measurement *uncertainties*, never the measured values. The
  uncertainties are already part of the likelihood, which treats them as known. Errors
  derived from the measured values themselves (such as √N counting errors) still carry a
  little information about those values.
- **The emulator belongs to one measurement set.** Different error bars give a different
  emulator, so refit when the errors change, and keep this in mind when comparing analyses.
- **Poorly measured observables are emulated less accurately.** Their emulator uncertainty
  stays calibrated, so their posterior predictions are wider. Prefer `standard` if the
  emulator also serves as a general-purpose surrogate.
- **Correlations are ignored.** Only the diagonal of the measurement covariance is used, so
  this is a weighting, not a whitening.

Which to choose:
- **Check whether it matters.** The two settings differ only when observables vary across
  the design by different numbers of error bars. If the ratio of spread to measurement
  error is similar for all observables, the scales are nearly proportional and so are the
  emulators.
- **Prefer `measurement_sd`** for a final analysis of one measurement set whose
  uncertainties are settled, mostly uncorrelated, and of mixed precision across
  observables.
- **Prefer `standard`** in these cases:
  - one emulator serves several datasets, closure mocks with different covariances, or
    future measurements;
  - the error bars may still change;
  - predictions for poorly measured observables matter;
  - strongly correlated systematics dominate the measurement covariance;
  - the errors are counting errors from few counts.
- **To decide empirically,** run the validation under both and compare
  `error_vs_measurement.mean_chi2_per_observable` in `validation/metrics.json`, checking that
  calibration is similar. That metric uses the measurement covariance but not the
  measured values.

## Scale parameters

Some parameters do not need to be simulated, because their effect on the observables is
known exactly. Examples:
- an overall normalization of a yield;
- a luminosity or cross-section uncertainty;
- a conversion factor that enters some observables squared.

Declare such a parameter as a *scale parameter* in `parameters.yaml` with a `scales` list.
Each entry selects observables, either by `group` (from `observables.csv`) or by an explicit
list of `observables`, and gives their `power` (default 1):

```yaml
  - name: norm
    label: Overall normalization
    unit: ""
    prior: {distribution: lognormal, median: 1.0, sigma: 0.05}   # or uniform, normal
    scales:
      - group: multiplicity          # every observable in this group: norm ** 1
      - observables: [ratio_a]       # explicit ids: norm ** 2
        power: 2
```

How it works:
- **Sampling.** A scale parameter is sampled with the other parameters, but it is not an
  emulator input. `design.csv` contains only the emulated parameters, so one design serves
  any value of the scale parameters.
- **The model.** The model prediction is the emulator output at the emulated parameters,
  with observable l multiplied by F_l = ∏_k λ_k^(p_kl). Observables a parameter does not
  select have power 0. The emulator covariance is scaled by the same factors.
- **What is not scaled.** The measurement covariance stays unchanged. Design-coverage and
  extrapolation diagnostics consider only the emulated parameters.
- **Constraints.**
  - The prior must be positive: lognormal, or uniform or normal with `minimum > 0`.
  - Each observable gets at most one power per scale parameter.
  - Several scale parameters may act on the same observable; their factors multiply.

## Training noise

Simulators that average over finitely many events or samples produce outputs with
statistical noise. Interpolating that noise would understate the emulator's error and
overfit. Three settings of `emulator.settings.training_noise` cover this:

| Setting | Inputs | Noise model |
| --- | --- | --- |
| `deterministic` | `value` only | exact simulator evaluations |
| `independent_standard_errors` | `value`, `standard_error` | independent Gaussian noise per value |
| `correlated_standard_errors` | as above, plus `simulation_correlation.csv` | Gaussian noise with that correlation between observables at every design point |
| `design_correlated_standard_errors` | as above, plus `simulation_correlation.h5` | Gaussian noise correlated between observables and between design points (see [below](#noise-correlated-between-design-points-common-random-numbers)) |

Noise is treated as known. In the first three settings it is independent between design points.
- **In the GPs.** At each design point the noise is projected onto every retained principal
  component, and that projected variance becomes the component's GP observation noise. The
  GPs therefore predict the noise-free simulator mean.
- **In the truncation covariance.** The expected noise contribution is subtracted.
- **In validation.** Predictions are compared with noisy held-out values, so each
  comparison adds the target's own noise variance.

Observables computed from the same simulated events are usually correlated. For example,
centrality classes defined by percentiles of one sample share edges with their neighbours.
Use the correlated mode for such data. If the correlation is ignored, the noise on combined
directions is underestimated, and the validation reports retained-component errors that
are too large. The TRENTo example shows both modes.

The correlation can be given once for the whole design, or per design point when it varies
across the design (for example, when the relative size of the correlated observables
changes with the parameters). For the per-point form, add a `design_id` column to
`simulation_correlation.csv` and give the full matrix for every design point:

```text
design_id,observable_id_i,observable_id_j,correlation
d000,mult_0_5,mult_0_5,1.0
d000,mult_0_5,mult_5_10,0.31
...
```

With per-point matrices, each held-out point in the validation uses its own matrix.

### Noise correlated between design points (common random numbers)

A simulator run at every design point with the *same* random numbers (common random numbers,
CRN), such as nuclei_sampler's `inverse_cdf_v1` placement with a synchronized TRENTo, produces
noise that is correlated between design points: neighbouring points see nearly the same
fluctuations. Differences between design points are then much less noisy than the values
themselves. Use `training_noise: design_correlated_standard_errors`.

**Input.** `standard_error` stays in `simulations.csv`. The correlation goes in an HDF5 file
with exactly three datasets:

| Dataset | Shape | Content |
| --- | --- | --- |
| `design_id` | (n,) strings | every design point, in any order |
| `observable_id` | (m,) strings | every observable, in any order |
| `factor` | (n, m, r) floats | the noise of value (i, l) is `factor[i, l] · ξ`, with ξ ~ N(0, I_r) shared by all values |

The correlation between values (i, l) and (j, q) is the cosine of `factor[i, l]` and
`factor[j, q]`. Only these directions are used; the size of the noise comes from
`standard_error`. The factor form scales to large designs: its size grows as n·m·r, while a
full correlation matrix would grow as (n·m)².

- **From banks or bootstrap replicates:** give the replicates instead (next section); BPK builds
  the factor and the standard errors itself.
- **From a full correlation matrix** C of the n·m values (rows in design-major order):
  ```python
  eigval, eigvec = np.linalg.eigh(C)
  keep = eigval > 1e-12 * eigval.max()
  factor = (eigvec[:, keep] * np.sqrt(eigval[keep])).reshape(n, m, -1)
  ```
- **Writing the file** with h5py:
  ```python
  with h5py.File("simulation_correlation.h5", "w") as f:
      f.create_dataset("design_id", data=design_ids, dtype=h5py.string_dtype())
      f.create_dataset("observable_id", data=observable_ids, dtype=h5py.string_dtype())
      f.create_dataset("factor", data=factor)
  ```

#### Independent runs in this format

If no two runs share a column of the factor (each column is nonzero for at most one design point),
the runs share no noise, and BPK treats them as `correlated_standard_errors` with one correlation
matrix per run: each run's noise is known GP observation noise, its expected contribution is
subtracted from the truncation covariance, and the latent prediction has no noise term.
`bpk validate` and the report say so. For one fidelity that mode is the simpler way to give the same
noise; the format matters when only one of two fidelities uses common random numbers.

Zeros must be exact: the test is on the columns, not on the correlations they give. The
eigenvectors of a block-diagonal correlation matrix can mix the runs; use one Cholesky factor per
run instead. The file has n·m columns, (n·m)² numbers: 30 MB for 60 runs of 32 observables, 20 GB
for 500 runs of 100.

#### From replicates (banks or bootstrap)

Instead of a factor and standard errors, give replicates of every simulated value, and BPK
estimates both:

```yaml
inputs:
  simulation_replicates: simulation_replicates.h5   # instead of simulation_correlation
emulator:
  settings:
    training_noise: design_correlated_standard_errors
```

`simulations.csv` then has no `standard_error` column. The HDF5 file has three datasets,
`design_id` (n), `observable_id` (m) and `replicates` (n, m, R), and a root attribute `kind`:

| `kind` | Replicates | Noise factor |
| --- | --- | --- |
| `banks` | R independent banks of events; bank b uses the same random numbers at every design point | (O_b − mean) / √(R(R − 1)): the covariance of the estimate from all R banks |
| `bootstrap` | R bootstrap replicates of the value, resampling the same events at every design point (a paired bootstrap) | (O_r − mean) / √(R − 1): the covariance of the value itself |

The value in `simulations.csv` is the estimate you use: the mean over banks, or the estimate
from all events pooled. BPK warns if a value lies more than 4 standard errors from the mean of
its replicates, which usually means the files do not belong together. The standard errors are
the lengths of the factor rows.

```python
with h5py.File("simulation_replicates.h5", "w") as f:
    f.create_dataset("design_id", data=design_ids, dtype=h5py.string_dtype())
    f.create_dataset("observable_id", data=observable_ids, dtype=h5py.string_dtype())
    f.create_dataset("replicates", data=replicates)   # (n, m, R)
    f.attrs["kind"] = "bootstrap"
```

**How many replicates.** The noise factor is estimated from R − 1 deviations. On the synthetic
CRN example (40 design points, 5% of the noise not shared between design points), the latent
predictions' full χ²/m (the measure the likelihood uses; 1 = calibrated) was 1.9 with 10 banks
and 1.0–1.1 from 20 (RMS z 1.03 with 20, 0.99 with 120). A multifidelity toy with 20 banks per
fidelity agreed. **Use R ≥ 20**; BPK warns below it. The number does not grow with the design,
because the emulator never estimates the noise covariance between design points, only each
point's factor and its neighbours'. A paired bootstrap costs no extra simulation: resample the
proposal IDs, use the same resampled IDs at every design point, and recompute every observable,
including the centrality boundaries, in each replicate.

**How it is used** (the realized-output model, decision 44; version 0.9 replaced the treatment
before it).
- **The realized output.** CRN noise is a smooth function of the parameters: neighbouring design
  points see nearly the same fluctuation, and no number of design points can separate it from the
  simulator. So the emulator models the *realized output*, the simulator plus this realization of
  the shared noise, as one smooth function. PCA and the GPs are fitted to the noisy values as they
  are, and the truncation covariance is the training residuals' (nothing subtracted).
- **Noise not shared between runs.** Each component's GP learns a white-noise level for the part
  of the noise that is independent between design points (finite banks always leave some). The
  level is capped at the component's projected supplied noise, so it cannot absorb lack of fit,
  and is left out of predictions. The run summary reports it as a share of the supplied noise
  (`independent_noise_share` in the emulator metadata). A level that reaches its cap raises a
  warning: the values scatter as if their noise were not shared, so check the factor. On few
  points these maximum-likelihood levels run low (0.13 for a true 0.16), so they are only
  reported. With [averaged hyperparameters](#averaging-over-the-gp-hyperparameters) the level is
  not learned but set to π times the supplied noise (π: see validation below).
- **The latent prediction** adds the realized noise at the point, Φ(θ) Φ(θ)ᵀ: the supplied factor
  averaged over the design points near θ, with Gaussian kernel weights whose length scales are
  chosen by leave-one-out (the summary reports them and the leave-one-out error). The emulator's
  uncertainty on absolute levels therefore stays about as large as the shared noise, which no
  number of design points averages away. Its dependence on the parameters, which CRN makes
  precise, is learned well. Joint covariances between points include Φ(θ) Φ(θ′)ᵀ, and sensitivity
  draws (`emulator_draws`) use one draw of the shared noise for all components and points.
- **Validation, cross-validation and closure.** A held-out run that shares the training random
  numbers is the emulated realized output plus its own noise not shared between runs. These
  checks compare it with the emulator mean and the covariance of that noise: π times the run's
  supplied noise covariance, where π, the share of a run's noise that its neighbours' noise does
  not predict, is the leave-one-out error of the factor interpolation (`private_noise_share`).
  On the CRN example (8 of 40 points held out, 20 splits) the held-out full χ²/m was 0.96–1.12
  with 5% or 30% private noise, against 1.22–1.68 with the GPs' learned share. For closure mocks
  the noise realization of the mock's design point is taken as fixed across the posterior. With
  `likelihood.emulator_uncertainty: false`, these checks keep only that noise term
  (`emulator.noise_covariance`). With per-bank values, closure instead uses
  [held-out banks](#closure-with-noise-correlated-between-design-points-held-out-banks), whose
  noise is independent of the training noise.
- **Keep the emulator uncertainty on.** The shared noise leaves an error in the latent emulator
  mean about as large as the noise itself (Φ Φᵀ), and the emulator uncertainty is what carries it
  into the likelihood. With it off, closure and cross-validation cannot show what is lost: their
  held-out targets share the training noise. BPK then measures the ignored error instead, with the
  fold emulators at the held-out points: its variance relative to the measurement variance per
  observable, and the χ²/m it would add at the true parameters. It reports these in a warning, the
  run summary and the closure summary (`ignored_shared_noise_error` in the cross-validation
  metrics and in `closure/ignored_shared_noise_error.json`).

**What to expect.**
- On the CRN toy example (noise correlated 0.80–0.98 between design points on average), the latent
  predictions are calibrated against the true noise-free simulator: RMS z 1.04 over 12 noise
  realizations (at most 1.33 for any observable), full χ²/m 1.09. Noisy held-out values: RMS z at
  most 1.05 for any observable. The same data declared as `independent_standard_errors` give RMS z
  ≈ 2.4–2.9: the posteriors would be overconfident.
- On a smoother toy (decision 43's, 12–120 design points), the treatment before 0.9 was
  overconfident and grew worse with more design points (full χ²/m 4.7 to 19). It tried to
  separate the shared noise from the simulator, which the data cannot do. The realized-output
  model gave 0.9–1.15, with errors as small or smaller (0.036 against 0.045 at 120 points).

**Caveat: PCA truncation.** PCA chooses its components from the realized outputs, and the
truncation covariance is in-sample. The latent prediction's Φ Φᵀ covers the realized noise in the
discarded directions too, so its truncation part was calibrated on both toys. A held-out run that
shares the training random numbers gets only the truncation covariance there. With few design
points and no noise private to each run, that can be too small: full χ²/m 2.3 with 32 training
points on the smooth toy (1.0 with 96). Choose `pca_components` so that the truncation error is
small compared with the measurement errors.

## Sampler start and checks

By default the emcee walkers start from independent prior draws. That fails when the
posterior has local optima far below its main mode. A typical case is an informative
likelihood where the emulator extrapolates into a corner of the prior box. A walker that
starts in such a basin cannot leave it, because every stretch move towards the other walkers
lowers its log posterior. The posterior then comes out much too wide.

- **`initialization: optimized`.**
  1. Scores `candidates` prior draws by the log posterior.
  2. Refines the best `starts` of them with bounded L-BFGS-B.
  3. Starts every walker in a small ball around the best optimum, within `window` nats of
     it. If the optimum lies at the prior bounds of many parameters, so that hardly any point
     of the ball is inside the prior, the points outside are reflected at the bounds.

  Optima more than `window` nats lower get no walkers, and their number is reported. Optima
  within the window that are separated from the best by a log-posterior dip raise a flag,
  because emcee cannot weight separated modes reliably. The settings and the optima found
  are recorded in `inference/settings.json` and `inference/diagnostics.json`.
- **Stranded walkers are always checked.** A walker is flagged if it is ever too far below
  the ensemble median at the same step. This also catches a walker that escaped part-way
  through the retained chain.
  - **The limit** grows with the number of parameters: 27.6 nats for 2 parameters, 35.4 for
    7, 50 for 20. A healthy chain essentially never drops that far below its maximum:
    ½ χ² quantile, tail probability 10⁻¹².
  - **Measured:** in closure studies, healthy chains stayed within 18 nats, while stranded
    walkers sat 51 nats or more below.
- **`on_diagnostic_flags: fail`.** Ends the run when any sampler flag is raised. The chain,
  diagnostics, posterior table and a trace plot are kept for diagnosis.
  - `status.json` records the failure.
  - The summary marks the posterior as diagnosis-only.
  - `bpk run` exits with code 3.

  With the default `warn`, flags are reported as warnings and the run completes.

For sharply constrained posteriors use `initialization: optimized`; for unattended runs add
`on_diagnostic_flags: fail`.

**Proposal moves.** `moves` sets emcee's proposal mixture. Each step uses one move, chosen
at random with probability proportional to its `weight`.
- **`stretch` (default).** emcee's affine-invariant stretch move.
- **`de`.** Differential evolution: a walker jumps by a scaled difference between two walkers
  of the other half of the ensemble. It is affine-invariant too, and it often mixes much
  faster.
  - On a 6-parameter heavy-ion posterior it gave about 3× shorter autocorrelation times than
    `stretch` (τ ≈ 22 against 68) at the same cost, with the same posterior.
  - DE needs nwalkers ≥ 2 (n_parameter + 1), so that the difference vectors span every
    direction.

```yaml
    moves:
      - {type: de}
```

Mixtures such as `[{type: stretch, weight: 0.5}, {type: de, weight: 0.5}]` are allowed.
emcee's snooker move is deliberately not offered: in emcee 3.1.6 it samples a measurably
wrong posterior (widths about 0.67× the truth on a test problem).

Other sampler flags:
- fewer than 50 autocorrelation times after burn-in;
- burn-in shorter than 3 autocorrelation times;
- an autocorrelation time that cannot be estimated;
- extreme acceptance fractions;
- walkers with very low acceptance.

## Interrupting, resuming and extending runs

Long runs can be stopped and continued. emcee saves the walker positions, log posteriors and
its random state after every step in `inference/chain.h5`, so a continued chain is identical
to an uninterrupted one.

- **Stopping.** Ctrl-C, or SIGTERM (sent by batch systems such as SLURM at the time limit and
  by `scancel`), stops the run.
  - During sampling, the current step is finished first; a second signal stops at once, but
    never in the middle of writing a step to the chain file.
  - A signal the process ignores stays ignored (for example Ctrl-C for `bpk run ... &`
    started from a script).
  - The run is marked `interrupted` in `status.json` and in its summary, and `bpk` exits
    with code 4.
  - A run killed outright (SIGKILL, a node failure) keeps the status `running`. It can be
    resumed too: `status.json` is updated after every stage.
- **Resuming** finishes the run in its own directory:

  ```bash
  bpk resume <run directory>
  ```

  It reuses the archived configuration and inputs and the saved emulators and validation
  results, so nothing is refitted. It continues the chain from its last saved step, then runs
  the stages after inference. The outputs are those of an uninterrupted run. This works for
  runs that stopped in the inference stage or later; a run that stopped before its emulator
  was saved is rerun from its `config/resolved.yaml`. The message and the summary of an
  interrupted run give the command that applies.
- **Extending** a run, completed or not, writes a new run directory next to it, or under
  `--output-root` (for example when the run sits in a read-only archive):

  ```bash
  bpk resume <run directory> --nsteps 20000   # sample longer
  bpk resume <run directory> --discard 4000   # another burn-in, no sampling
  ```

  The new directory gets a copy of the run, with the new values in its
  `config/resolved.yaml`, and a copy of its chain, which is continued to `--nsteps`. The
  result equals a fresh run with these values, so rerunning its `resolved.yaml` reproduces
  it. The source run is only read. Use this when the sampler checks find too few
  autocorrelation times, also for runs that failed them with `on_diagnostic_flags: fail`.

Before anything is written, `bpk resume` checks that:
- no other process works in the run directory (each run holds a lock on `.bpk.lock` while it
  works);
- the archived inputs match their sha256 in `provenance.json`;
- the chain was sampled with the same walkers, seeds, start and moves;
- the log posterior recomputed at the last saved walker positions matches the values stored
  in the chain, within 10⁻⁶ nats + 10⁻⁷ × its size (rounding differs with the batch size and
  the CPU). Otherwise the emulator, the data or the code changed, and continuing would mix
  two posteriors in one chain.

`status.json` and `provenance.json` record each resumption (time, command, package
versions), and the summary says where the chain was continued. Runs written by earlier
versions, which do not store what resuming needs, are refused. The emulators are loaded with
joblib (pickle): resume only runs you trust. Where file locks are unsupported (some network
file systems), runs go ahead unlocked and `bpk resume` warns; make sure the run has really
stopped.

## Emulator error and small designs

With few design points per parameter, the emulator's error bars are often too small. The
Gaussian-process hyperparameters are fitted as if they were known exactly, and the PCA
truncation covariance is estimated from few residuals. The posteriors then come out
overconfident. [Averaging over the hyperparameters](#averaging-over-the-gp-hyperparameters)
removes the first cause.

In a calibration study on a two-parameter toy problem:
- 30 and 80 design points gave calibrated posteriors;
- 15 points gave joint 95% regions that held the truth only 88% of the time.

**The cross-validation check.** `validation.cross_validation_folds` (default 5) predicts every
design point with an emulator fitted without its fold. For each point it computes the
likelihood χ² per observable that the point's simulated outputs would produce as data at the
true parameters, using the likelihood's own covariance:
- the measurement covariance;
- the emulator covariance, if `emulator_uncertainty` is on, times the factor
  `likelihood.emulator_inflation` applies;
- the point's own simulation noise.

With a factor other than 1, the summary and `metrics.json` (`without_inflation`) also give the
value without it. A `cross_validated` factor comes from these same points, so the check with it
is not independent: use `bpk closure` to confirm the calibration.

**Reading the result.**
- **1** means the emulator error is as large as the likelihood assumes.
- **Above 1.10, with significant excess (z ≥ 3)**, the run warns, because the posteriors are
  likely overconfident. In the study, every 15-point design triggered the warning and none of
  the larger ones did.

**Where to look.**
- The value is in the summary's validation section and in `validation/metrics.json`.
- Per-point values are in `validation/cross_validation.csv`; the largest show where the
  emulator fails, often at the edges of the design.

**When it warns:**
- add design points (with source runs: target runs);
- or check the actual calibration with `bpk closure`;
- with `emulator_uncertainty: false`, the warning also means the emulator error should be
  included.

The check costs `folds` extra emulator fits per run.

**Along the parameter directions.** χ²/m averages over all m observables, but the posterior
responds to the emulator error only along the few directions in which the parameters move the
prediction. An emulator can understate its error there and still give χ²/m ≈ 1. The same
cross-validation therefore also estimates the factor *a* on the emulator covariance at which
the errors, projected on those directions, match their expected χ²:
- Per point, with Σ(a) = C_meas + a·S + N (S the emulator covariance, N the point's own
  noise) and J the Jacobian of the prediction (scale parameters at 1, as d/d log), the
  observed χ² is eᵀΠe, with Π the Σ⁻¹-projection on the columns of J. *a* solves
  Σᵢ eᵢᵀΠᵢ(a)eᵢ = Σᵢ tr(Πᵢ(a)(a·Sᵢ + Nᵢ)).
- **With noise shared between design points**, the cross-validation predicts the noisy value,
  and its whole covariance is multiplied, the terms driven by the noise model included. The
  likelihood multiplies the latent covariance, whose noise-model share differs. One factor
  for both assumes the noise model understates the error as much as the GP does. The run
  also reports the factor if the noise model were exact (only the GP and truncation terms
  inflated), its effect on the latent covariance, and both shares
  (`emulator_inflation.shared_noise`). A large gap means the choice matters. In the example
  below, 1.45 against 1.39, the common factor was the more conservative.
- The summary and `validation/metrics.json` (`cross_validation.emulator_inflation`) give *a*,
  its value per fold, a leave-one-fold-out standard error, and the χ² at a = 1 with its
  excess z. The z assumes independent points; one fold's errors are correlated, so the
  standard error is the better guide. The search spans 0.01–100. A factor at an end is reported
  as "at most 0.01" or "at least 100" (`factor_at_limit`), without a standard error; at least
  100 with `cross_validated` raises a warning, because the likelihood then uses 100, which may
  be too small.
- **The run warns** when *a* ≥ 1.2 with excess z ≥ 3 and nothing is inflated.
- **`likelihood.emulator_inflation`** sets the factor the likelihood multiplies the emulator
  covariance by: `none` (default), a number ≥ 1, or `cross_validated` (*a*, at least 1). The
  sensitivity analysis uses the same factor (the constraints, and the emulator-variance shares
  and uncertainty bands of the Sobol' indices); `bpk closure` estimates each mock emulator's own
  factor by cross-validating its training points (folds × `cross_validation_folds` extra fits),
  so no mock helps set its own factor.
- **Example.** In a 50-point application with five emulated and two scale parameters (57
  observables, training noise shared between design points), χ²/m was 1.04 while *a* was
  1.45 ± 0.14. Closure studies of the same mocks without and with `cross_validated` gave the
  joint coverage at 50/68/90/95 %, averaged over measurement draws:
  - design-point mocks: 0.44/0.61/0.84/0.90 without, 0.61/0.77/0.92/0.96 with;
  - held-out banks (simulation noise independent of the training noise): 0.36/0.54/0.80/0.88
    without, 0.48/0.66/0.88/0.94 with;
  - 30 validation points: 0.42/0.60/0.85/0.92 without, 0.52/0.70/0.91/0.96 with.

  The posteriors widened by at most 12 %. The joint check at the validation points alone was
  inconclusive (factor 1.17, 95 % interval 0.90–1.60).
- **Few runs per parameter make the factor rough.** Each fold's emulator has fewer points than
  the final one, which matters most when points are few. On random smooth test functions of
  three and five parameters (14 designs per size, five folds), the factor applied was more than
  1.5 times the one that 200 independent points needed in 14–79 % of the designs with 6 runs
  per parameter, 0–21 % with 10, and at most 7 % with 15 or more. Below 10 runs per emulated
  parameter (with source runs: target runs) BPK therefore says that the factor is rough. The
  covariance without a factor is often too small there as well: with 6 runs, by more than 1.5
  times in 7–93 % of the designs. Only more runs settle it.
- **Use.** The factor is a calibration, not a cure. Prefer adding design points; when that is
  not possible, use `cross_validated` and report the result with and without it. It assumes
  one common factor for the GP and truncation terms (and, with shared noise, the noise-model
  terms).

## Averaging over the GP hyperparameters

`emulator.settings.hyperparameters: averaged` replaces the best-fit Gaussian processes by an
average over all hyperparameter values the runs allow. It is off by default.

```yaml
emulator:
  settings:
    pca_components: 5
    hyperparameters: averaged
    averaging: {prior: saas, draws: 32, steps: 1000}   # these are the defaults; the line can be left out
```

**Why.** Each PCA component's GP has an amplitude and one length scale per parameter. The
length scale says how far one must move in that parameter for the output to change. The
default (`optimized`) takes the best-fitting values and then treats them as known. With few
runs several quite different values fit almost equally well, and each gives different
predictions. The best fit ignores this, so its error bars are too small.

**What it does.** An MCMC chain per component samples the hyperparameters from their
posterior, given the runs. 32 of the sampled sets are kept with the emulator, and every
prediction is the equal mixture of the 32 GPs: the mean of their means, and for the variance
the mean of their variances plus the spread of their means. Where the sets disagree, the
error bar grows. The components' overall means are averaged too, analytically.

**The prior.** Averaging needs a prior on the hyperparameters, and with few runs it matters:
- **`saas`** (default when averaging is on): *sparse axis-aligned subspaces*
  ([Eriksson and Jankowiak 2021](https://arxiv.org/abs/2103.00349)). It starts from the
  assumption that each component depends on **few of the parameters**, and that the others do
  nothing. A parameter counts only as far as the runs show that it does. Formally,
  1/ℓ_d² = τ² ρ_d (inputs scaled to the unit box), with ρ_d ~ half-Cauchy(1) per parameter,
  τ² ~ half-Cauchy(0.1) per component, and signal variance ~ Gamma(2, rate 0.15). This is
  BoTorch's model, with the noise taken as known.
- **`weak`**: treats all parameters alike, with length scales around twice the parameter's
  range within a factor of about e: ln ℓ_d ~ N(ln 2, 1). The signal variance is flat in its
  logarithm.

`saas` suits simulators whose observable combinations are each driven by a few parameters,
which is common. If you expect nearly every parameter to matter for every component, use
`weak`, or compare both with `bpk compare-emulators`.

**What it gained in one application.** U–U collisions with six emulated parameters,
independent runs, 57 observables, judged at 30 validation points. "Factor needed" is what the
emulator covariance must be multiplied by to match the actual errors along the parameter
directions (1 is right, above 1 overconfident):

| emulator | 15 runs: error, factor | 30 runs: error, factor | 60 runs: error, factor |
| --- | --- | --- | --- |
| best fit (default) | 0.32, 8.4 | 0.16, 2.6 | 0.110, 1.8 |
| averaged, `saas` | 0.27, 2.6 | 0.14, 1.1 | 0.096, 1.25 |
| averaged, `weak` | 0.31, 2.8 | 0.15, 1.15 | 0.099, 1.2 |

(Points taken as independent; for the averaged rows, the median of five seeds.) In closure at
the 60 runs' validation points, with the errors' correlation between points included, the best
fit needed 1.79 (95 % interval 1.31–2.56), `saas` 1.02 (0.75–1.45) and `weak` 0.98 (0.72–1.38).
The joint coverage at 50/68/90/95 %, averaged over measurement draws, went from
0.37/0.52/0.76/0.84 to 0.50/0.65/0.85/0.91 (`saas`), and the β₂ posterior widened by 4 %.

On 12 synthetic datasets per size whose functions really are GPs, the best fit needed median
factors of 4.4, 2.1 and 1.6, `saas` 1.2, 1.2 and 1.1, and `weak` 1.4, 1.4 and 1.1. Single
datasets scatter widely, above all at 15 runs (`saas`: 0.7 to 4.1). At 15 runs (2.5 per
parameter) averaging helps a lot but is not a guarantee.

**Cost.** Fitting takes seconds instead of a fraction of a second (about 1 s per component at
60 runs), and a prediction, hence the MCMC, 1.5 to 2 times as long. The time grows with
`draws`; 16 are a little noisier, and more than 32 gain little.

**What to check.**
- The run warns if a component's chain is too short (fewer than 200 independent draws) or if
  walkers were still far below the best fit after the burn-in. In both cases increase `steps`.
  With 20 parameters and exact runs, `saas` needed 3000.
- `summary.md` lists the median hyperparameters. A SAAS length scale far above 1 means that the
  runs show no dependence on that parameter.
- The checks of [Emulator error and small designs](#emulator-error-and-small-designs) work as
  before, and `likelihood.emulator_inflation` can be used on top. Usually one of the two is
  enough: averaging corrects the cause and also improves the predictions, the factor only
  widens the error bars.

**With common random numbers.** The GPs then model the
[realized output](#noise-correlated-between-design-points-common-random-numbers), and each has
one more unknown: the part of the noise that the runs do not share. The best fit learns it, and
with few runs mostly puts it near zero. Averaging does not learn it. It uses the estimate BPK
makes from the noise factor alone: the share of a run's noise that its neighbours' noise does not
predict (`private_noise_share` in the metadata). Factors needed at the 30 validation points,
jointly:

| emulator | U–U with CRN, 15 / 30 / 60 runs | synthetic, 15 / 30 / 60 runs |
| --- | --- | --- |
| best fit | 16 / 2.2 / 2.2 | 11 / 2.7 / 1.6 |
| averaged, `saas` | 1.3 / 0.9 / 1.4 | 1.0 / 1.0 / 1.0 |
| averaged, `weak` | 1.2 / 0.8 / 1.2 | 1.0 / 1.0 / 1.1 |

The synthetic data are ten datasets per size, drawn from GPs like the pilot's with its real noise
factor (medians; for U–U, the averaged rows are the median of three seeds). At 15 runs the best
fit depends on the optimizer's random starts: 12 to 16. The noise estimate alone does not do it:
best fits with it still needed 8.8, 2.2 and 1.8 on the U–U runs.

In closures of these U–U runs (30 validation points, `saas`), the joint coverage at 50/68/90/95 %,
averaged over measurement draws, went from 0.06/0.12/0.30/0.41 to 0.50/0.64/0.80/0.84 at 15 runs
and from 0.41/0.59/0.85/0.92 to 0.48/0.65/0.88/0.94 at 60. At 15 runs the posterior means also came
closer to the truth, by 9 to 26 % depending on the parameter.

**With source runs** ([multifidelity emulation](#multifidelity-emulation), `implementation: builtin`),
each component's model is target = ρ source + δ, and the chain samples all of it together: the
source's hyperparameters, those of the discrepancy δ, and ρ. The source and δ each get the prior
chosen above, and ln ρ ~ N(0, 1): ρ is positive, as in the best fit, and mostly between 0.4 and 2.7.
With 6 parameters that is 17 numbers per component instead of 8. Common random numbers work too; the
noise the runs do not share is then set for each fidelity from its own noise factor.

U–U collisions with 50 runs of Pb–Pb as the source. Factors needed at the 30 validation points,
jointly, for 15 / 30 / 60 U–U runs, and the emulator's rms error in units of the observables' spread:

| emulator | independent runs: factor | error | with CRN: factor | error |
| --- | --- | --- | --- | --- |
| best fit, with Pb–Pb | 8.3 / 2.4 / 1.5 | 0.20 / 0.14 / 0.10 | 10.2 / 2.6 / 2.2 | 0.23 / 0.19 / 0.18 |
| averaged (`saas`), U–U alone | 2.5 / 0.9 / 1.0 | 0.28 / 0.14 / 0.10 | 1.2 / 0.8 / 1.4 | 0.29 / 0.19 / 0.18 |
| averaged (`saas`), with Pb–Pb | 1.4 / 1.0 / 0.9 | 0.18 / 0.12 / 0.09 | 1.0 / 1.1 / 1.3 | 0.21 / 0.19 / 0.18 |
| averaged (`weak`), with Pb–Pb | 1.2 / 0.9 / 0.8 | 0.19 / 0.13 / 0.10 | 0.9 / 0.9 / 1.2 | 0.22 / 0.19 / 0.18 |

(Medians over seeds of the fit: five for the best fit, three for the averages.)

In closures at the 30 validation points (best fit → `saas`, both with Pb–Pb):

| U–U runs | factor needed | joint coverage at 50/68/90/95 %, averaged over measurement draws |
| --- | --- | --- |
| 15, independent | 6.6 → 1.5 (1.1–2.3) | 0.16/0.27/0.52/0.62 → 0.48/0.63/0.83/0.89 |
| 15, CRN | 10.2 → 0.9 (0.7–1.2) | 0.07/0.15/0.37/0.48 → 0.56/0.71/0.88/0.92 |
| 60, independent | 1.4 → 0.9 (0.6–1.3) | 0.44/0.60/0.84/0.90 → 0.53/0.69/0.89/0.94 |
| 60, CRN | 2.3 → 1.3 (0.9–2.0) | 0.44/0.61/0.84/0.91 → 0.48/0.65/0.87/0.93 |

(95 % intervals of the averaged factors in brackets.) With 15 independent runs one of the eight
parameters was still overconfident. In the other three averaged studies every parameter was consistent
with calibration. With 15 CRN runs the β₂ error also fell by 38 %. At 60 runs the parameter
errors did not change, and the posteriors widened by at most 9 %.

What to know:
- **The source helps most when target runs are few**: here at 15 runs, and little from 30 on.
- **More optimizer restarts are no substitute.** At 15 runs the best fit with a source often misses its
  best optimum with the default 3 restarts. With 40 it finds it, and still needs a factor of 8.5 to 9.5.
- **An unrelated source.** If its outputs vary in the same patterns as the target's, averaging mostly
  leaves it out. In a toy with exact runs the emulator's error grew by about 20 % with 8 or 16 target
  runs and not at all with 30. A source whose outputs vary in *other* patterns takes over part of the
  common PCA basis, and averaging does not prevent that: with 4 components and 16 target runs the error grew
  about fivefold, as for the best fit. The error bars stayed right in both cases. The run's
  cross-validation compares with the target runs alone and warns about negative transfer.
- **Error bars a little wide.** On synthetic data drawn from GPs the averaged covariance was about 1.5
  times too large (error bars 20 % too wide), with or without a source.
- **Cost.** With 60 U–U and 50 Pb–Pb runs a fit takes 22 s on one core instead of 12, and a prediction,
  hence the MCMC, 4.5 times as long.
- **Emukit's models** are best fits only: BPK stops with an error if they are combined with averaging.

## Emulator libraries

`emulator.backend` chooses the library that fits the emulator. Inputs, validation, likelihood,
closure and reports are the same for all.

| `backend` | What it is | Use it for |
| --- | --- | --- |
| `sklearn` (default) | BPK's PCA and GPs with scikit-learn; best fit or averaged | Everything |
| `gpy` (extra `gpy`) | The same model fitted by GPy, best fit only | A cross-check of the fit |
| `surmise` (extra `surmise`) | The BAND collaboration's [surmise](https://github.com/bandframework/surmise), with its own PCA, kernel and fit | An independent emulator |

`gpy` takes the settings of `sklearn`. With few runs the two can settle on different, almost
equally good optima; that is the ambiguity averaging deals with.

`surmise` has settings of its own:

```yaml
emulator:
  backend: surmise
  settings:
    method: PCSK                     # required; or: PCGP
    training_noise: independent_standard_errors
    pca_components: auto             # or a number (PCSK only; PCGP always chooses itself)
    truncation_error: training_residual   # or: library
    ignore_training_noise: false     # PCGP with noisy runs: must be true
```

- **`PCSK`** (principal components with stochastic kriging) uses every run's standard errors,
  so it needs noisy runs. It uses the errors' sizes only: BPK warns if the runs also have
  noise correlations between observables, which its fit leaves out.
- **`PCGP`** (Higdon et al. 2008) has no input for noise. BPK refuses noisy runs unless
  `ignore_training_noise: true` says to fit them as if they were exact.
- **`truncation_error`.** PCSK leaves the components it drops out of its error bars. BPK adds
  their covariance, estimated from the training residuals as for its own emulator.
  `library` gives surmise's own covariance unchanged (for PCGP, a variance per observable).
- **No covariance between points.** surmise gives none, so closure at validation points treats
  the emulator's errors at different points as independent, and its report says so. Bands on
  the Sobol' indices (`sensitivity.emulator_draws`) are not available.

Neither library supports noise shared between design points or multifidelity here.

### Comparing emulators

```bash
bpk compare-emulators config.yaml
```

This fits several emulators to the same runs and judges them at the same points, without any
inference. The points are the validation points if the configuration gives them
(`closure.truths: validation_points`), and otherwise the design points, predicted with the
same cross-validation folds for every emulator. The result goes to
`<output_root>/<run.name>-emulators/<timestamp>/`: `summary.md`, `emulators.csv`,
`comparison.json` (with every emulator's full settings) and `figures/emulators.png`. Per
emulator it gives:
- **error**: the actual rms error, in units of each observable's spread over the design;
- **stated error**: the rms of the emulator's own error bars;
- **factor needed**: on its covariance, so that the errors along the parameter directions are as
  large as stated; above 1, posteriors come out overconfident;
- the time to fit, and to predict for one MCMC step.

Prefer a factor near 1, then the smaller error. A factor well below 1 is safe but wastes
information.

By default it compares the configured emulator, scikit-learn's best fit, averaging with both
priors (and the configured `draws` and `steps`), GPy, and surmise's methods. With source runs, the
first three are fitted both with them (the linear model) and without. An emulator that is not
installed, does not support the data or fails is listed with the reason, and the others continue. To
choose them yourself:

```yaml
comparison:
  emulators:
    - {name: best fit}                                     # emulator.settings as configured
    - {name: 8 components, settings: {pca_components: 8}}  # with changes
    - {name: averaged, settings: {hyperparameters: averaged}}
    - {name: PCSK, backend: surmise, settings: {method: PCSK, pca_components: 8}}
```

Without `backend`, an entry uses the configured one. With another `backend`, only
`training_noise` carries over (between `sklearn` and `gpy` also `pca_components`,
`output_scaling`, `jitter` and `optimizer_restarts`), so an entry for `sklearn` or `gpy` needs its
own `pca_components` when surmise is configured. In the default list those entries take the
number of components surmise kept if it chooses the number itself. With another surmise
`method`, `pca_components` and `ignore_training_noise` do not carry over.

Choosing the emulator by its cross-validation on the design uses no measured values, so it does
not bias the posterior. If you choose by the validation points, those points no longer test
the chosen emulator independently.

## Multifidelity emulation

Sometimes the model of interest, the *target*, is expensive, and a cheaper model approximates it
(a coarser grid, fewer events, simpler physics). Runs of the cheaper *source* model can then help
emulate the target. The analysis stays at the target model:
- `design.csv` and `simulations.csv` hold the target runs;
- the measurement is compared with the target model;
- the source runs only train the emulator.

```yaml
inputs:
  source_design: source_design.csv          # the source runs' parameters, in the format of design.csv
  source_simulations: source_simulations.csv
  # With noisy runs, the source's noise files, in the format of the target's:
  # source_simulation_correlation (correlated or design_correlated_standard_errors), or
  # source_simulation_replicates (design_correlated_standard_errors)
emulator:
  settings:
    multifidelity:
      model: linear          # or: nonlinear (implementation: emukit)
      implementation: builtin
```

**The model.** Each retained PCA component follows the autoregressive model of Kennedy and
O'Hagan (2000):

    target(θ) = ρ source(θ) + δ(θ)

The source and the discrepancy δ are independent GPs, each a constant (its level's mean) plus an
ARD Matérn-5/2. The coefficient ρ > 0 is fitted with their hyperparameters. The whole model is one
GP over all runs, whose kernel on (θ, fidelity) is:
- between source runs: k_S;
- between a source run and a target run: ρ k_S;
- between target runs: ρ² k_S + k_δ.

Consequences:
- **Bias.** The source may be biased by an offset, a scale or a discrepancy that varies smoothly
  with θ.
- **Designs.** They need not be nested: the source design may include the target points or not.
- **Noise.** Both fidelities follow `training_noise`, each with its own files (below).
  - `independent_standard_errors` and `correlated_standard_errors`: each run's noise is fixed GP
    observation noise, as for a single fidelity.
  - `design_correlated_standard_errors` (common random numbers): each fidelity's realized output
    is emulated, with its own learned level of noise not shared between runs, as for a single
    fidelity (with averaged hyperparameters: its own set level). The target's latent prediction
    adds its realized noise, from the target runs' factor. Whether the two fidelities share random
    numbers needs no declaration: shared noise is part of both realized outputs, and the
    autoregressive model links them. On a toy with 20 banks per fidelity, the latent target
    prediction was calibrated either way (full χ²/m 0.99–1.16, RMS z 0.93–1.11) and more accurate
    than the target runs alone (relative error 0.033 against 0.038).
  - Common random numbers at one fidelity only: keep `design_correlated_standard_errors`, and give
    the other fidelity's runs a factor in which every run has columns of its own (zero in the other
    runs' columns): run i's columns hold L_i, with L_i L_iᵀ its noise covariance. These runs are then
    treated as independent ones, as with `correlated_standard_errors`
    ([below](#independent-runs-in-this-format)); the other fidelity is not affected.

**PCA basis.** Both fidelities share one basis:
- each fidelity is centred on its own mean;
- both are scaled by a common scale: the square root of the mean of the two fidelities'
  variances, or the measurement standard errors (`measurement_sd`);
- the basis is the leading eigenvectors of the average of the two fidelities' covariances, so
  each fidelity weighs equally, however many runs it has.

A source in other units, or of another normalization, would take over this basis. If the spread
(standard deviation over the runs) of any observable differs between the fidelities by more than
a factor 3, every source observable is first rescaled to the target runs' spread, noise included.
The summary says so, and `emulator/metadata.json` gives the factors (`source_output_rescale`).
Below that the outputs are left as they are: the ratio of spreads, estimated from few target runs,
would only add noise.

Predictions use the target runs' mean. The truncation covariance comes from the target runs'
residuals outside the basis. `pca_components` is checked against the number of target runs.

**Extrapolation.** The discrepancy between the models is learned from the target runs, so beyond
their range it is extrapolated even where there are source runs. The checks for posterior samples
and held-out points outside the training bounds, and the Sobol ranges, use the target runs' range.

**Validation.** The holdout and the cross-validation hold out target points:
- **Counterparts.** By default (`validation.source_counterparts: drop`), the source run at a
  held-out point's parameters is held out too. The point is then predicted as a new parameter
  point, which is the task inference faces. `keep` keeps that source run. Two runs are at the
  same parameters if every coordinate agrees within 1e-4 of its range. If many target runs have a
  source run within 5e-3 but not 1e-4, a warning asks whether the files round the same points
  differently.
- **Comparison.** The cross-validation also fits the same folds with the target runs alone. For
  each point it takes the squared error over the training variance, and tests the mean log ratio
  of the two against its standard error (|z| ≥ 2). If the target runs alone cannot be fitted in
  some fold, the comparison is skipped with a warning.
- **Warnings.** A source that makes the emulator worse is reported as negative transfer, with a
  warning. One cause is a source whose outputs vary in patterns the target does not have: they
  take up part of the common basis. A fitted ρ at its lower bound (0.01) means the source does not inform that component;
  the fit warns about that too.

**Emukit.** `implementation: emukit` uses [Emukit](https://github.com/EmuKit/emukit)'s models,
which need the `emukit` extra, on the same PCA basis:
- **`linear`** is Emukit's `GPyLinearMultiFidelityModel`, the same autoregressive model, so it
  cross-checks the builtin one. At fixed hyperparameters, the two agree to 1e-5 in the tests.
  Fitted with BPK's hyperparameter bounds, which BPK applies to Emukit too, their ρ agree to 0.4%
  on the toy.
- **`nonlinear`** models target(θ) = g(θ, source(θ)) (NARGP; Perdikaris et al. 2017). It suits a
  source related to the target nonlinearly. Its prediction is a Monte Carlo over the source's
  prediction (`samples` per point). It gives no joint covariance between points and no joint
  draws, so `sensitivity.emulator_draws` must be 0.
- **Noise.** Both take deterministic runs only: Emukit's noise is one level per fidelity.

**On the toy** ([`examples/synthetic_multifidelity`](examples/synthetic_multifidelity/README.md)):
12 target runs and 60 runs of a biased source.
- **Accuracy.** In cross-validation, every target point is predicted better with the source
  runs. The typical error ratio is 0.33, z = −4.3.
- **Calibration.** The likelihood χ²/m is 1.17, against 2.34 for the target runs alone.
- **Size.** Over random designs, the relative RMSE falls from 0.26 to 0.054 with 8 target runs,
  and from 0.10 to 0.044 with 12. With 24 target runs the two are about equal.
- **Closure.** At 30 validation points the posteriors are calibrated without inflation. The
  cross-validated factor, 2.3 from 12 target runs, is larger than those points need.

**Closure studies.** `bpk closure` works as with one fidelity ([Closure studies](#closure-studies)):
- **Design-point mocks** are held-out target runs. Each fold's emulator gets the other target
  runs and the source runs, without those at held-out target points
  (`validation.source_counterparts`). A study that would leave any fit fewer than two source
  runs is refused before anything is fitted.
- **Held-out banks.** When the source replicates are banks too, and as many as the target's,
  the same banks are held out of the source runs, because the two fidelities may share random
  numbers. Otherwise the source runs keep all their banks, and the summary says so. On the toy
  with shared random numbers the choice made no measurable difference, even with four times the
  simulation noise: noise common to all source runs shifts the source model as a whole, and the
  discrepancy takes that out.
- **Validation points** need the covariance between points, so the `nonlinear` model is refused.
  **Don't run the source model at them.** The study tests the emulator of `bpk run`, trained on every
  source run, and at a point with its own source run that emulator knows more than elsewhere. On
  rough toy functions with 16 target and 20 other source runs, its error at such points was 0.25
  measurement sd against 0.32 elsewhere, while the factor they needed was larger (1.60 against
  1.08), because the stated covariance shrinks more than the error. With 60 other source runs both
  differences were small (0.22 against 0.24, 1.16 against 1.03). `bpk closure` and
  `bpk compare-emulators` warn about such points (not with `source_counterparts: keep`), and their
  summaries count them.
- **Cost.** Emukit's `nonlinear` model is slow: about 8 minutes for 12 design-point mocks on the
  toy, against half a minute for `builtin`.

**Current limits** (decisions 43 and 45):
- **Fidelities.** Two.
- **Training noise.** Every mode for `builtin`; `deterministic` for `emukit`.
- **Few target runs.** By default the hyperparameters are plug-in estimates, as for one fidelity, so
  with very few target runs the predictions are often overconfident. The cross-validation check says
  so, but the factor it estimates is itself rough below about 10 target runs per parameter.
  [Averaging over the hyperparameters](#averaging-over-the-gp-hyperparameters) removes most of the
  overconfidence (`builtin` only).

## Sensitivity analysis

Three questions, answered at the end of every `bpk run` (`sensitivity.enabled`) and by
`bpk sensitivity`.

**1. Which parameters drive each observable? Sobol indices.**
- **What they measure.** For each parameter, the share of an observable's variance over the
  prior that it causes:
  - alone: the first-order index S1;
  - including its interactions with other parameters: the total index ST.
- **How they're computed.** [SALib](https://salib.readthedocs.io) samples the parameters
  (Sobol' sequences) and computes the indices with bootstrap confidence intervals.
  - The model is the emulator mean times the scale factors.
  - Parameters are drawn from their priors. Emulated parameters are restricted to the
    emulator's training bounds (the prior truncated there; with multifidelity, the target
    runs' range); the prior probability removed is reported.
- **What's reported:**
  - indices for each observable and each principal component;
  - for each observable group and for `all`: the observables' indices, weighted by their
    variance in units of the measurement standard deviation;
  - `observables.csv`, which gives each observable's prior spread over its measurement sd
    (how strongly it responds at all) and its emulator-variance share.
- **Emulator uncertainty.** With `emulator_draws: 20`, the indices are recomputed on joint
  draws of the emulator's GP functions, giving emulator-uncertainty bands. This costs about
  10 s per 20 draws at 2,000 points on TRENTo.

**2. Which observables constrain which parameters? Constraints.**
- **`fast` (default).**
  - **How.** A linearized Gaussian (Fisher-information) approximation averaged over 200
    posterior draws. It uses the full likelihood covariance, including correlations between
    groups.
  - **What it reports per observable group:**
    - the sd of each parameter with the group *alone*, over the prior sd (small: the group
      constrains it);
    - the sd *without* the group, over the sd with all observables (well above 1: the
      constraint depends on that group).
  - **Accuracy.** The summary compares the linearized sd with the MCMC posterior sd. Values
    near 1 mean the approximation holds.
- **`exact`.** Reruns the inference once per left-out group; `both` runs both methods. The
  reruns always start from optimized walker positions, because leaving observables out moves
  and widens the posterior.
- **Per observable.** With `by_observable: true` (default), each observable is also analysed
  on its own in the linearized method.

**3. How does each observable respond to each parameter?** The derivatives behind the
constraints, scaled to measurement sd per prior sd of the parameter, and averaged over the same
points. Signed, so they show direction, and per observable, so they show *where* along the
observables (centrality bins, for instance) each parameter acts.

The two answers differ, and both matter. On the TRENTo example:
- **Sobol indices:** over the prior, the variance of every group is dominated by `p` and
  `w`. The neutron diffuseness `a_n` has a total index of only 0.03.
- **Constraints:** once the data pin down `p` and `w`, `a_n` is still constrained to 0.38 of
  its prior width, almost entirely through `mean_S`. Without `mean_S` its sd grows 1.7×.
- **Agreement:** here the linearized and exact results agree to within 0.05.

**Commands:**

```bash
bpk sensitivity config.yaml                    # before any data: emulator fitted on all design
                                               # points, constraints averaged over the prior
bpk sensitivity --run <run directory>          # a completed run's emulator and posterior
bpk sensitivity --run <run directory> --exact  # plus the leave-one-group-out MCMC reruns
```

The standalone command writes to `<output_root>/<run.name>-sensitivity/<timestamp>/`, and a
run writes to its `sensitivity/` directory:
- `sobol_indices.csv`, `sobol_bounds.csv`, `observables.csv`, `constraints.csv`,
  `derivatives.csv`, `info.json`;
- figures in `figures/`:
  - by observable group: `sensitivity_sobol.png` (total and first-order indices) and
    `sensitivity_constraints.png`;
  - by observable, in panels per group: `sensitivity_sobol_observables.png` (indices along
    the observables, with bootstrap bands), `sensitivity_constraints_observables.png` and
    `sensitivity_derivatives.png` (the responses).

Observables without a `group` in `observables.csv` count as their own group.

- **In `bpk run` the stage is best effort.** If it fails, the run still completes with a
  warning, and `bpk sensitivity --run` can retry it.
- **`--run` checks the run first.** It refuses a run that failed before its posterior was
  valid, for example on sampler checks, or that lacks posterior samples.
- **Only use `--run` on run directories you trust.** It loads the run's emulator with joblib
  (pickle), which can execute code.

## Closure studies

A single closure test (one truth, one noise draw) says little about whether the posteriors
are *calibrated*, meaning the true value falls inside the 68% region about 68% of the time.
`bpk closure` checks this on your own configuration, without a simulator:

```bash
OPENBLAS_NUM_THREADS=1 bpk closure config.yaml --mocks 100 --jobs 8
```

How it works:
1. **Folds.** The design points are split into `folds` folds. Each fold gets an emulator
   fitted on the other folds, so a mock's truth is never in its emulator's training set.
2. **Mocks.**
   - Each mock takes a design point (with source runs: a target run) inside the prior: its
     parameters are the truth.
   - Scale parameters get a truth drawn from their prior and multiply the outputs.
   - The mock data are the simulated outputs plus a draw from the measurement covariance.
   - With noisy training data, the point's own simulation noise is added to the mock's
     covariance. Otherwise the posteriors would look too narrow for the scatter.
3. **Inference.** Every mock is analysed with the configuration's likelihood, priors and
   sampler. `closure.inference` can override sampler settings, for example shorter chains.
4. **Calibration.**
   - For each parameter, the quantile of the truth in its marginal posterior should be
     uniform over the mocks. So should the joint highest-posterior-density level of the
     truth.
   - The report gives coverage at 50/68/90/95% with binomial 95% bands, Kolmogorov–Smirnov
     uniformity tests (Bonferroni-corrected), the mean standardized bias, a coverage plot
     and rank histograms.
   - Each parameter and the joint posterior get a verdict: consistent with calibration,
     overconfident or underconfident. (Mocks at validation points share one emulator's error;
     their verdicts come from other tests, see
     [Closure at validation points](#closure-at-validation-points).)
5. **Linear check.** Each mock's error, linearized at its truth, is split into the model's
   part (emulator error and the mock's own simulation noise) and the measurement draw's part.
   The summary ("Linear check") and `calibration.json` (`linear`) give per parameter the RMS z
   of this closure's draws and with the measurement draw averaged out (exact in the linear
   model), the model part's RMS z against its predicted variance, and its share of the
   variance; and the joint coverage both ways (per mock in `mocks.csv`, `linear_*`). The
   prior bounds are ignored, so the 50 and 68 % numbers are the reliable ones.
   - **Closures of one `run.seed` share their measurement draws and scale-parameter truths.**
     Two closures that differ in the emulator (k, banks) are then one experiment for the
     parameters the measurement dominates. Compare them by the averaged numbers.
   - A model-part RMS z above 1 means the emulator covariance understates the error along that
     parameter's direction; see `likelihood.emulator_inflation`, which the mocks also use.

Results go to `<output_root>/<run.name>-closure/<timestamp>/`:
- `summary.md`;
- `closure/mocks.csv` (one row per mock), `closure/folds.csv`, `closure/calibration.json`
  (with validation points: `closure/validation_points.csv` and `closure/validation_check.json`
  instead of `folds.csv`);
- `figures/`;
- the same `config/`, `inputs/` and `provenance.json` as a run.

Each mock has its own seeds, so results do not depend on `--jobs`.

Limits and advice:
- **Where it checks calibration.** The truths are design points, not prior draws, so
  calibration is checked where the design has support. With about 100 mocks, only clear
  miscalibration is detectable.
- **Non-uniform priors.** Calibration is defined for truths drawn from the prior, while the
  design fills the prior box roughly uniformly. So each mock is weighted by the prior density
  at its truth (`prior_weight` in `mocks.csv`), and coverage, bias and the rank tests are
  weighted. Bands and tests use the effective number of mocks, which is reported and flagged
  when below a third of the mocks. Uniform priors give equal weights.
  - The weights assume the design is spread evenly over the prior's range, as a Latin
    hypercube or similar space-filling design is. A design drawn from the prior itself
    would be counted twice.
  - The study checks this assumption for each emulated parameter (a Kolmogorov–Smirnov test
    of evenness) and flags a clearly uneven design.
- **Sampler flags.** Mocks whose sampler raised flags are counted and reported; stranded
  walkers make posteriors too wide. For sharply constrained problems, set
  `closure.inference: {initialization: optimized}`. DE moves make the mocks about 3× cheaper.
- **Cost.** It is one inference per mock, so use `--jobs`. Each mock needs fewer steps than
  a final analysis, because only its quantiles are used.

### Closure with noise correlated between design points: held-out banks

With common random numbers, a design point's simulated values share their noise with the
training values, and the emulator has partly learned it. Mocks built from design points are
therefore easier than real data, which carry no simulation noise. With per-bank values (the
replicates with `kind: banks`, or `inputs.simulation_banks` when the noise comes from a factor
or bootstrap replicates), each mock instead holds out a group of g of the B banks:

- its emulator is fitted without the mock's fold, on the values without those banks,
  (B · value − their sum) / (B − g);
  - with the noise estimated from the banks, its noise is re-estimated from the other banks;
  - otherwise it is the supplied noise times √(B / (B − g));
- its data are the held-out banks' mean at the design point, plus measurement noise;
- its likelihood adds that mean's noise covariance, estimated without those banks.

The mock's simulation noise is then independent of its emulator's training noise, as real
data's is. Banks rotate over the mocks in B / g groups, so mocks in different groups have
independent noise.

**Choosing g (`closure.held_out_banks`).** The mocks' simulation noise is G r times the
measurement variance, with G = B / g groups and r the analysis's simulation variance over the
measurement variance (median). Few banks per mock make the mocks noisier than real data, and
the check less sensitive; many make few groups, whose mocks share their noise. By default BPK
takes G = round(1 / r) groups, at least 5, so the mock noise is about the measurement
variance. On the CRN toy example (120 banks, 40 design points, r ≈ 0.45, 40 mocks):

| Banks per mock (groups) | Mock noise / measurement | Joint 95% coverage, exact noise factor | Same, noise estimated from the banks |
| --- | --- | --- | --- |
| 1 (120) | 55× | 0.93, standardized bias up to 0.6 | 0.90, similar bias |
| 12 (10) | 4.6× | 0.88 | 0.90 |
| 24 (5), automatic | 2.3× | 0.90 | 0.93 |
| 60 (2) | 0.9× | 0.82 | 0.82 |

With 40 mocks none of these is flagged, and a coverage of 0.95 is uncertain by about 0.03.

The study warns:
- when the mocks' noise exceeds 3× the measurement variance;
- when there are fewer than 5 groups;
- when the noise is estimated from the banks and each mock's emulator has fewer than 20 banks.
  Its emulator is then more overconfident than the analysis's, which uses all banks, so the
  study is pessimistic.

**Limits.** The mocks' own simulation noise dilutes errors of about the same size as the
analysis's simulation noise, such as the error the shared noise leaves in the latent mean.
With `likelihood.emulator_uncertainty: false` the likelihood ignores that error. The mocks
contain it but are much less sensitive to it than the real analysis is affected, so BPK
measures it instead and reports it as with design-point mocks. On the toy with 40 mocks,
design-point and held-out-bank mocks both came out moderately overconfident without emulator
uncertainty (joint 68% coverage 0.45 and 0.47), but only the design-point study was flagged. The
check is most sensitive when the simulation noise is small compared with the measurement errors.

### Closure at validation points

Design-point closure tests emulators fitted without each mock's fold, at points the design was
built around. It cannot test the emulator the analysis uses away from its training points, and
with common random numbers it cannot see what the shared noise does to that emulator.
Validation points can: points simulated apart from the design, with random numbers of their
own. Simulate a few tens (an independent space-filling design over the prior box), give them
as `inputs.validation_design`, `validation_simulations` and `validation_replicates`, and set
`closure.truths: validation_points`:

- One emulator is fitted on all design points, as `bpk run` fits it (same seeds), with
  `likelihood.emulator_inflation` applied as in the run (`cross_validated`: the factor
  cross-validated on the design, as the run estimates it).
- **The emulator is checked at all validation points jointly.** The residuals (simulated value
  minus latent prediction) are projected on the directions the parameters move the predictions
  in, and their χ² is compared with its expectation under the emulator's covariance, the points'
  own noise and the measurement covariance (the parameter-direction statistic of
  [Emulator error and small designs](#emulator-error-and-small-designs)). The emulator's covariance is
  taken over all points at once, including between them (`PCAGPEmulator.joint_covariance`):
  the GP posterior covariance between points and, with noise correlated between design points,
  the part driven by the shared noise, which every point inherits. The report gives:
  - the χ² without inflation and at the factor applied;
  - the factor the points need, with a 95 % interval (the factors whose χ² excess lies
    within ±1.96 sd);
  - the same treating the points as independent, which overstates the evidence;
  - per point, χ² over its expectation and the distance to the nearest design point.

  This check needs about 56 × (points × observables)² bytes of memory: 0.16 GB for 30 points and 57
  observables, 5.6 GB for 100 and 100. A warning says when that is more than the computer has free.

  An applied factor outside the interval is a calibration flag, and so is a needed factor beyond
  100, unless the factor applied removes the excess. The search spans 0.01–100; an end there is open (below 0.01, the interval reaches 0, so an emulator accurate enough to need no
  inflation is not flagged when its uncertainty is left out).
- Each validation point also becomes a mock, as with design points: its parameters are the
  truth, scale parameters get prior draws, the data are its simulated values plus a
  measurement draw, and the likelihood adds the point's own noise covariance. Coverage, ranks
  and the linear check are reported as usual.
- **The mocks share the emulator's error**, so their errors are correlated and the binomial
  bands and uniformity tests, which assume independent mocks, overstate the evidence. Their
  verdicts come from shared-error tests instead. Each mock's analysis is linearized at its truth;
  with the emulator's covariance between the points (times the applied factor) and independent
  measurement and simulation noise, this gives the correlation of z = (posterior mean − truth) / sd
  between mocks and parameters. The prior is part of the linearized analysis: in a direction the
  data hardly constrain, the posterior mean stays near the prior's, and the error is the truth's
  scatter about it. Per parameter, the mean of z (bias) is compared with its standard
  error under that correlation, and the mean of z² (spread) with 1 (scaled χ²); jointly, the mean
  z vector with its covariance (χ²). All are two-sided and Bonferroni-corrected (family-wise 0.01).
  The report gives the effective number of mocks per parameter: what the mocks are worth for the
  bias. The coverages and the uniformity p-values are still shown, without verdicts
  (`calibration.json` keeps theirs as `uniformity_verdict`). A mock whose linearization fails is
  left out of these tests; the summary and the flags say how many (`mocks_left_out`).

On the synthetic CRN example (10 points; the emulator's errors in one observable correlate 0.66
between points on average), residuals drawn from the emulator's own joint error model give a
joint excess z with mean 0 and sd 1.0, and the 95 % interval covers the true factor 77 times in
80; treated as independent points the same z has sd 1.6. One draw of the factor is noisy and
skewed (at a true factor 1: median 0.69, 16–84 % 0.27–2.1), so read the interval. For the mocks
(their linearized analyses, with data drawn the same way), the shared-error bias z has sd
1.00–1.05, and the spread and joint p-values are uniform. With the standard error of independent
mocks the same z has sd 1.3–2.8: the first parameter's 10 mocks are worth 2.5–3.7 independent
ones.

The points' noise must be independent of the design's and of each other's: simulate each point
with random numbers of its own, not the design's common random numbers. BPK cannot check
independence from the design. Between the points, it warns when the replicates correlate
(median over observables of the mean correlation between points above 0.1 and 4 sd of
independent points), as when every point reuses one bank's random numbers. Bootstrap replicates
resampled separately per point cannot show this. Every point uses the configuration's measurement
covariance, and each point's noise covariance is estimated from its replicates (use more replicates
than observables).

## Statistical model

Notation: θ is the parameter vector, y the vector of m observables, and d the measurement.

**Emulator.**
1. Inputs are scaled to [0, 1] using the training-design bounds.
2. Outputs are scaled per observable, z = (y − m) / s: s is the training spread (`standard`)
   or the measurement standard error (`measurement_sd`).
3. PCA keeps k components W (k × m).
4. One GP per component score gives a predictive mean u_j(θ) and variance v_j(θ).

With D = diag(s):

    mean(θ)       = m + s ∘ (u(θ) W + c)
    C_emulator(θ) = D [ Wᵀ diag(v(θ)) W + S_trunc ] D

- **Truncation covariance.** S_trunc = RᵀR / (n_train − 1) is estimated from the training
  residuals outside the retained components. It is constant in θ and orthogonal to the
  retained components.
- **Training noise.** The noise covariance at design point i is E_i R E_i, with E_i the
  diagonal of its standard errors and R the noise correlation. In standardized units it
  is N_i.
  - Its projection (W N_i Wᵀ)_jj is the per-point observation noise of GP j.
  - Its expected contribution to the residuals, P N̄ P with P = I − WᵀW, is subtracted from
    S_trunc. The result is clipped to be positive semidefinite.
- **Training noise correlated between design points** (decision 44). The noise is εᵢ = Fᵢ ξ
  with ξ ~ N(0, I_r) shared by every design point; in standardized units Fᵢ becomes Aᵢ. Shared
  noise is a smooth function of θ that the data cannot tell apart from the simulator, so the
  emulator models the realized output g(θ) = h(θ) + A(θ) ξ (h the noise-free simulator):
  - PCA and the GPs are fitted to the noisy values as they are, and S_trunc is their residual
    covariance; nothing is subtracted.
  - GP j adds a learned white-noise level νⱼ for the noise independent between design points,
    capped at the mean of (W Aᵢ Aᵢᵀ Wᵀ)_jj, and left out of uⱼ and vⱼ. It is reported as a share of
    the projected noise, Σⱼ νⱼ / Σⱼ mean_i (W Aᵢ Aᵢᵀ Wᵀ)_jj.
  - The latent output differs from g by A(θ) ξ, estimated with Φ(θ) = Σᵢ wᵢ(θ) Aᵢ, normalized
    Gaussian kernel weights over the design points with length scales chosen by leave-one-out.
    Then C_emulator = Wᵀ diag(v) W + Φ Φᵀ + S_trunc, and between points the cross term is
    Φ(θ) Φ(θ′)ᵀ. The kernel's leave-one-out error, π = Σᵢ ‖Aᵢ − Φ₋ᵢ(θᵢ)‖² / Σᵢ ‖Aᵢ‖² (Φ₋ᵢ without
    point i), is the share of a run's noise that its neighbours' noise does not predict.
  - A simulated value with noise factor A* that shares the training random numbers is g plus
    its noise not shared between runs: the same mean, and π A* A*ᵀ in place of Φ Φᵀ. The
    held-out checks and closure mocks use this.
- **Multifidelity.** With source runs, each score j is the target fidelity's prediction of one
  joint GP over the source and target runs, with kernel ρⱼ^(l+l′) k_S,j + l l′ k_δ,j between runs of
  fidelities l, l′ ∈ {0 (source), 1 (target)}. The formulas above hold with that u_j and v_j:
  - W is the common basis (see [Multifidelity emulation](#multifidelity-emulation));
  - m is the target runs' mean, and s their common scale;
  - S_trunc comes from the target runs' residuals;
  - with noise correlated between runs, each fidelity has its own white-noise level, and Φ and π
    are the target runs'. A fidelity whose runs share no noise has fixed observation noise instead.
- **What the covariance describes.** C_emulator is the uncertainty about the simulator
  output at θ. It excludes measurement noise.

**Scale parameters.** With emulated parameters θ_e and scale parameters λ_k with powers
p_kl, the model is F(θ) ∘ mean(θ_e), with F_l = ∏_k λ_k^(p_kl). Its covariance is
diag(F) C_emulator(θ_e) diag(F). Without scale parameters, F = 1.

**Likelihood.**

    log L(θ) = −½ [ rᵀ C⁻¹ r + log det C + m log 2π ],
    r = d − F ∘ mean(θ_e),   C = C_measurement + diag(F) C_emulator(θ_e) diag(F)

It is evaluated with a Cholesky factorization: no explicit inverse is formed, and the
log-determinant is kept. Priors are independent: uniform, or normal or lognormal, optionally
truncated (and renormalized).

**Posterior predictive.** For posterior draws θ_s, three levels are reported:

| Level | Definition | Includes |
| --- | --- | --- |
| `emulator_mean` | mean(θ_s) | parameter uncertainty |
| `latent` | N(mean(θ_s), C_emulator(θ_s)) | + emulator uncertainty |
| `replicate` | latent + N(0, C_measurement) | + measurement noise |

**Approximations.**
- GP hyperparameters are plug-in maximum-marginal-likelihood estimates, unless they are
  [averaged](#averaging-over-the-gp-hyperparameters).
- There is no model-discrepancy term.
- Measurement and emulator errors are independent.
- Training noise is known, including its correlation (shared across the design, given per point,
  or between design points).
- Noise correlation between principal components is neglected in the GP fits. With noise
  correlated between design points, the predictive covariance includes it.

## Outputs

Each run creates a new directory, and a completed run is never changed. `bpk resume`
finishes an interrupted run in its own directory, and extends a run into a new one.

| Path | Content |
| --- | --- |
| `status.json`, `run.log` | Run status (running / completed / failed / interrupted), stage timings, warnings, resumptions; log with tracebacks |
| `summary.md` | Report: warnings, inputs, coverage, emulator, validation, sampler diagnostics, posterior, closure, posterior predictive, assumptions |
| `config/original.yaml`, `config/resolved.yaml` | Original configuration; resolved configuration with all defaults (rerunnable) |
| `inputs/` | Copies of all input files |
| `provenance.json` | Input hashes, package versions, Python and platform, seeds, git revision (when available), command |
| `data/` | Final parameter, observable and design order; observable metadata; covariance checks |
| `coverage.json` | Prior support compared with design coverage |
| `emulator_validation/`, `validation/` | Training-subset emulator; split, held-out predictions (CSV, plus NPZ with full covariances), metrics |
| `emulator/` | Emulator used for inference (`model.joblib`, `metadata.json`) |
| `inference/` | `chain.h5` (emcee native), settings, diagnostics, `posterior_samples.csv`, `posterior_summary.csv`, `closure.json`, `extrapolation.json` |
| `predictions/` | Posterior predictive summary (`emulator_mean`, `latent`, `replicate` levels) and draws |
| `sensitivity/` | Sobol indices, observable constraints (see [Sensitivity analysis](#sensitivity-analysis)) |
| `figures/` | Design coverage, validation, trace, corner, model vs measurement |

**Samples and checks.** Every row of `inference/posterior_samples.csv` is one posterior draw, and all
rows have the same weight. The parameters, `log_prob` (log posterior, not normalized) and
`log_likelihood` are there with every sampler; `step` and `walker` are emcee's. In
`inference/diagnostics.json`, `flags` (what the sampler's checks found; empty if nothing) and
`effective_sample_size` (per parameter) are there with every sampler; the other entries depend on it.

`bpk closure` and `bpk compare-emulators` write their own run directories; see
[Closure studies](#closure-studies) and [Comparing emulators](#comparing-emulators).

Emulators are saved with joblib. Load only files you trust.

## Python API

```python
import bayesian_pocketknife as bpk

record = bpk.run_analysis("examples/synthetic/config.yaml")   # same as `bpk run`
longer = bpk.resume_run(record.run_dir, nsteps=10000)          # same as `bpk resume --nsteps`

# Or step by step:
config = bpk.load_config("examples/synthetic/config.yaml")
data = bpk.load_dataset(config)
validation = bpk.validate_holdout(data.training_data(), config.emulator.settings, fraction=0.2,
                                  split_seed=1, fit_seed=2, measurement_cov=data.measurement_cov)
settings = config.emulator.settings
emulator = bpk.make_emulator(settings, seed=3).fit(  # PCAGPEmulator, or multifidelity
    data.training_data(), bpk.output_scale_for(settings, data.measurement_cov))  # None unless measurement_sd
prediction = emulator.predict([[0.3, 1.0]])        # .mean (1, m), .cov (1, m, m), .semantics
emulator.save("my_emulator")                        # bpk.load_emulator("my_emulator")

problem = bpk.Problem(bpk.Prior.from_parameters(data.parameters), emulator,
                      data.measurement, data.measurement_cov)
result = bpk.run_emcee(problem, nwalkers=32, nsteps=3000, discard=500, init_seed=4, sampler_seed=5,
                       initialization="optimized", moves=[("de", 1.0)])  # moves default: stretch
print(result.summary_table(data.truth))
```

`run_emcee` returns an `EmceeResult`, with the whole chain. `bpk.SamplerResult` is the part of it that any
sampler gives: `flat_samples()` (draws of equal weight), `flat_log_prob()`, `samples_table()`,
`summary_table()`, `parameter_names`, `settings` and `diagnostics`. Code that uses only these does not
depend on emcee. `record.inference` is such a result.

Scale parameters are passed to `Problem` as `scale_powers={"norm": powers}` (one power per
observable). With a dataset, use `scale_powers=data.scale_powers`; the emulator then sees only
the other parameters.

With `design_correlated_standard_errors`, `emulator.predict(points)` predicts the latent output
as always, and `emulator.predict(points, noise_factor=F)` (F of shape (n_point, m, r), in output
units) predicts simulated values that share the training random numbers and whose noise has
factor F, such as held-out design points (`data.simulation_noise_factor[rows]`). If the runs share no
noise ([independent runs](#independent-runs-in-this-format)), `data.simulation_noise_factor` is None,
`data.simulation_corr` holds their own correlation matrices, and `emulator.training_noise` is
`correlated_standard_errors`. Emulators of this mode saved before 0.9 must be fitted again.

`bpk.make_emulator(settings, seed)` builds the emulator the settings describe: `PCAGPEmulator`,
or with `settings.multifidelity` a `MultiFidelityEmulator` (Emukit: `EmukitMultiFidelityEmulator`).
Their training data carry the source runs as `TrainingData.source`, which `data.training_data()`
fills from `inputs.source_*`; `PCAGPEmulator` refuses training data that carry them rather than
ignore them. The settings also decide the library: `GPySettings` and `SurmiseSettings` (in
`bayesian_pocketknife.config`) give a `GPyEmulator` or a `SurmiseEmulator`.
`bpk.run_comparison("config.yaml").comparison.table` is the table of `bpk compare-emulators`.
`bpk.load_emulator(directory)` loads a saved emulator of any of these classes.

`Problem` depends on the emulator only through `predict(points) -> Prediction`. Other
emulators, or analytic test models, can therefore be plugged in without changing the
statistical model.

## Tests

```bash
pytest -q        # about 2.5 minutes
```

The suite checks:
- **inputs:** that inputs are invariant to row order, and that every rejection works;
- **emulator:** its predictive covariance against a Monte Carlo through scikit-learn's
  inverse transforms, and save/load equality;
- **training noise:** projected noise variances against Monte Carlo draws, and noise
  removal from the truncation covariance;
- **likelihood and sampler:** against analytically tractable posteriors, including a 1-D
  case that needs the log-determinant and a posterior with a trap optimum in a corner;
- **closure:** the synthetic example's emulator posterior against the exact-simulator
  posterior;
- **reproducibility:** a run repeated from its archived configuration matches bit for bit;
- **multifidelity:**
  - the autoregressive kernel's blocks and gradients;
  - the joint GP against the recursive predictor for nested, noise-free designs (Le Gratiet and
    Garnier 2014);
  - Emukit's linear model at the same hyperparameters;
  - the gain over the target runs alone, and negative transfer from a misleading source.

  The Emukit tests are skipped without the `emukit` extra.
- **averaged hyperparameters:** the likelihood, priors and predictions against scikit-learn and
  SciPy, with and without source runs, chains without stuck walkers, and wider error bars where the
  best fit is overconfident;
- **emulator libraries:** GPy against scikit-learn, and surmise through BPK against surmise called
  directly. They are skipped without the `gpy` and `surmise` extras.
- **resuming:** runs interrupted during sampling, during the optimized start, or after
  inference, then resumed, match uninterrupted runs bit for bit, and an extended run matches
  a fresh longer run.

## Limitations

- **Priors.** Priors are independent: uniform, normal or lognormal. Correlated priors are
  not supported.
- **Training noise.** It is treated as known, and replicated design points are not supported.
  With noise correlated between design points, the factor is supplied, or estimated from at
  least 20 replicates; the noise not shared between runs is learned as one level per component
  (with averaged hyperparameters: set from the factor).
- **GP hyperparameters and discrepancy.** By default the hyperparameters are plug-in estimates;
  averaging over them is an option, not available with GPy, surmise or Emukit. There is no
  model-discrepancy term. `likelihood.emulator_inflation` can compensate for the understated emulator
  error by one common, cross-validated factor; it does not model which terms are understated.
- **Multifidelity.** There are two fidelities, and Emukit's models take deterministic runs only
  (see [Multifidelity emulation](#multifidelity-emulation)).
- **Sampler.** There is one emcee ensemble, using stretch and/or differential-evolution moves.
  Separated posterior modes are flagged but not sampled correctly.
- **Closure tests.** A closure test at one point with one noise realization is a single
  check, not a calibration study.
- **Resuming.** Only `bpk run` can be resumed; an interrupted `bpk closure`,
  `bpk sensitivity` or `bpk compare-emulators` is rerun.

## License

MIT; see [LICENSE](LICENSE).
