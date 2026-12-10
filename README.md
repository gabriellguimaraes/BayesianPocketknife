# BayesianPocketknife

A small, configurable toolkit for emulator-based Bayesian inference.

You give it four things:
- simulation tables: simulator outputs at a set of design points;
- parameter priors;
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
- **Noisy training data.** Simulators that average over finitely many events can supply
  standard errors, optionally with a correlation between observables. The emulator then
  predicts the noise-free mean.
- **Validation.** A reproducible holdout split, with calibration metrics for the predictive
  uncertainty.
- **Likelihood.** Gaussian, with the measurement covariance (diagonal or full) plus the
  emulator covariance at each parameter point.
- **Sampling.** emcee, with convergence and stranded-walker diagnostics. Walkers can start
  from the prior or from optimized positions.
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

This installs the `bpk` command and the `bayesian_pocketknife` Python package.

## Quickstart

```bash
bpk validate examples/synthetic/config.yaml   # check configuration and inputs; writes nothing
bpk run examples/synthetic/config.yaml        # about 10 s on a laptop
```

The run is written to `examples/synthetic/results/synthetic_example/<UTC timestamp>/`. Open
its `summary.md` and `figures/`. To repeat the run from the archived copies of its inputs:

```bash
bpk run examples/synthetic/results/synthetic_example/<timestamp>/config/resolved.yaml
```

Exit status:

| Code | Meaning |
| --- | --- |
| 0 | The run completed |
| 2 | Invalid configuration or inputs; the message names the file, key or identifier at fault |
| 3 | The sampler checks failed, with `on_diagnostic_flags: fail` (see [Sampler start and checks](#sampler-start-and-checks)) |

**Performance tip.** For small problems, multithreaded BLAS wastes CPU on tiny matrices.
`OPENBLAS_NUM_THREADS=1 bpk run ...` takes about the same wall time and uses roughly 10×
less CPU.

## Examples

- [`examples/synthetic`](examples/synthetic/README.md): a two-parameter toy simulator with
  nine observables. It comes in two variants, diagonal and full measurement covariance,
  and is a closure test against a known truth.
- [`examples/trento_pbpb`](examples/trento_pbpb/README.md): TRENTo Pb–Pb initial conditions
  with seven parameters (proton and neutron Woods–Saxon radii and diffusenesses,
  reduced-thickness p, nucleon width w, fluctuation k) and 35 centrality-binned
  observables. The training data have finite statistics and correlated noise. The data are
  included, so running it does not need TRENTo (about 1 min).

## Inputs

All paths are resolved relative to the configuration file.

| File | Content |
| --- | --- |
| `parameters.yaml` | `schema_version: 1`; a list of parameters with `name`, `label`, `unit` and `prior: {distribution: uniform, minimum, maximum}` |
| `design.csv` | `design_id` plus exactly one column per parameter |
| `observables.csv` | `observable_id,label,unit`, optional `group`; extra columns are kept as metadata |
| `simulations.csv` | Long form: `design_id,observable_id,value`, plus `standard_error` when training noise is modelled. Every design × observable pair is required; no other columns |
| `simulation_correlation.csv` | `correlated_standard_errors` only: `observable_id_i,observable_id_j,correlation`, every ordered pair. The training-noise correlation, shared by all design points |
| `measurements.csv` | `observable_id,value,standard_error` (diagonal mode), or `observable_id,value` (full mode) |
| `measurement_covariance.csv` | Full mode only: `observable_id_i,observable_id_j,covariance`, every ordered pair including the diagonal |
| `truth.yaml` | Optional, for closure tests: `schema_version: 1`, `parameters: {name: value}` |

Tables are joined by identifier, so their row order does not matter. Parameters follow the
order of `parameters.yaml` and observables the order of `observables.csv`.

The loader rejects:
- duplicate or unknown identifiers;
- missing or non-finite values;
- invalid prior bounds;
- incomplete tables;
- constant observables or parameters;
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
  simulation_correlation: null   # required iff training_noise is "correlated_standard_errors"
  truth: truth.yaml              # optional
emulator:
  backend: sklearn            # only
  method: pca_gp              # only
  settings:
    pca_components: 3         # required; at most min(n_train - 1, n_observable)
    input_scaling: training_bounds   # only
    output_scaling: standard         # only
    kernel: matern52                 # only
    optimizer_restarts: 3
    training_noise: deterministic    # or: independent_standard_errors, correlated_standard_errors
    truncation_error: training_residual   # only
    jitter: 1.0e-8                   # numerical regularization, not noise
validation:
  method: holdout             # only
  fraction: 0.2               # required
  seed: 24680                 # required
  refit_on_all_data: true     # inference uses the emulator refit on all design points
likelihood:
  family: gaussian            # only
  measurement_covariance: diagonal_from_standard_errors   # or: full
  emulator_uncertainty: true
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
    on_diagnostic_flags: warn # or: fail
predictions:
  posterior_draws: 500
```

**Choosing `pca_components`.** Run with a few values and compare the validation section of
`summary.md`:
- the held-out z-scores should have RMS ≈ 1;
- the component χ²/dof should be consistent with 1;
- the truncation-energy ratio should be ≈ 1.

Then take the smallest value that keeps the emulator error small compared with the
measurement errors.

## Training noise

Simulators that average over finitely many events or samples produce outputs with
statistical noise. Interpolating that noise would understate the emulator's error and
overfit. Three settings of `emulator.settings.training_noise` cover this:

| Setting | Inputs | Noise model |
| --- | --- | --- |
| `deterministic` | `value` only | exact simulator evaluations |
| `independent_standard_errors` | `value`, `standard_error` | independent Gaussian noise per value |
| `correlated_standard_errors` | as above, plus `simulation_correlation.csv` | Gaussian noise with that correlation between observables at every design point |

Noise is treated as known, and it is independent between design points.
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
     it.

  Optima more than `window` nats lower get no walkers, and their number is reported. Optima
  within the window that are separated from the best by a log-posterior dip raise a flag,
  because emcee cannot weight separated modes reliably. The settings and the optima found
  are recorded in `inference/settings.json` and `inference/diagnostics.json`.
- **Stranded walkers are always checked.** A walker that is ever more than 50 nats below
  the ensemble median at the same step raises a flag (the limit is higher in very high
  dimensions). This also catches a walker that escaped part-way through the retained chain.
- **`on_diagnostic_flags: fail`.** Ends the run when any sampler flag is raised. The chain,
  diagnostics, posterior table and a trace plot are kept for diagnosis.
  - `status.json` records the failure.
  - The summary marks the posterior as diagnosis-only.
  - `bpk run` exits with code 3.

  With the default `warn`, flags are reported as warnings and the run completes.

For sharply constrained posteriors use `initialization: optimized`; for unattended runs add
`on_diagnostic_flags: fail`.

Other sampler flags:
- fewer than 50 autocorrelation times after burn-in;
- burn-in shorter than 3 autocorrelation times;
- an autocorrelation time that cannot be estimated;
- extreme acceptance fractions;
- walkers with very low acceptance.

## Statistical model

Notation: θ is the parameter vector, y the vector of m observables, and d the measurement.

**Emulator.**
1. Inputs are scaled to [0, 1] using the training-design bounds.
2. Outputs are standardized per observable, z = (y − m) / s.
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
- **What the covariance describes.** C_emulator is the uncertainty about the simulator
  output at θ. It excludes measurement noise.

**Likelihood.**

    log L(θ) = −½ [ rᵀ C⁻¹ r + log det C + m log 2π ],
    r = d − mean(θ),   C = C_measurement + C_emulator(θ)

It is evaluated with a Cholesky factorization: no explicit inverse is formed, and the
log-determinant is kept. Priors are independent uniform distributions.

**Posterior predictive.** For posterior draws θ_s, three levels are reported:

| Level | Definition | Includes |
| --- | --- | --- |
| `emulator_mean` | mean(θ_s) | parameter uncertainty |
| `latent` | N(mean(θ_s), C_emulator(θ_s)) | + emulator uncertainty |
| `replicate` | latent + N(0, C_measurement) | + measurement noise |

**Approximations.**
- GP hyperparameters are plug-in maximum-marginal-likelihood estimates.
- There is no model-discrepancy term.
- Measurement and emulator errors are independent.
- Training noise is known, and its correlation is shared across the design.
- Noise correlation between principal components is neglected.

## Outputs

Each run creates a new directory; existing runs are never overwritten.

| Path | Content |
| --- | --- |
| `status.json`, `run.log` | Run status (running / completed / failed), stage timings, log with tracebacks |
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
| `figures/` | Design coverage, validation, trace, corner, model vs measurement |

Emulators are saved with joblib. Load only files you trust.

## Python API

```python
import bayesian_pocketknife as bpk

record = bpk.run_analysis("examples/synthetic/config.yaml")   # same as `bpk run`

# Or step by step:
config = bpk.load_config("examples/synthetic/config.yaml")
data = bpk.load_dataset(config)
validation = bpk.validate_holdout(data.training_data(), config.emulator.settings, fraction=0.2,
                                  split_seed=1, fit_seed=2, measurement_cov=data.measurement_cov)
emulator = bpk.PCAGPEmulator(config.emulator.settings, seed=3).fit(data.training_data())
prediction = emulator.predict([[0.3, 1.0]])        # .mean (1, m), .cov (1, m, m), .semantics
emulator.save("my_emulator")                        # bpk.PCAGPEmulator.load("my_emulator")

problem = bpk.Problem(bpk.UniformPrior.from_parameters(data.parameters), emulator,
                      data.measurement, data.measurement_cov)
result = bpk.run_emcee(problem, nwalkers=32, nsteps=3000, discard=500, init_seed=4, sampler_seed=5,
                       initialization="optimized")
print(result.summary_table(data.truth))
```

`Problem` depends on the emulator only through `predict(points) -> Prediction`. Other
emulators, or analytic test models, can therefore be plugged in without changing the
statistical model.

## Tests

```bash
pytest -q        # about 15 s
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
- **reproducibility:** a run repeated from its archived configuration matches bit for bit.

## Limitations

- **Training noise.** It is treated as known, its correlation matrix is shared by all
  design points, and replicated design points are not supported.
- **GP hyperparameters and discrepancy.** Hyperparameters are plug-in estimates, and there
  is no model-discrepancy term.
- **Sampler.** There is one emcee ensemble with the stretch move. Separated posterior modes
  are flagged but not sampled correctly.
- **Closure tests.** A closure test at one point with one noise realization is a single
  check, not a calibration study.

## License

MIT; see [LICENSE](LICENSE).
