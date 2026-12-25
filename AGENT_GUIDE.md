# BayesianPocketknife: a guide for coding agents

Version 1.0.0. Python package `bayesian_pocketknife`, command `bpk`. This guide is enough to
set up, run and check an analysis without reading the source. The pages in [`manual/`](README.md#documentation)
are the full reference; section 9 lists them.

## 1. What it is for

BPK fits an emulator to simulator outputs at design points, then samples the posterior of the
parameters given measurements. The emulator is PCA on standardized outputs plus one
scikit-learn Gaussian process (ARD Matérn-5/2) per retained component; its predictions carry a
full covariance across observables, including the PCA truncation error. Runs of a cheaper,
possibly biased model can help emulate an expensive one (multifidelity, recipe 5.9). The likelihood is
Gaussian (measurement plus emulator covariance), and the sampler is emcee. BPK also validates
the emulator, tests calibration (`bpk closure`) and computes sensitivities.

It does not run a simulator, generate designs, take correlated priors (each prior is uniform,
normal or lognormal) or model discrepancy. You supply training-noise correlations, or for
noise shared between design points (CRN) replicates from which BPK estimates it. Missing
outputs, replicated design points and fixed parameters are not supported.

## 2. Install and run

```bash
python3 -m venv .venv
.venv/bin/pip install -e <path to your clone>/BayesianPocketknife
# or: pip install git+https://github.com/gabriellguimaraes/BayesianPocketknife.git@v1.0.0
bpk --version                       # bpk 1.0.0
```

Needs Linux and Python 3.10 or newer; pip installs numpy ≥ 2, scipy, pandas, scikit-learn, emcee,
h5py, PyYAML, pydantic 2, matplotlib, corner, joblib and SALib. `--progress` needs tqdm, the tests
pytest (`pip install -e '.[dev]'`), Emukit's multifidelity models `pip install 'emukit[gpy]'`, and the
other emulator libraries `pip install GPy` or `pip install surmise` (Python 3.11 or newer).

| Command | What it does | Main flags |
| --- | --- | --- |
| `bpk validate CONFIG` | Loads and cross-checks the config and inputs; prints a summary and warnings. Writes nothing | |
| `bpk run CONFIG` | Full analysis into a new run directory | `--output-root DIR`, `--progress` |
| `bpk resume RUN_DIR` | Finishes an interrupted run in its own directory | `--nsteps N`, `--discard N` (extend into a new directory), `--output-root` (with those) |
| `bpk closure CONFIG` | Calibration study with held-out design points (with CRN banks: held-out banks) as mock data | `--mocks N`, `--jobs N` (processes, default 1), `--output-root` |
| `bpk sensitivity CONFIG` | Sobol indices and constraints at prior draws (no measured values used) | `--output-root` |
| `bpk sensitivity --run RUN_DIR` | The same with a completed run's emulator and posterior | `--exact` (leave-one-group-out MCMC reruns) |
| `bpk compare-emulators CONFIG` | Fits several emulators to the same runs and compares error, stated error, calibration and time; no inference | `--output-root` |

**Threads.** BPK never sets BLAS threads, and NumPy/SciPy otherwise use every core. The
matrices are small: one thread per process (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` = 1) is about as fast and uses about 10× less CPU. `bpk closure --jobs N`
uses N times that many cores.

## 3. The inputs

Rules for every file:
- Config paths are relative to the config file. Tables are joined by identifier, so row order
  never matters. Parameters follow `parameters.yaml`, observables follow `observables.csv`,
  and design points are sorted by `design_id` as strings.
- CSV identifiers are read as strings (`001` keeps its zeros). They must be non-empty, unique
  and without surrounding spaces. Values must be finite plain decimals. A value with a comma
  needs quotes (a row with more fields than the header is refused). CSV and YAML must be UTF-8.
- Unknown columns (except in `observables.csv`) and unknown or duplicate YAML keys are
  rejected. YAML types are strict: `32.0` or `'32'` for an integer fails; `1e-6` is a float.

**`parameters.yaml`**

```yaml
schema_version: 1
parameters:
  - name: R_n                  # letters, digits, _ . -; not a reserved name (step, walker, log_prob, joint ...)
    label: Neutron radius      # optional, default: name
    unit: fm                   # optional, default: ""
    prior: {distribution: uniform, minimum: 6.4, maximum: 7.2}
  - name: w
    prior: {distribution: normal, mean: 0.8, sd: 0.15, minimum: 0.4, maximum: 1.2}  # truncated, renormalized
  - name: norm                 # scale parameter (has `scales`): sampled, not emulated
    prior: {distribution: lognormal, median: 1.0, sigma: 0.05}                      # sigma: sd of ln(value)
    scales:
      - group: multiplicity    # every observable of this group, times norm ** 1
      - observables: [ratio_a] # listed observables, times norm ** 2
        power: 2
```

| Parameter kind | Rules |
| --- | --- |
| Emulated (no `scales`) | A column of `design.csv`. Needs finite `minimum` and `maximum` whatever the distribution. At least one parameter must be emulated |
| Scale (`scales` list) | Each entry has exactly one of `group` or `observables`, and `power` (default 1, non-zero). The prior must be positive: lognormal, or uniform/normal with `minimum > 0`. One power per observable per scale parameter; several scale parameters multiply |

| File | Columns and rules |
| --- | --- |
| `design.csv` | `design_id` plus exactly one column per emulated parameter. Rejected: scale-parameter columns, constant columns, repeated rows. Points outside the prior only warn |
| `observables.csv` | `observable_id,label,unit`, optional `group`, any extra metadata columns. `group` selects scale-parameter targets and sensitivity groups; no group means its own group. `all` is not a name for a group of some observables |
| `simulations.csv` | Long form `design_id,observable_id,value`, plus `standard_error` if and only if `training_noise` is not `deterministic` and there is no `simulation_replicates` file. Every design × observable pair exactly once. Observables constant over the design are rejected |
| `simulation_correlation.csv` | `training_noise: correlated_standard_errors` only. `observable_id_i,observable_id_j,correlation`, every ordered pair including the diagonal (1). Add a `design_id` column for one matrix per design point (then every point is required). Symmetric and positive semidefinite |
| `simulation_correlation.h5` | `training_noise: design_correlated_standard_errors` only. Exactly three datasets: `design_id` (n,) strings, `observable_id` (m,) strings, `factor` (n, m, r) floats; any order, every id present. Noise of value (i, l) is `factor[i, l] · ξ`, ξ ~ N(0, I_r) shared by all values. Only the directions are used; sizes come from `standard_error`. If no two design points share a (nonzero) column, the runs are treated as independent, as with per-point `correlated_standard_errors` |
| `simulation_replicates.h5` | `design_correlated_standard_errors` only, instead of `simulation_correlation.h5` and `standard_error` (BPK estimates both). Datasets `design_id` (n,), `observable_id` (m,), `replicates` (n, m, R ≥ 2), and root attribute `kind` (no other attributes): `banks` (bank b uses the same random numbers at every design point) or `bootstrap` (a paired bootstrap: the same resampled events at every point). `value` stays your estimate (bank mean or pooled); one more than 4 standard errors from its replicate mean warns. Fewer than 20 replicates warns (recipe 5.5) |
| `simulation_banks.h5` | Optional, `design_correlated_standard_errors` with a factor or bootstrap replicates: per-bank values in the replicates format, `kind: banks`, used only for closure from held-out banks (recipe 5.6). Rejected when `simulation_replicates` already holds banks |
| `measurements.csv` | `observable_id,value,standard_error` with `likelihood.measurement_covariance: diagonal_from_standard_errors`; `observable_id,value` with `full` (a `standard_error` column is then rejected). Every observable required |
| `measurement_covariance.csv` | `full` only. `observable_id_i,observable_id_j,covariance`, every ordered pair including the diagonal; symmetric, positive definite |
| `truth.yaml` | Optional, for synthetic data: `schema_version: 1`, `parameters: {name: value}` for every parameter, scale parameters included |
| `validation_design.csv` | `closure.truths: validation_points` only: the columns of `design.csv`, for points simulated apart from the design with random numbers of their own. Every point must lie inside the prior |
| `validation_simulations.csv` | Same: long form `design_id,observable_id,value` (no `standard_error`), every point × observable |
| `source_design.csv` | `emulator.settings.multifidelity` only: the cheaper source model's runs, in the format of `design.csv` (the same parameter columns), at their own points. They may include design points (nested) or not. A parameter the source never varies stays as a constant column (warned): the value the source was run at or, for a source model without the parameter, a placeholder further from the design than the design is wide, such as -999, which is then not used |
| `source_simulations.csv` | Same: the source runs' values in the format of `simulations.csv`, `standard_error` with the noisy modes (not with source replicates); an observable may be constant over the source runs (warned) |
| `source_simulation_correlation` / `source_simulation_replicates.h5` | Same, with noisy runs: the source runs' noise in the format of `simulation_correlation` (CSV for `correlated_standard_errors`, HDF5 factor for `design_correlated_standard_errors`) or of `simulation_replicates.h5` (`design_correlated_standard_errors` only) |
| `validation_replicates.h5` | Same: replicates of every value in the `simulation_replicates.h5` format (`kind` `banks` or `bootstrap`); each point's noise covariance is the covariance of its replicates (over R for banks). Use R − 1 ≥ m replicates. The points need random numbers of their own: replicates correlated between points warn (`correlated between points`) |

**Producing inputs.** `hic_observables.write_bpk_inputs(result, directory, noise=...)` writes
`simulations.csv`, `observables.csv` (with `group`) and the correlation file; its `noise`
values `"independent"`, `"correlated"` (per-point CSV) and `"design_correlated"` (HDF5) match
the three noisy `training_noise` modes. You still write `parameters.yaml`, `design.csv` (same
`design_id`s) and the measurement files.

**Rejections agents hit most** (exit code 2; the message names the file and key):

| Message contains | Fix |
| --- | --- |
| `unknown key`, `required key is missing` | Typo, or a missing required key: `run.name`, `run.seed`, `emulator.settings.pca_components`, `validation.fraction`, `validation.seed`, `likelihood.measurement_covariance`, `inference.settings.nwalkers`, `nsteps`, `discard` |
| `unsupported column(s) 'standard_error'` | The simulations have errors: choose a noise mode |
| `the simulation table must be complete` | A design × observable pair is missing |
| `every ordered observable pair ... is required` | Covariance and correlation files need all m² rows; missing entries never count as zero |
| `design columns must be exactly 'design_id' plus the emulated parameters` | Remove scale-parameter columns from `design.csv` |
| `parameters must match parameters.yaml exactly` | `truth.yaml` lacks a parameter, often a scale parameter |
| `pca_components = k is too large` | k ≤ min(n_train − 1, n_observable) |
| `nwalkers = N must be at least` | ≥ 2 (n_parameter + 1), or 2 n_parameter with `stretch` moves alone; scale parameters count |
| `multifidelity is set but` / `is given but emulator.settings.multifidelity is not set` | `source_design` and `source_simulations` go with an `emulator.settings.multifidelity` block, and only with it |
| `is given but` / `is not given` | File entries must match modes: `full` needs `measurement_covariance`, the two correlated noise modes need `simulation_correlation` (`design_correlated_standard_errors`: or `simulation_replicates`, not both), other modes must not have them |
| `the standard errors are estimated from the replicates` | With `simulation_replicates`, remove the `standard_error` column |

## 4. A minimal config

The common case: full measurement covariance, DE moves, and a hard failure on sampler flags. **Every option, its default, its other choices and what they do:
[examples/master_config.yaml](examples/master_config.yaml)**, and for the parameter file
[examples/master_parameters.yaml](examples/master_parameters.yaml). In both, `key: value` is an option
at its default and `#key: value` one that is off. The tests keep them equal to the code.

```yaml
schema_version: 1
run:
  name: my_analysis            # runs go to <output_root>/<name>/<UTC timestamp>/
  seed: 12345                  # every other random stream derives from it
  output_root: results         # default; relative to this file
inputs:                        # relative to this file
  parameters: parameters.yaml
  design: design.csv
  observables: observables.csv
  simulations: simulations.csv
  measurements: measurements.csv            # observable_id,value
  measurement_covariance: measurement_covariance.csv
  # simulation_correlation: ...             # only for the two correlated noise modes
  # simulation_replicates: ...              # CRN noise only, instead of simulation_correlation (recipe 5.5)
  # simulation_banks: ...                   # CRN noise only, optional: per-bank values for closure
  # truth: truth.yaml                       # only for synthetic data
  # validation_design: ...                  # with closure.truths: validation_points (recipe 5.6), and
  # validation_simulations: ...             #   only then: points simulated apart from the design
  # validation_replicates: ...
emulator:
  backend: sklearn             # or gpy, surmise (recipe 5.10)
  method: pca_gp               # only value
  settings:
    pca_components: 3          # required; choose it with recipe 5.3
    kernel: matern52           # only value
    output_scaling: standard   # or measurement_sd
    training_noise: deterministic   # or a noise mode (section 3)
validation:
  method: holdout              # only value
  fraction: 0.2                # required: share of design points held out
  seed: 24680                  # required: split seed, separate from run.seed
likelihood:
  family: gaussian             # only value
  measurement_covariance: full # or diagonal_from_standard_errors (no covariance file)
  emulator_uncertainty: true   # default; keep it on
  discrepancy: none            # only value
inference:
  engine: direct               # only value
  sampler: emcee               # only value
  settings:
    nwalkers: 32               # >= 2 (n_parameter + 1)
    nsteps: 5000
    discard: 1000              # burn-in, < nsteps
    on_diagnostic_flags: fail  # sampler flags end the run with exit code 3 (default: warn)
closure:                       # read only by `bpk closure`
  inference: {nsteps: 3000, discard: 1000}  # shorter chains for the mocks
```

| Option (default) | How to choose |
| --- | --- |
| `pca_components` (required) | The smallest k with holdout RMS z ≈ 1, truncation ratio ≈ 1 and emulator error small against the measurement errors (recipe 5.3). At most min(n_train − 1, n_observable) |
| `output_scaling` (`standard`) | `measurement_sd` divides each observable by its measurement error before PCA: 10–25% lower emulator error in heavy-ion tests. Use it for a final analysis of one settled, mostly uncorrelated measurement set of mixed precision. Keep `standard` if the emulator serves several datasets or the errors may still change (then refit) |
| `training_noise` (`deterministic`) | Simulator averages over finitely many events: `independent_standard_errors`. Observables from the same events: `correlated_standard_errors`. Design points share random numbers (CRN): `design_correlated_standard_errors` |
| `nwalkers` (required) | At least 2 (n_parameter + 1). The examples use 32 for 2 parameters and 64 for 7 |
| `nsteps`, `discard` (required) | Need nsteps − discard ≥ 50 τ_max and discard ≥ 3 τ_max (τ in `inference/diagnostics.json`). Extend a short chain with `bpk resume --nsteps`. `thin` (1) thins the saved samples |
| `initialization` (`optimized`) | Keep it: walkers start near the best optimum. With `prior` they start at prior draws, and with informative data some strand far from the posterior. Tuning: `optimization: {candidates: 4096, starts: 16, window: 20.0, initial_scale: 0.02}` (the defaults) |
| `moves` (`[{type: de}]`) | Keep it: differential evolution needs 1.4 to 5 times fewer steps than emcee's `stretch`. If walkers get stuck (20 or more parameters at their prior bounds): `[{type: de, weight: 0.8}, {type: stretch, weight: 0.2}]` |
| `on_diagnostic_flags` (`warn`) | `fail` for final or unattended runs; `warn` for short exploratory runs |
| `emulator.settings.multifidelity` (null) | With source runs (recipe 5.9): `{model: linear}` (builtin; `implementation: emukit` cross-checks it with Emukit's model) or `{model: nonlinear, implementation: emukit}` for a source related to the target nonlinearly. `validation.source_counterparts` (`drop`): whether a held-out target point's source run at the same parameters is held out too; keep `drop` |
| `validation.cross_validation_folds` (5) | Folds of the emulator-error check; `null` skips it. When infeasible, the default is skipped with a warning, an explicit value is an error |
| `likelihood.emulator_inflation` (`none`) | Factor on the emulator covariance. `cross_validated` uses the cross-validated factor along the parameter directions, at least 1 (needs cross-validation; closure estimates each mock emulator's own). A number ≥ 1 fixes it. Use `cross_validated` when the run warns that the errors along the parameter directions are larger than the emulator covariance, and adding design points is not possible; report results with and without. Below 10 (target) runs per emulated parameter the factor is rough, more often too large than too small, and BPK warns |
| `closure` | `truths` (`design_points`; `validation_points` uses the `validation_*` inputs, recipe 5.6), `mocks` (min(100, design points inside the prior, or validation points)), `folds` (5), `inference` (overrides of `inference.settings` for the mocks), `on_diagnostic_flags` (`warn`; `fail` exits 3 on calibration flags), `held_out_banks` (with per-bank values: automatic; 0 uses design-point mocks; recipe 5.6) |
| `sensitivity` | `enabled` (true; false skips the stage in `bpk run`), `samples` (4096; a power of 2, at least 32), `emulator_draws` (0; e.g. 20 for uncertainty bands, never 1), `constraints` (`fast`, `exact` or `both`), `by_observable` (true) |

## 5. Recipes

### 5.1 Validate and run an example

```bash
cp -r <clone>/examples/synthetic my_test && cd my_test   # runs then stay out of the clone
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bpk validate config.yaml       # ends with "inputs and configuration are valid"
bpk run config.yaml            # less than a minute; prints the run directory and its summary.md
```

### 5.2 Read the posterior

```python
import json
from pathlib import Path
import pandas as pd

run = sorted(Path("results/my_analysis").iterdir())[-1]        # newest run (UTC timestamps sort)
status = json.loads((run / "status.json").read_text())
assert status["status"] == "completed", (status["status"], status["error"])
names = json.loads((run / "data/ordering.json").read_text())["parameters"]

samples = pd.read_csv(run / "inference/posterior_samples.csv")  # step, walker, <parameters>, log_prob, log_likelihood
theta = samples[names].to_numpy()                                # (n_sample, n_parameter), burn-in removed
summary = pd.read_csv(run / "inference/posterior_summary.csv", index_col="parameter")
print(summary[["mean", "sd", "q025", "q500", "q975"]])          # also q050 q160 q840 q950; truth columns with truth.yaml
print([w["message"] for w in status["warnings"]])               # read these too
```

### 5.3 Choose `pca_components`

Validation alone takes about a second per value, without sampling:

```python
import warnings
import bayesian_pocketknife as bpk

config = bpk.load_config("config.yaml")
data = bpk.load_dataset(config)
for k in (2, 3, 4, 5):
    settings = config.emulator.settings.model_copy(update={"pca_components": k})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bpk.PocketknifeWarning)
        result = bpk.validate_holdout(data.training_data(), settings, config.validation.fraction,
                                      split_seed=config.validation.seed, fit_seed=1,
                                      measurement_cov=data.measurement_cov)
    m = result.metrics
    print(k, m["marginal"]["rms_z"], m["retained_components"]["ratio"],
          m["truncation"]["energy_ratio"], m["error_vs_measurement"]["mean_chi2_per_observable"])
```

The same keys are in every run's `validation/metrics.json`. Want `marginal.rms_z` ≈ 1,
`truncation.energy_ratio` ≈ 1 (above 2 warns), `retained_components.verdict` `consistent` or
`too_small` (conservative, a note), and `error_vs_measurement.mean_chi2_per_observable` ≪ 1.
On the synthetic example the last is 26, 0.48 and 0.011 for k = 2, 3, 4, but k = 4 has
truncation ratio 2.07 (10 held-out points). If criteria disagree, check with `bpk closure`.

### 5.4 Add a scale parameter

Append it to `parameters.yaml` with a positive prior and a `scales` list (section 3); add it
to `truth.yaml` if there is one, never to `design.csv`. `bpk validate` then prints
`scale parameter norm (not emulated): multiplies group 'curve' ^ 1; ...`. Check `nwalkers`.
Give the simulated values at the most likely normalization, so that the parameter is near 1: the
checks of the emulator take it as 1. BPK warns if the prior or the posterior is far from it.

### 5.5 Declare CRN (design-correlated) training noise

If each design point is simulated as B banks, and bank b uses the same random numbers at every
design point, give BPK the banks and it estimates the noise:

```python
import h5py
import numpy as np
import pandas as pd

banks = np.load("banks.npy")      # (B, n_design, n_observable), rows in design.csv order
design_ids = list(pd.read_csv("design.csv", dtype=str)["design_id"])
observable_ids = list(pd.read_csv("observables.csv", dtype=str)["observable_id"])
mean = banks.mean(axis=0)

pd.DataFrame([(d, o, mean[i, l]) for i, d in enumerate(design_ids) for l, o in enumerate(observable_ids)],
             columns=["design_id", "observable_id", "value"]).to_csv("simulations.csv", index=False)
with h5py.File("simulation_replicates.h5", "w") as f:
    f.create_dataset("design_id", data=design_ids, dtype=h5py.string_dtype())
    f.create_dataset("observable_id", data=observable_ids, dtype=h5py.string_dtype())
    f.create_dataset("replicates", data=np.moveaxis(banks, 0, -1))   # (n_design, n_observable, B)
    f.attrs["kind"] = "banks"
```

Then set `inputs.simulation_replicates: simulation_replicates.h5` and
`training_noise: design_correlated_standard_errors`. The run's
`data/simulation_correlation_info.json` reports the number of replicates and the mean
correlation between points.

The noise factor is estimated from R − 1 deviations: use R ≥ 20 replicates, whatever the
design size; BPK warns below it (section 7). If banks are scarce, a paired bootstrap costs no
extra simulation: resample the same events (proposal IDs) at every design point, write the R
estimates with `kind = "bootstrap"`, and keep the estimate from all events as `value`.
Keeping per-bank values as well allows closure from held-out banks (recipe 5.6).

How BPK uses it: the shared noise is a smooth function of the
parameters that no design can separate from the simulator, so the emulator models the realized
output (simulator plus this noise realization) and adds the realized noise at each point,
Φ(θ)Φ(θ)ᵀ (the factor averaged over nearby design points), to the latent prediction. Each
component's GP learns a capped white-noise level for the noise not shared between runs (with
`hyperparameters: averaged` it is set from the factor instead). Held-out
runs that share the random numbers (validation, cross-validation, design-point mocks) add their
noise times the factor interpolation's leave-one-out error, the share of a run's noise its
neighbours do not predict. Check in `summary.md` (Emulator section): that leave-one-out error
(small for good CRN; near 1, the noise is barely shared) and the learned independent share
(reported only; a level at its cap warns). Emulators of this mode saved before 0.9 must be
fitted again.

To supply the noise yourself instead, write `simulation_correlation.h5` (section 3) and the
`standard_error` column. From the banks this is what BPK computes:
`factor = np.moveaxis((banks - mean) / np.sqrt(B * (B - 1)), 0, -1)`, `standard_error` its
row norms. From a full correlation matrix of the n·m values (design-major rows), use
eigenvectors × √(positive eigenvalues), reshaped to (n, m, r).

### 5.6 Closure study

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bpk closure config.yaml --mocks 50 --jobs 2
```

It prints the 68% and 95% coverage and a verdict for each parameter and `joint` (about 1.5
minutes on the synthetic example). Results go to `<output_root>/<run.name>-closure/<timestamp>/`
and, with one BLAS thread as here, do not depend on `--jobs`. `closure/mocks.csv` is written as the
mocks finish.

```python
import json
from pathlib import Path

study = sorted(Path("results/my_analysis-closure").iterdir())[-1]
cal = json.loads((study / "closure/calibration.json").read_text())
for name, q in cal["quantities"].items():        # every parameter, then "joint"
    print(name, q["verdict"], q["coverage"], q["uniformity_p_value"])
print(cal["flags"], cal["mocks_with_sampler_flags"], cal["effective_mocks"], cal["binomial_band_95"])
```

Verdicts: `consistent with calibration`, `overconfident (truth too often in the tails)`,
`underconfident (truth too often near the centre)`. `closure/mocks.csv` has one row per mock:
truth, posterior mean, sd and quantile per parameter, `hpd_level`, sampler `flags`, `prior_weight`,
`emulator_inflation`, and the linear check's `linear_*` columns (`linear_model_z_<name>` is the
model part's z).

**Separate luck from the emulator.** Every closure of one `run.seed` draws the same measurement
errors and scale-parameter truths, so two closures that differ only in the emulator agree on the
parameters the measurement dominates, and a coverage dip can be one bad set of draws. The
linear check (`cal["linear"]`, summary section "Linear check") averages over the draws:

```python
linear = cal["linear"]
for name, q in linear["parameters"].items():  # RMS z: sampled, linear, measurement-averaged, model part
    print(name, q["rms_z_sampled"], q["rms_z_linear_measurement_averaged"], q["rms_z_model_part"],
          q["model_share_median"])
print(linear["joint"]["coverage_linear_measurement_averaged"])  # nominal: 0.5 / 0.68 / 0.9 / 0.95
```

A measurement-averaged RMS z near 1 with a sampled one above means luck. A model-part RMS z
above 1 where the model share is large means the emulator understates its error along that
parameter's direction: compare `validation/metrics.json`
`cross_validation.emulator_inflation.factor` and consider `likelihood.emulator_inflation`.
The linear model ignores the prior bounds; trust its 50 and 68 % coverage more than 95 %. Every mock
counts equally in it, except in `rms_z_sampled`, which is weighted with the prior.

**With CRN banks** (`simulation_replicates` of kind `banks`, or `simulation_banks`), each mock
instead holds out a group of banks: its emulator is fitted without them, and its data are
their mean, whose noise is independent of the training noise, as real data's is.
`closure.held_out_banks` sets the banks per mock. By default BPK chooses it so that the mocks'
simulation noise is about the measurement variance, with at least 5 groups; 0 goes back to
design-point mocks. Read the plan and its caveats:

```python
banks = study / "closure/held_out_banks.json"
if banks.exists():
    info = json.loads(banks.read_text())
    print(info["banks_per_mock"], len(info["groups"]), info["mock_noise_variance_over_measurement"])
    print(info["caveats"])   # mock noise > 3x measurement, < 5 groups, or too few banks per mock's emulator
```

**With validation points** (`closure.truths: validation_points` and the three `validation_*`
inputs). Points simulated apart from the design, with random numbers of their own: the only check
of the emulator `bpk run` uses (fitted on all design points with the run's seeds and factor) away
from its training points. Simulate tens of them (an independent space-filling design over the
prior box). Each becomes a mock, and the emulator is checked at all of them jointly:

```python
import pandas as pd

check = json.loads((study / "closure/validation_check.json").read_text())
joint = check["joint"]
print(joint["chi2_observed"], joint["chi2_expected"], joint["excess_z"])     # without inflation
print(joint["factor"], joint["factor_interval"]["lower"], joint["factor_interval"]["upper"])
print(check["applied_factor"], joint["at_applied_factor"]["excess_z"], check["flags"])
points = pd.read_csv(study / "closure/validation_points.csv")  # per point: chi2_ratio, nearest_design_distance
```

The factor is the one the emulator covariance needs along the parameter directions at these
points; compare it with the cross-validated one (`closure/emulator_inflation.json`). It is a
calibration flag if the errors are not as expected at the applied factor (excess z beyond ±1.96).
One draw of the factor is noisy and skewed: read the interval. The search spans 0.01–100: with
`factor_at_limit` set (`"lower"` or `"upper"`), read the factor as at most 0.01 or at least 100.
`factor` is null if the points do not fix it; `no_estimate` says why.

The mocks' verdicts come from shared-error tests, not from coverage or uniformity:

```python
cal = json.loads((study / "closure/calibration.json").read_text())
for name, q in cal["quantities"].items():
    shared = q["shared_error"]       # joint: chi2, dof, p_value of the mean errors in prior sds
    if name != "joint":
        print(name, q["verdict"], shared["bias"]["z"], shared["bias"]["effective_mocks"],
              shared["spread"]["mean"], q["uniformity_verdict"])
```

### 5.7 Resume, extend or repeat a run

```bash
bpk resume RUN_DIR                    # interrupted (exit 4) or killed run with a saved emulator: finished in place
bpk resume RUN_DIR --nsteps 20000     # longer chain: new run directory next to RUN_DIR
bpk resume RUN_DIR --discard 2000     # new burn-in only, no sampling
bpk run RUN_DIR/config/resolved.yaml --output-root rerun   # bit-for-bit repeat from archived inputs
```

`--nsteps` is the new total. Extending also works for completed runs and for runs that failed
the sampler checks; plain `resume` refuses both. A run stopped before its emulator was saved
cannot be resumed: start it again with `bpk run RUN_DIR/config/resolved.yaml`. The message of an
interrupted run gives the command that applies.

### 5.8 Python API

```python
import bayesian_pocketknife as bpk

check = bpk.check_inputs("config.yaml")                  # bpk validate: .summary, .warnings
record = bpk.run_analysis("config.yaml")                 # bpk run; raises bpk.SamplerCheckError with `fail`
longer = bpk.resume_run(record.run_dir, nsteps=8000)     # bpk resume --nsteps
study = bpk.run_closure("config.yaml", mocks=20, jobs=2) # bpk closure; study.calibration

config = bpk.load_config("config.yaml")                  # step by step, no run directory
data = bpk.load_dataset(config)
settings = config.emulator.settings
emulator = bpk.make_emulator(settings, seed=1).fit(   # PCAGPEmulator, or multifidelity
    data.training_data(), bpk.output_scale_for(settings, data.measurement_cov))
prediction = emulator.predict([[0.3, 1.0]])   # emulated parameters only; .mean (n, m), .cov (n, m, m)
problem = bpk.Problem(bpk.Prior.from_parameters(data.parameters), emulator, data.measurement,
                      data.measurement_cov, scale_powers=data.scale_powers,
                      observable_ids=data.observable_ids)   # compared with the emulator's
result = bpk.run_emcee(problem, nwalkers=32, nsteps=3000, discard=1000, init_seed=2, sampler_seed=3)
print(result.diagnostics["flags"], result.summary_table(data.truth))
```

`record` has `run_dir`, `status`, `validation.metrics`, `inference` and `predictive`. `record.inference`
is what `run_emcee` returns too; `flat_samples()`, `flat_log_prob()`, `samples_table()`,
`summary_table()`, `settings` and `diagnostics` do not depend on the sampler (`bpk.SamplerResult`),
`chain` and the rest are emcee's. A relative `output_root=` is relative to the current directory.
`bpk.make_emulator(settings, seed=1)` builds whichever emulator the settings describe (with
multifidelity, `data.training_data()` carries the source runs as `.source`, which
`PCAGPEmulator` refuses rather than ignore), and `bpk.load_emulator(directory)` loads a saved
one of any class.

### 5.9 Multifidelity: add runs of a cheaper model

The design's runs stay the *target*, the model the analysis is about. Write the cheaper model's
runs as `source_design.csv` and `source_simulations.csv`, in the formats of `design.csv` and
`simulations.csv`, with their own `design_id`s. Then:

```yaml
inputs:
  source_design: source_design.csv
  source_simulations: source_simulations.csv
emulator:
  settings:
    multifidelity: {model: linear}     # target = rho * source + delta, per PCA component
```

Then check the run:
1. **Validate.** `bpk validate` prints the number of source runs and how many design points
   also have a source run. Write points common to both designs with the same digits: they match
   within 1e-4 of each parameter's range, and `bpk validate` warns about many near matches.
2. **The gain.** Read the `summary.md` line `Multifidelity against the target runs alone`. It
   holds the cross-validated error ratio with and without the source runs (below 1: they help)
   and the verdict. `negative transfer` means the source runs make the emulator worse: check
   the source model, or drop it. The line is missing, with a warning, if the target runs alone
   cannot be fitted in some fold.
3. **Per component.** In the emulator table, `rho` is the source's coefficient. One at its lower
   bound 0.01 means the source does not inform that component, and the fit warns. The summary
   also says if the source outputs were rescaled to the target runs' spread (when some
   observable's spreads differ by more than a factor 3; `source_output_rescale` in the metadata).
   With averaged hyperparameters the summary gives rho and the source's share of the variation over the
   target runs with 68 % ranges.
4. **Few target runs.** Below ~10 per parameter, set `hyperparameters: averaged` (recipe 5.10): the best
   fit is usually overconfident there, with source runs as well.
5. **Cross-check.** Optionally, refit with `implementation: emukit` (`pip install 'emukit[gpy]'`). Its
   linear model is the same model in another library.

Example: `examples/synthetic_multifidelity` (12 target runs, 60 source runs; less than a minute).

With noisy runs, both fidelities follow `training_noise`, and the source runs need their own noise
files (`source_simulation_correlation`, or `source_simulation_replicates` for CRN). With CRN
banks at both fidelities, nothing says whether they share random numbers: BPK emulates each
fidelity's realized output, which works either way (example: `generate.py --out DIR
--replicates 20 [--shared]`). If only one fidelity used CRN, keep
`design_correlated_standard_errors` and give the other a `simulation_correlation.h5` in which
every run has its own columns, exactly zero for all other runs (`factor[i, :, i*m:(i+1)*m]` = a
Cholesky factor of run i's noise covariance). BPK recognizes this and treats that fidelity's runs as
independent, with each run's own precision (`bpk validate` prints "the design runs share no noise").

**Calibration.** `bpk closure` (recipe 5.6) and `emulator_inflation: cross_validated` work as with one
fidelity; the mocks are held-out target runs or validation points of the target model. With few
target runs prefer validation points (`closure.truths: validation_points`): they test the
analysis's own emulator, while each fold's emulator has fewer target runs, and the cross-validated
factor is rough below 10 target runs per parameter. Do not run the source model at the validation
points: the emulator would know more there than elsewhere (`bpk closure` warns). With as many source
banks as target banks, a bank study holds the same banks out of both.

Limits:
- the same training-noise mode for both fidelities (Emukit: `deterministic` only);
- the nonlinear model needs `sensitivity.emulator_draws: 0`, and has no closure at validation points;
- every closure fold needs at least two source runs left once those at held-out target points are dropped.

### 5.10 Few runs: average over the GP hyperparameters, or try other emulators

With fewer than ~10 runs per emulated parameter the default best-fit GPs are usually
overconfident. Compare the alternatives first (seconds to a minute):

```bash
bpk compare-emulators config.yaml     # table on screen; <run.name>-emulators/<timestamp>/summary.md
```

Read `factor needed`: near 1 is calibrated, above 1 overconfident. Then prefer the smaller
`error`. To use averaging in the analysis:

```yaml
emulator:
  settings:
    hyperparameters: averaged         # default: optimized (the best fit)
    # averaging: {prior: saas, draws: 32, steps: 1000}   # the defaults; prior: weak treats all parameters alike
```

- `saas` assumes that each PCA component depends on few parameters unless the runs show otherwise.
- Remove `optimizer_restarts` from the settings: it applies to the best fit only.
- Warnings about short chains or stuck walkers: increase `averaging.steps`.
- Works with noise shared between design points (CRN), and with source runs (recipe 5.9,
  `implementation: builtin`; with `emukit` BPK stops with exit code 2). With source runs the standard
  comparison fits each scikit-learn emulator with and without them.
- Other libraries: `emulator.backend: gpy` (same model, a cross-check) or `surmise`
  (`settings: {method: PCSK}` for runs with standard errors, `{method: PCGP}` for exact runs).
  See [Other emulators](manual/emulator_libraries.md).

## 6. Outputs

`bpk run` writes `<output_root>/<run.name>/<UTC timestamp>/`:

| Path | Read it for |
| --- | --- |
| `status.json` | First: `status` (running, completed, failed, interrupted), `failed_stage`, `error`, `warnings` (each with stage and message), stage timings, resumptions |
| `summary.md`, `figures/` | Report: warnings, inputs, coverage, emulator, validation, sampler, posterior, predictive check, sensitivity, assumptions. PNG figures (trace, corner, validation ...) |
| `inference/posterior_samples.csv` | Posterior draws of equal weight (after burn-in and thinning): `<parameters>, log_prob, log_likelihood`, after emcee's `step, walker`. Read columns by name |
| `inference/posterior_summary.csv` | Per parameter: `mean, sd, q025, q050, q160, q500, q840, q950, q975`; with a truth also `truth, truth_percentile, truth_in_68, truth_in_95` |
| `inference/diagnostics.json` | `flags` (list of strings), `effective_sample_size`; from emcee also `autocorrelation_time`, `acceptance_fraction`, `walker_log_posterior_gap`, `initialization` (optima found) |
| `inference/closure.json`, `extrapolation.json` | With a truth: `hpd_level_of_truth`, `inside_95_hpd`. Posterior `fraction_outside_training_bounds` (multifidelity: of the target runs) |
| `validation/metrics.json` | Holdout metrics (recipe 5.3) and `cross_validation` (χ²/m with the inflation the likelihood applies; at 1 in `without_inflation`, if another is applied), with `emulator_inflation` (`factor` and `factor_se`, null without an estimate, `factor_at_limit`, `per_fold`, `excess_z`, `applied`; with CRN noise `shared_noise`: the factor if the noise model were exact and its effect on the latent covariance) |
| `validation/metrics_by_observable.csv`, `predictions.csv`, `cross_validation.csv` | Per observable (`rms_z`, `rmse_over_measurement_sd`, ...), per held-out value (`z`), per design point (`likelihood_chi2_per_observable`) |
| `coverage.json` | Prior support against design coverage (`prior_fraction_far_from_design`) |
| `predictions/posterior_predictive.csv` | Per observable and `level` (`emulator_mean`, `latent`, `replicate`): mean, sd, quantiles, `measured`, `measurement_sd` |
| `sensitivity/` | `sobol_indices.csv`, `constraints.csv` (`sd_over_prior_sd`, `sd_over_sd_all` per group; `method`: `linearized`, or `mcmc` for the exact ones, whose `sampler_flags` must be empty), `derivatives.csv` |
| `config/resolved.yaml`, `data/ordering.json` | Every setting with its default, pointing at `inputs/` (rerunnable). Parameter, observable and design orders |
| `provenance.json`, `run.log` | Input sha256, package versions, git commit and dirty flag, seeds, command. Log with tracebacks |
| `inference/chain.h5`, `emulator/` | emcee chain (HDF5). Fitted emulator (`model.joblib` is a pickle: load only your own) |

`bpk closure` writes `<run.name>-closure/<timestamp>/`: `closure/calibration.json`,
`closure/mocks.csv`, `closure/folds.csv` (with validation points instead `closure/validation_points.csv`
and `closure/validation_check.json`), `figures/closure_*.png`, `summary.md`; with CRN
banks `closure/held_out_banks.json`, with `likelihood.emulator_inflation` set
`closure/emulator_inflation.json` (each mock emulator's factor), and with CRN noise and emulator uncertainty off
`closure/ignored_shared_noise_error.json`.
`bpk sensitivity` writes `<run.name>-sensitivity/<timestamp>/sensitivity/`, and
`bpk compare-emulators` `<run.name>-emulators/<timestamp>/` (`emulators.csv`, `comparison.json`).

| Exit code | Meaning |
| --- | --- |
| 0 | Completed. Warnings may still have been raised: read `status.json` |
| 1 | Unexpected Python exception (traceback) |
| 2 | Invalid configuration or inputs, or another BPK error such as a failed GP fit; the message says what |
| 3 | Sampler flags with `inference.settings.on_diagnostic_flags: fail` (`bpk run`, `bpk resume`), or calibration flags with `closure.on_diagnostic_flags: fail` |
| 4 | Interrupted by Ctrl-C or SIGTERM. For `bpk run` and `bpk resume` the message gives the command that continues it (`bpk resume`, or `bpk run` if no emulator was saved); the other commands, and any command stopped while it read its inputs, have to be started again. Never `kill -9` a `bpk closure --jobs N`: it leaves worker processes behind |

## 7. Pitfalls

- **Multifidelity with very few target runs is overconfident.** Source runs cut the emulator
  error several-fold when target runs are few: with 8 target runs, 0.054 against 0.26 relative
  RMSE on the toy. But the error bars are fitted to those few runs, and the predictions come
  out overconfident (rms z ≈ 1.5). Read the cross-validation's χ²/m, not only the gain, and average
  over the hyperparameters (recipe 5.10): with 15 U–U runs and 50 Pb–Pb runs that brought the factor
  the emulator covariance needs from 8–10 to 1.0–1.4.
- **A source with output patterns of its own makes the emulator worse,** averaged or not: it takes up
  part of the common PCA basis. The cross-validation then says `negative transfer`; drop the source.

- **Prior starts strand walkers.** With `initialization: prior`, walkers that start in an
  emulator artifact far below the main mode stay there, and the posterior comes out many times
  too wide. The run only warns, unless `on_diagnostic_flags: fail`. While this guide was
  tested, 1 of 10 closure mocks of the CRN example had a walker stranded 349 nats down. Keep the
  default, `initialization: optimized`.
- **A posterior with several modes.** The flag `the walkers missed a mode of the posterior` means
  that the samples lack one: do not use them. Longer chains rarely help. Narrow the priors to one
  mode at a time, and report each. A mode that no optimizer run found is not reported; if you
  expect one, raise `optimization.candidates` and `starts`.
- **Exit 0 is not a clean run, and a failed run still has samples.** With the default `warn`,
  sampler flags and emulator warnings appear only in `status.json`, `summary.md` and the log.
  A run stopped by `fail` keeps `posterior_samples.csv` for diagnosis. Check
  `status.json["status"] == "completed"`, its `warnings`, and `diagnostics.json["flags"]`.
- **Scale parameters are relative to 1.** The checks of the emulator, its cross-validated inflation
  factor and `output_scaling: measurement_sd` take them as 1. If BPK warns that a prior is centred
  elsewhere, multiply the simulated values and their errors by that number and let the parameter vary
  around 1.
- **The inflation factor averages over all parameter directions.** Parameters that the data hardly
  constrain pull it to 1 or below, so a factor near 1 does not clear an emulator whose posterior
  leaves some parameters at the prior. Closure does.
- **CRN noise must be declared.** If design points share random numbers, their noise is
  correlated, yet `independent_standard_errors` or `correlated_standard_errors` loads without
  complaint, and the holdout check cannot see it: on the CRN toy it gives holdout RMS z 0.62
  (looks conservative), but RMS z 2.4–2.9 against the true simulator. Use
  `design_correlated_standard_errors` (in `hic_observables`: `noise="design_correlated"`;
  `write_bpk_inputs` refuses the other modes for CRN results).
- **Keep `emulator_uncertainty: true` with CRN noise.** Shared noise leaves an error in the
  emulator mean about as large as the noise; only the emulator covariance carries it into the
  likelihood. With it off, cross-validation and design-point closure cannot show this, and
  held-out-bank closure dilutes it; BPK measures the ignored error and warns
  (`closure/ignored_shared_noise_error.json`).
- **Too few CRN replicates make the emulator overconfident.** With 10 banks the latent
  covariance's full χ²/m was 1.9 on the CRN toy (1.0–1.1 from 20). BPK warns below 20
  (`R replicates. The noise factor is estimated from R − 1 deviations, too few`); use a paired
  bootstrap (recipe 5.5).
- **PCA truncation with shared noise.** The truncation covariance is in-sample. Held-out runs
  that share the training random numbers get only it outside the retained components, which
  can be too small with few design points (full χ²/m 2.3 at 32 points on a toy). Keep
  `truncation_sd_over_measurement_sd` (`validation/metrics_by_observable.csv`) small.
- **Closure truths are design points** by default. Mocks come only from design points inside
  the prior, so the design caps their number (`60 mocks requested but only 50 design points lie
  inside the prior support`). Each uses an emulator fitted without its fold. With CRN its noise
  is shared with the training noise unless per-bank values are given (then banks are held out).
  Only validation points (`closure.truths: validation_points`) test the emulator the analysis
  uses, away from the design. Closure ignores the measured values but needs the measurement
  errors.
- **Validation points share the emulator's error.** Their mocks use one emulator, so their
  coverages are correlated; with CRN the errors at different points correlate strongly (0.4–0.7
  in the tests and on a heavy-ion campaign). Judge the emulator by the joint check
  (`validation_check.json` `joint`), not by the `as_independent_points` numbers, and the mocks
  by their verdicts, which come from the shared-error tests. The coverages, binomial bands and
  uniformity p-values assume independent mocks and carry no verdict (`uniformity_verdict` keeps
  the one they would give). Thirty mocks can be worth fewer than ten independent ones
  (`shared_error.bias.effective_mocks`).
- **Scale parameters are not emulator inputs.** They are absent from `design.csv` (a column is
  rejected) and `emulator.predict`, but present in `truth.yaml`, the samples and n_parameter:
  with DE `nwalkers` ≥ 2 (n_parameter + 1), also in `closure.inference` overrides.
- **A completed run directory is never modified.** `bpk resume` refuses it; extend with
  `--nsteps` or `--discard` into a new directory. Rerunning `config/resolved.yaml` writes next
  to the original run (its `output_root` is absolute) unless you pass `--output-root`.
- **Resume checks what it continues:** archived inputs (sha256) and the log posterior at the
  last saved walkers. With an editable install, a change to BPK or a dependency between
  interruption and resume can change the latter; the resume is then refused, so rerun.
- **Relative paths** in the config resolve against the config file; `--output-root` and the
  API's `output_root=` against the current directory.
- **Design and prior must agree.** Design points outside the prior only warn. A prior wider
  than the design makes the emulator extrapolate (see `coverage.json`, `extrapolation.json`).
- **Small designs give overconfident posteriors.** GP hyperparameters are plug-in estimates.
  With 15 points for 2 parameters, joint 95% regions held the truth 88% of the time. The
  cross-validation check warns when `likelihood_chi2_per_observable` (with the inflation the
  likelihood applies) > 1.10 with excess z ≥ 3.
- **χ²/m ≈ 1 does not prove the emulator error is right where it matters.** It averages over
  all observables; the posterior feels only the few directions the parameters move the
  prediction in. In a 50-point, 7-parameter application χ²/m was 1.04 while the error along
  those directions was 1.45 ± 0.14 times the emulator covariance, and closure was jointly
  overconfident. The run warns from `cross_validation.emulator_inflation` (factor ≥ 1.2,
  excess z ≥ 3); `likelihood.emulator_inflation: cross_validated` corrects it, roughly when there
  are fewer than 10 (target) runs per emulated parameter.
- **Reading outputs with pandas:** pass `dtype={"design_id": str}` to keep zeros in `001`.
- **Sensitivity is best effort in `bpk run`:** a failure only warns (retry with `--run`).

## 8. Checking results

A run is good when:
- `status.json`: `status` is `completed`, and every entry in `warnings` is understood.
- `inference/diagnostics.json`: `flags` is empty, which means ≥ 50 τ after burn-in, burn-in
  ≥ 3 τ, mean acceptance in [0.02, 0.9], no stuck or stranded walkers, and no missed mode.
- `validation/metrics.json`: `marginal.rms_z` ≈ 1 (warns if under 80% lie within 2 sd),
  `retained_components.verdict` not `too_large`, `truncation.energy_ratio` ≈ 1 (warns above
  2), `cross_validation.likelihood_chi2_per_observable` ≈ 1,
  `cross_validation.emulator_inflation.factor` ≈ 1 within its `factor_se` (or applied, see
  `applied`), and `error_vs_measurement.mean_chi2_per_observable` small.
- `coverage.json` `prior_fraction_far_from_design` ≤ 0.05 and `extrapolation.json`
  `fraction_outside_training_bounds` ≤ 0.01 (above these they warn).
- Synthetic data: the truth inside the joint 95% HPD region (`inference/closure.json`); one check.

Calibration is good when `bpk closure` says `consistent with calibration` for every parameter
and `joint`, with empty `flags`, `mocks_with_sampler_flags` 0 and coverages inside
`binomial_band_95`. ~100 mocks only show clear miscalibration; check `effective_mocks`. With
held-out banks, also read the `caveats` in `closure/held_out_banks.json`.

Tests, from a clone with the `dev` extra:

```bash
pytest -q -n auto          # whole suite in parallel, a few minutes (set OPENBLAS_NUM_THREADS=1)
pytest -q -m "not slow"    # without the slow end-to-end tests
```

## 9. Where to read more

Every option: [examples/master_config.yaml](examples/master_config.yaml) and
[examples/master_parameters.yaml](examples/master_parameters.yaml).

The manual, one page per topic:
- [Input files](manual/inputs.md), [Running BPK](manual/running.md), [Outputs](manual/outputs.md) (every file and column that
  stays the same within 1.x), [Python API](manual/python_api.md);
- [The emulator](manual/emulator.md), [Averaging over the GP hyperparameters](manual/averaging.md),
  [Other emulators, and comparing them](manual/emulator_libraries.md), [Training noise](manual/training_noise.md),
  [Multifidelity emulation](manual/multifidelity.md);
- [Sampling the posterior](manual/sampling.md), [Sensitivity analysis](manual/sensitivity.md),
  [Closure studies](manual/closure.md);
- [Statistical model](manual/statistical_model.md): the exact formulas and assumptions.

[README.md](README.md): [what stays compatible](README.md#compatibility), [limitations](README.md#limitations),
[how to cite](README.md#citing). [CHANGELOG.md](CHANGELOG.md): what changed in each version.
Each example in [`examples/`](examples/) has its own README.
