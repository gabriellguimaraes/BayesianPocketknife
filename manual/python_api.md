# Python API

Everything the `bpk` commands do can be called from Python, as a whole or step by step.

**What stays the same.** From version 1.0 on, the names, arguments and attributes on this page keep working in
every 1.x version. Anything else in the package may change, including modules, other attributes and the
undocumented classes behind the results.

## The commands as functions

```python
import bayesian_pocketknife as bpk

record = bpk.run_analysis("examples/synthetic/config.yaml")
print(record.run_dir, record.status)
print(record.inference.summary_table(record.dataset.truth))    # mean, sd and quantiles per parameter

longer = bpk.resume_run(record.run_dir, nsteps=10000)          # a new run that continues the chain
```

| Function | Command |
| --- | --- |
| `run_analysis(config, output_root=None, progress=False)` | `bpk run` |
| `resume_run(run_dir, nsteps=None, discard=None, progress=False, output_root=None)` | `bpk resume` |
| `check_inputs(config_path, output_root=None)` | `bpk validate` |
| `run_closure(config, output_root=None, mocks=None, jobs=1)` | `bpk closure` |
| `run_sensitivity(config=None, run_dir=None, output_root=None, exact=None)` | `bpk sensitivity`. `config` or `run_dir` |
| `run_comparison(config, output_root=None)` | `bpk compare-emulators` |

`config` is the path of a configuration file. `run_analysis`, `run_closure` and `run_comparison` also take the
object that `load_config` returns. The output folder is then an argument of
`load_config(path, output_root=None)`, not of the function.

They return a record of the run, whose files are described in [Outputs](outputs.md):

| Attribute | Content |
| --- | --- |
| `run_dir` | The run directory (a `Path`) |
| `status`, `warnings` | As in `status.json` |
| `config`, `dataset` | The configuration and the loaded inputs |
| `emulator`, `problem` | The emulator, and the prior with the likelihood |
| `inference` | The [posterior samples](#posterior-samples) |
| `predictive` | The posterior predictive: `summary_table()`, and `draws`, one array (draw × observable) per level |
| `validation` | `metrics`, `by_observable` and `cross_validation`: the tables of the validation |
| `sensitivity` | `constraints` and `responses`: the tables of the sensitivity analysis. `sobol.indices` |

An attribute is `None` if the run has no such result. The record of a closure study has `mocks` (a table) and
`calibration` instead, and that of a comparison has `comparison.table`. `check_inputs` returns the `config`, the
`dataset` and a list of `warnings`, and writes nothing.

**Errors.** Every problem that BPK recognizes in a configuration, in its files or during a run is a
`PocketknifeError`, with these special cases:
- `ConfigError` and `InputError`: a wrong configuration or input file;
- `SamplerCheckError` and `CalibrationCheckError`: the checks of a run or closure study found something, and its
  `on_diagnostic_flags` is `fail`. The summary in the run directory says what. A closure study is complete then; a
  run [ends after the sampling](sampling.md#checks), without predictions and sensitivity analysis.

A wrong argument of a function or class, such as a `Distribution` without its parameters, can also raise a
`ValueError`.

`RunInterrupted`, a `KeyboardInterrupt`, says that a run or study was stopped with Ctrl-C or SIGTERM. Warnings are
`PocketknifeWarning`s.

**In a larger program**
- Run one analysis at a time in each Python process. Analyses in parallel threads mix up their warnings and logs;
  use several processes.
- BPK reports its progress to the logger `bayesian_pocketknife`, at the level INFO. To keep these lines out of your
  own log, set a level on your handler, or `logging.getLogger("bayesian_pocketknife").propagate = False`. `run.log`
  has them in any case.
- A run uses a loaded configuration as it is, with the changes you made to it in Python. They are in the run's
  `config/resolved.yaml`; `config/original.yaml` is the file.

## Step by step

```python
import bayesian_pocketknife as bpk

config = bpk.load_config("examples/synthetic/config.yaml")
data = bpk.load_dataset(config)
training = data.training_data()

# Validate on held-out design points
settings = config.emulator.settings
validation = bpk.validate_holdout(training, settings, fraction=0.2, split_seed=1, fit_seed=2,
                                  measurement_cov=data.measurement_cov)
print(validation.metrics["marginal"]["rms_z"])

# Fit the emulator on the whole design
scale = bpk.output_scale_for(settings, data.measurement_cov)    # None, unless output_scaling: measurement_sd
emulator = bpk.make_emulator(settings, seed=3).fit(training, scale)
prediction = emulator.predict([[0.3, 1.0]])     # .mean (points, observables), .cov (points, observables, observables)
emulator.save("my_emulator")                    # and later: bpk.load_emulator("my_emulator")

# Sample the posterior
prior = bpk.Prior.from_parameters(data.parameters)
problem = bpk.Problem(prior, emulator, data.measurement, data.measurement_cov, scale_powers=data.scale_powers,
                      observable_ids=data.observable_ids)
result = bpk.run_emcee(problem, nwalkers=32, nsteps=3000, discard=500, init_seed=4, sampler_seed=5)
print(result.summary_table(data.truth))

# Compare it with the data
import numpy as np
predictive = bpk.posterior_predictive(problem, result.flat_samples(), 500, np.random.default_rng(6),
                                      data.observable_ids)
print(predictive.summary_table())
```

- **`load_dataset`** gives the inputs in one fixed order: `parameters`, `parameter_names`, `observable_ids`,
  `design_ids`, `design` (points × emulated parameters), `simulations` (points × observables), `measurement`,
  `measurement_cov`, `truth`, `scale_powers`, and `training_data()`.
- **`make_emulator`** builds the emulator that the settings describe: another library, averaged hyperparameters,
  source runs. Then `fit(training, output_scale=None)`, `predict(points)`, `save(directory)` and `metadata()`.
- **`load_emulator`** reads a saved emulator (a pickle: load only your own). It refuses one that no longer gives the
  predictions it gave when it was saved, for example with another version of scikit-learn.
- **`Problem`** holds the prior and the likelihood: `log_posterior(theta)`, `log_likelihood(theta)` and
  `predict(theta)`. `theta` is an array (points × parameters) in the order of the prior, or a table with the
  parameters' names. Its options are `emulator_uncertainty=True`, `emulator_inflation=1.0`, `scale_powers=None` and
  `observable_ids=None`. Give the last one, the names of the data in their order: it is then an error if the
  emulator's observables or their order differ. `gaussian_loglike(data, mean, cov)` is the density it uses.
- **`posterior_predictive`** needs the names of all observables, in the order of the data.
- **`run_emcee`** also takes `thin`, `backend_path` (where the chain is written), `progress`, `initialization` and
  `moves`, for example `moves=[("de", 0.8), ("stretch", 0.2)]`.

## Posterior samples

`run_emcee` and `record.inference` give an object with these methods and attributes, whatever the sampler
(`bpk.SamplerResult`):

| Name | Content |
| --- | --- |
| `flat_samples()` | The posterior draws (draw × parameter), all of the same weight |
| `flat_log_prob()` | Their log posterior, not normalized |
| `samples_table()` | Both as a table, with the parameters' names |
| `summary_table(truth=None)` | Mean, standard deviation and quantiles |
| `parameter_names`, `settings` | The parameters, and how the sampler ran |
| `diagnostics` | `diagnostics["flags"]`: what the [checks](sampling.md#checks) found. `diagnostics["effective_sample_size"]` |

Code that uses only these does not depend on emcee. An emcee result also has the whole `chain`
(step × walker × parameter), its `log_prob`, and `acceptance_fraction` (per walker).

## Your own model or prior

`Problem` needs nothing of the emulator but `predict(points)`, which returns a `Prediction`. So a model that is fast
enough, or an emulator of your own, can take its place:

```python
import numpy as np
import bayesian_pocketknife as bpk


class Line:
    """y = a + b x at three values of x."""

    def predict(self, points):
        points = np.atleast_2d(points)
        mean = points @ np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])     # (points, observables)
        cov = np.zeros((len(points), 3, 3))                              # the model's own uncertainty: none
        return bpk.Prediction(mean=mean, cov=cov, observable_ids=("y0", "y1", "y2"))


prior = bpk.Prior(["a", "b"], [bpk.Distribution("uniform", lower=-1, upper=1),
                               bpk.Distribution("normal", {"mean": 0.5, "sd": 0.2})])
problem = bpk.Problem(prior, Line(), data=np.array([0.1, 0.6, 1.2]), measurement_cov=0.01 * np.eye(3))
result = bpk.run_emcee(problem, nwalkers=16, nsteps=3000, discard=500, init_seed=1, sampler_seed=2)
```

`Distribution` takes the kinds and parameters of the [configuration](inputs.md#priors): `uniform`, `normal`
(`mean`, `sd`) and `lognormal` (`median`, `sigma`), with `lower` and `upper` as bounds.

## Noise shared between design points

With `design_correlated_standard_errors`, `emulator.predict(points)` predicts the noise-free output, as always.
`emulator.predict(points, noise_factor=F)`, with F of shape (points, observables, r), predicts simulated values that
share the random numbers of the training runs and have the noise factor F: held-out design points, for example, with
`data.simulation_noise_factor[rows]`. That attribute is `None` if no two runs share noise
([independent runs](training_noise.md#independent-runs-in-this-format)).
