# BayesianPocketknife

BayesianPocketknife (BPK) estimates the parameters of a slow simulator from measurements.

You run the simulator at a set of design points. BPK then
1. fits a fast **emulator** to these runs and checks its error bars;
2. samples the **posterior** of the parameters, given the measurements;
3. **checks** the samples, compares the result with the data and writes a report.

An analysis is described by one configuration file and run with one command. BPK connects established
libraries (scikit-learn, emcee, SALib) rather than replacing them.

## What it can do

- **Emulators with full error bars.** PCA and one Gaussian process per component, with a covariance across
  all observables ([The emulator](manual/emulator.md)). With few runs, the hyperparameters can be
  [averaged](manual/averaging.md). [GPy and surmise](manual/emulator_libraries.md) are available too, and one command
  compares all of them on your data.
- **Noisy simulations.** Statistical errors with correlations between observables, and between design points
  that were simulated with the same random numbers ([Training noise](manual/training_noise.md)).
- **Help from a cheaper model.** Many runs of a cheap, biased model improve the emulator of an expensive one
  ([Multifidelity emulation](manual/multifidelity.md)).
- **Priors and scale parameters.** Uniform, normal and lognormal priors, and parameters such as a normalization,
  which need no simulation ([Input files](manual/inputs.md)).
- **Sampling with checks.** BPK reports chains that are too short, stuck or lost walkers and missed modes
  ([Sampling](manual/sampling.md)).
- **Calibration.** `bpk closure` analyses mock data with known truths and tests whether the posteriors can be
  trusted ([Closure studies](manual/closure.md)).
- **Sensitivity.** Which parameters drive each observable, and which observables constrain which parameters
  ([Sensitivity analysis](manual/sensitivity.md)).
- **Repeatable runs.** Every run keeps its inputs, settings, seeds and library versions. It can be repeated,
  resumed after an interruption and extended ([Running BPK](manual/running.md)).

## Install

BPK runs on Linux with Python 3.10 or newer. It is not tested on macOS or Windows.

```bash
pip install git+https://github.com/gabriellguimaraes/BayesianPocketknife.git@v1.0.0
```

This installs the `bpk` command and the Python package `bayesian_pocketknife`. Without `@v1.0.0` you get the newest
state of the repository instead of the released version. The examples and the master configuration are only in the
repository, so for a start it is easier to clone it:

```bash
git clone https://github.com/gabriellguimaraes/BayesianPocketknife.git
cd BayesianPocketknife
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Some options need another library: `pip install GPy`, `pip install surmise` (Python 3.11 or newer) or
`pip install 'emukit[gpy]'`. BPK says so when it needs one.

## Quickstart

```bash
bpk validate examples/synthetic/config.yaml   # checks the configuration and the inputs, writes nothing
bpk run examples/synthetic/config.yaml        # the analysis, less than a minute
```

The run directory is `examples/synthetic/results/synthetic_example/<time>/`. Open its `summary.md`. The example
is a toy simulator with two parameters, whose true values are known:

| Parameter | Truth | Posterior |
| --- | --- | --- |
| `theta_1` | 0.35 | 0.321 ± 0.015 |
| `theta_2` | 1.2 | 1.29 ± 0.05 |

The truth lies on the 88 % contour of the joint posterior. One measurement can do that by chance. Whether the
posteriors are right *on average* is what a closure study tests:

```bash
bpk closure examples/synthetic/config.yaml --jobs 4     # 50 mock analyses
bpk sensitivity examples/synthetic/config.yaml          # which observables matter for which parameter
```

## Your own analysis

**1. Write the input files:** the parameters with their priors, the design, the observables, the simulated values
and the measurements ([Input files](manual/inputs.md)). BPK does not run the simulator or choose the design
points. A space-filling design with at least 10 points per parameter is a good start.

**2. Write the configuration.** It needs only the options that have no default. This is a complete one:

```yaml
schema_version: 1
run: {name: my_analysis, seed: 12345}
inputs:
  parameters: parameters.yaml
  design: design.csv
  observables: observables.csv
  simulations: simulations.csv
  measurements: measurements.csv
emulator:
  settings: {pca_components: 3}
validation: {fraction: 0.2, seed: 24680}
likelihood: {measurement_covariance: diagonal_from_standard_errors}
inference:
  settings: {nwalkers: 32, nsteps: 5000, discard: 1000}
```

**Every option is in [`examples/master_config.yaml`](examples/master_config.yaml)**, with its default, its
other choices, what they do and when to use them. The options of the parameter file are in
[`examples/master_parameters.yaml`](examples/master_parameters.yaml). Copy the lines you need. Unknown keys and
options that contradict each other are refused, with a message that names the key.

**3. Run it and read `summary.md`.**
- *Warnings* come first. Each says what is wrong and what to do.
- *Emulator validation.* The z-scores of the held-out runs should have RMS ≈ 1, and the cross-validated χ² per
  observable should be ≈ 1. If the emulator's error is large compared with the measurement errors, try other
  values of [`pca_components`](manual/emulator.md#number-of-components) or add runs.
- *Sampler checks.* There should be [no flags](manual/sampling.md#checks).
- *Model and measurement.* The posterior predictive should cover the data.

**4. Test the calibration** with `bpk closure` before you rely on the error bars.

## Examples

| Example | What it shows |
| --- | --- |
| [`synthetic`](examples/synthetic/README.md) | The basic analysis: two parameters, nine observables, diagonal and full measurement covariance |
| [`synthetic_crn`](examples/synthetic_crn/README.md) | Simulation noise shared between the design points |
| [`synthetic_multifidelity`](examples/synthetic_multifidelity/README.md) | 12 runs of the model of interest, helped by 60 runs of a biased one |
| [`trento_pbpb`](examples/trento_pbpb/README.md) | A real simulator: TRENTo Pb–Pb initial conditions, seven parameters, 35 observables, correlated noise |
| [`master_config.yaml`](examples/master_config.yaml) | Every option, explained |

## Documentation

| Page | Content |
| --- | --- |
| [Input files](manual/inputs.md) | The formats, priors, scale parameters |
| [Running BPK](manual/running.md) | Commands, exit status, threads, resuming and extending runs |
| [Outputs](manual/outputs.md) | Every file and column |
| [The emulator](manual/emulator.md) | Number of components, output scaling, checking and inflating the error bars |
| [Averaging over the GP hyperparameters](manual/averaging.md) | Error bars for designs with few runs |
| [Other emulators](manual/emulator_libraries.md) | GPy, surmise, and comparing emulators |
| [Training noise](manual/training_noise.md) | Simulations with statistical noise, and common random numbers |
| [Multifidelity emulation](manual/multifidelity.md) | Adding runs of a cheaper model |
| [Sampling](manual/sampling.md) | Where the walkers start, their moves, and the checks |
| [Sensitivity analysis](manual/sensitivity.md) | Sobol indices and constraints |
| [Closure studies](manual/closure.md) | Calibration with mock data |
| [Statistical model](manual/statistical_model.md) | The exact formulas and assumptions |
| [Python API](manual/python_api.md) | Using BPK from Python |
| [Development](manual/development.md) | Tests and the structure of the code |
| [`AGENT_GUIDE.md`](AGENT_GUIDE.md) | Everything in one file, for AI coding agents |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each version |

## Compatibility

From version 1.0 on, the following keep working, with the same meaning, in every 1.x version:
- configurations and input files, and the default choices;
- the `bpk` commands, their options and exit codes;
- the output files, columns and keys on the page [Outputs](manual/outputs.md);
- the names on the page [Python API](manual/python_api.md).

New versions may add to all of these. They may also correct mistakes, which can change results; the changelog
then says so. [Stored configurations and their results](tests/compatibility/README.md) test every new version for this.

Not promised:
- *Identical numbers.* Another version of BPK or of a library changes rounding, and so the random path of the
  chain. The results agree within the sampling error.
- *Reading saved emulators or resuming runs* with another version of BPK or scikit-learn. BPK refuses a saved emulator
  that no longer gives the same predictions. Fit it again, or install the versions that the message names.
- *Old Python and library versions.* A 1.x version may need newer ones.
- The text of the reports, the figures, the log, and anything that is not documented.

## Limitations

- There is no term for the difference between the simulator and nature. If the simulator cannot describe the data,
  the posterior does not show it; the comparison with the measurement does.
- The priors are independent of each other.
- The noise of the simulations is Gaussian and known. Every design point needs a value for every observable.
- Multifidelity emulation has two models: one source and one target.
- Separate modes of a posterior are detected in many cases, but not sampled reliably.

## Citing

If BPK contributes to a publication, please cite it with the version you used; [`CITATION.cff`](CITATION.cff) has the
entry. Please also cite the libraries that do the work:
- **always:** scikit-learn ([JMLR 12, 2825, 2011](https://jmlr.org/papers/v12/pedregosa11a.html)) and emcee
  ([PASP 125, 306, 2013](https://doi.org/10.1086/670067)), with its differential-evolution move
  ([ter Braak 2006](https://doi.org/10.1007/s11222-006-8769-1),
  [Nelson et al. 2014](https://doi.org/10.1088/0067-0049/210/1/11));
- **for a sensitivity analysis:** SALib ([SESMO 4, 18155, 2022](https://doi.org/10.18174/sesmo.18155) and
  [JOSS 2(9), 97, 2017](https://doi.org/10.21105/joss.00097));
- **if you use them:** [GPy](https://github.com/SheffieldML/GPy), [surmise](https://github.com/bandframework/surmise),
  Emukit ([arXiv:2110.13293](https://arxiv.org/abs/2110.13293)), and for averaged hyperparameters the SAAS prior
  ([arXiv:2103.00349](https://arxiv.org/abs/2103.00349)).

## License

MIT; see [LICENSE](LICENSE).
