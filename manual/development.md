# Development

## Set up

```bash
git clone https://github.com/gabriellguimaraes/BayesianPocketknife.git
cd BayesianPocketknife
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

The tests of the optional libraries run only where these are installed:
`pip install -e '.[dev,emukit,gpy,surmise]'` (surmise needs Python 3.11 or newer).

## Tests

```bash
OPENBLAS_NUM_THREADS=1 pytest -q -n auto     # a few minutes; without -n auto, one test after the other
```

GitHub runs them after every push, on Linux: with Python 3.10 to 3.14, with the oldest libraries that
`pyproject.toml` allows, and with Emukit, GPy and surmise (`.github/workflows/tests.yml`).

What they check:
- **Inputs:** the order of the rows does not matter, and everything that should be refused is.
- **Emulator:** its covariance against Monte Carlo through scikit-learn's inverse transforms, and that a saved
  emulator gives the same predictions.
- **Training noise:** the projected noise against Monte Carlo draws, and its removal from the truncation covariance.
- **Averaged hyperparameters:** likelihood, priors and predictions against scikit-learn and SciPy, chains without
  stuck walkers, and wider error bars where the best fit is overconfident.
- **Source runs:** the autoregressive kernel and its gradients, the joint GP against the recursive formulation for
  nested designs (Le Gratiet and Garnier 2014), Emukit's linear model at the same hyperparameters, and the gain over
  the target runs alone.
- **Other libraries:** GPy against scikit-learn, and surmise through BPK against surmise called directly.
- **Likelihood and sampler:** posteriors that can be calculated by hand, one that needs the log-determinant, one with
  a trap in a corner of the prior, and posteriors with two modes of known weight.
- **Closure:** the example's posterior against the one with the exact simulator.
- **Repeating and resuming:** a repeated, resumed or extended run equals an uninterrupted one bit for bit.
- **Documentation:** links, configuration snippets, the listed output files and the Python examples. The master
  configuration is compared with the code, so it is complete.
- **Compatibility:** everything that version 1.0 promised is still there, and its stored configurations still give the
  same results.

## Structure

The code is in `src/bayesian_pocketknife`:

| Module | Content |
| --- | --- |
| `config.py` | Every option with its default and its checks |
| `data.py`, `priors.py` | Input files, and the priors |
| `emulator.py` | PCA and Gaussian processes, training noise |
| `averaging.py`, `multifidelity.py`, `backends.py` | Averaged hyperparameters, source runs, GPy and surmise |
| `likelihood.py`, `inference.py` | The posterior; emcee and its checks |
| `validation.py`, `closure.py`, `comparison.py` | Checks of the emulator, closure studies, comparing emulators |
| `sensitivity.py`, `predictive.py` | Sensitivity analysis, posterior predictive |
| `runner.py`, `report.py`, `cli.py` | The stages of a run, resuming; figures and summary; the `bpk` command |

## Changes

- A new option goes into `config.py` and, explained, into `examples/master_config.yaml`; a test fails otherwise.
- Changes that users notice go into `CHANGELOG.md`.
- What the [README promises](../README.md#compatibility) must keep working: configurations, defaults, commands,
  documented outputs and Python names. [`tests/compatibility`](../tests/compatibility/README.md) stores the promises
  of each version, with configurations and their results. Later versions are tested against them, so the folder of a
  released version never changes. A version that adds something gets a folder of its own.
- New output files, columns and keys go into the lists in `tests/test_documentation.py` and on the page
  [Outputs](outputs.md).

## A new version

1. Set the version in `pyproject.toml`, `src/bayesian_pocketknife/__init__.py`, `CITATION.cff`, `README.md` and
   `AGENT_GUIDE.md`, and its date in `CHANGELOG.md` and `CITATION.cff`. A test compares them.
2. Push, and wait until the tests on GitHub have passed.
3. Tag this state and push the tag, which is what users install: `git tag -a vX.Y.Z -m "Version X.Y.Z"` and
   `git push origin vX.Y.Z`.
