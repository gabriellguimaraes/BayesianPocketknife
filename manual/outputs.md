# Outputs

Each command except `bpk validate` creates a new directory, named by the time it started (UTC):

| Command | Directory |
| --- | --- |
| `bpk run` | `<output_root>/<run.name>/<time>/` |
| `bpk closure` | `<output_root>/<run.name>-closure/<time>/` |
| `bpk sensitivity` | `<output_root>/<run.name>-sensitivity/<time>/` |
| `bpk compare-emulators` | `<output_root>/<run.name>-emulators/<time>/` |

A completed run is never changed. `bpk resume` finishes an interrupted run in its own directory, and extends
a run into a new one.

**What stays the same.** From version 1.0 on, the files, columns and keys named on this page keep their names
and meaning in every 1.x version. New ones may be added, so read columns by name. Anything else in the
directory may change: other columns and keys, the text of the reports, the figures.

The columns `q025`, `q050`, `q160`, `q500`, `q840`, `q950` and `q975` are the 2.5, 5, 16, 50, 84, 95 and
97.5 % quantiles. With pandas, read identifiers as text (`dtype={"design_id": str}`), or `001` becomes 1.

## A run (`bpk run`)

### Status and report

| File | Content |
| --- | --- |
| `status.json` | `status`: `running`, `completed`, `failed` or `interrupted`. `failed_stage` and `error` say what went wrong (`failed_stage` is null if it was between two stages). `warnings` lists every warning (`stage`, `message`). `timings_seconds`: time per stage. `study`: null, or the command that wrote the directory, such as `bpk closure` |
| `summary.md` | The report: warnings, inputs, design coverage, emulator, validation, sampler checks, posterior, comparison with the data, sensitivity, assumptions |
| `figures/` | The figures of the report (PNG): design coverage, validation, trace, corner plot, model against measurement, sensitivity |
| `run.log` | The log, with the traceback of an error |

### Posterior

| File | Content |
| --- | --- |
| `inference/posterior_samples.csv` | One row per posterior draw, all with the same weight. One column per parameter, then `log_prob` (log posterior, not normalized) and `log_likelihood`. emcee adds `step` and `walker` |
| `inference/posterior_summary.csv` | One row per `parameter`: `mean`, `sd`, `q025`, `q050`, `q160`, `q500`, `q840`, `q950`, `q975`. With a truth: `truth`, `truth_percentile` (the share of the draws below it, 0 to 1), `truth_in_68`, `truth_in_95` |
| `inference/diagnostics.json` | `flags`: what the [sampler checks](sampling.md#checks) found (empty if nothing). `effective_sample_size`: how many independent draws the samples are worth, per parameter. The other keys are emcee's: `autocorrelation_time`, `acceptance_fraction`, `walker_log_posterior_gap`, `initialization` |
| `inference/settings.json` | The sampler's settings and seeds |
| `inference/extrapolation.json` | `fraction_outside_training_bounds`: share of the posterior samples outside the range of the runs that the emulator was fitted to (with source runs: of the target runs) |
| `inference/closure.json` | With a truth: `hpd_level_of_truth`, the smallest joint highest-posterior-density region that holds the truth (0.68: the truth lies on the 68 % contour), and `inside_95_hpd` |
| `inference/chain.h5` | The whole chain, in emcee's own format |

### Comparison with the data

| File | Content |
| --- | --- |
| `predictions/posterior_predictive.csv` | One row per `observable_id` and `level`: `mean`, `sd`, `q025`, `q050`, `q160`, `q500`, `q840`, `q950`, `q975`, and the measurement, `measured` and `measurement_sd`. The levels are `emulator_mean` (parameter uncertainty only), `latent` (with the emulator's uncertainty) and `replicate` (also with the measurement's: a new measurement) |
| `predictions/posterior_predictive_draws.npz` | The draws behind it: `parameters` (draw × parameter), and `emulator_mean`, `latent` and `replicate` (draw × observable), with `observable_ids` |

### Emulator and validation

| File | Content |
| --- | --- |
| `emulator/` | The emulator of the inference: `model.joblib` (a pickle: load only your own) and `metadata.json` (hyperparameters, PCA, scales, versions). `bpk.load_emulator` reads it |
| `emulator_validation/` | The emulator fitted without the held-out points |
| `coverage.json` | `prior_fraction_far_from_design`: share of the prior far from every design point |
| `validation/metrics.json` | The numbers below |
| `validation/split.csv` | The holdout split: `design_id`, `subset` (`train` or `test`) |
| `validation/predictions.csv` | One row per held-out value: `design_id`, `observable_id`, `simulated`, `simulated_se`, `predicted_mean`, `predicted_sd`, `z` |
| `validation/metrics_by_observable.csv` | One row per `observable_id`: `rmse`, `rmse_over_training_sd`, `rmse_over_measurement_sd`, `mean_predicted_sd`, `rms_z` and others |
| `validation/cross_validation.csv` | One row per `design_id`: its `fold` and `likelihood_chi2_per_observable`. The largest show where the emulator fails, often at the edges of the design. Not with `cross_validation_folds: null` |

In `validation/metrics.json`:

| Key | Meaning |
| --- | --- |
| `marginal.rms_z` | RMS of the held-out z-scores. 1 if the error bars are right |
| `retained_components.ratio` | χ²/dof of the retained PCA components; `retained_components.verdict` compares it with its 95 % band |
| `truncation.energy_ratio` | The held-out error outside the retained components over its estimate |
| `error_vs_measurement.mean_chi2_per_observable` | The emulator's error in units of the measurement covariance. Small if the emulator does not limit the analysis |
| `cross_validation.likelihood_chi2_per_observable` | [The cross-validation check](emulator.md#the-cross-validation-check): 1 if the emulator's error is as large as the likelihood assumes. `cross_validation.excess_z`: its significance |
| `cross_validation.emulator_inflation.factor` | [The same along the parameter directions](emulator.md#along-the-parameter-directions), as a factor on the emulator covariance. `cross_validation.emulator_inflation.factor_se`: its standard error. Both are null if there is no estimate. `cross_validation.emulator_inflation.applied`: the factor the likelihood uses, 1 with `emulator_uncertainty: false` |
| `warnings` | The validation's warnings |

### Sensitivity

[Sensitivity analysis](sensitivity.md) explains the quantities.

| File | Content |
| --- | --- |
| `sensitivity/sobol_indices.csv` | One row per output and parameter: `kind` (`group`, `observable` or `component`), `output`, `parameter`, the first-order index `S1` and the total index `ST`, with the half-widths `S1_conf` and `ST_conf` of their 95 % intervals. With `emulator_draws`, `S1_draws_low`, `S1_draws_high`, `ST_draws_low` and `ST_draws_high`: bands from the emulator's uncertainty |
| `sensitivity/constraints.csv` | `kind` (`all`, `group` or `observable`), `unit` (which one), `subset` (`all`, `only` this unit, or everything `without` it), `parameter`, `method` (`linearized`, or `mcmc` for the exact constraints), and the parameter's `sd`, `sd_over_prior_sd` and `sd_over_sd_all`. With exact constraints, `sampler_flags`: what the sampler checks of that rerun found (empty if nothing) |
| `sensitivity/derivatives.csv` | One row per `observable_id` and `parameter`: `response`, the mean derivative in measurement sd per prior sd, and `response_spread`, its sd over the points |
| `sensitivity/observables.csv` | One row per `observable_id`: `prior_sd_over_measurement_sd` (how strongly it responds at all) and `emulator_variance_share` |
| `sensitivity/sobol_bounds.csv` | One row per `parameter`: the range used, `lower` and `upper`, and `clipped_fraction`, the prior probability outside it |

### Inputs and provenance

| File | Content |
| --- | --- |
| `config/original.yaml` | The configuration file as given. Changes made to it in Python after loading are only in `resolved.yaml` |
| `config/resolved.yaml` | The configuration with every default, pointing at the copies in `inputs/`. `bpk run` repeats the analysis from it |
| `inputs/` | Copies of all input files |
| `data/ordering.json` | The order of `parameters`, `observables` and `design_ids` in all arrays |
| `data/observables.csv` | The observables with their metadata |
| `provenance.json` | `inputs`: hashes of the input files. `packages`: versions of the libraries, with the optional ones that were used. `seeds`, `command`, `python`, `platform` and, in a git clone, `code_revision` |

## A closure study (`bpk closure`)

[Closure studies](closure.md) explains the numbers. `status.json`, `summary.md`, `figures/`, `run.log`,
`config/`, `inputs/`, `data/` and `provenance.json` are as in a run.

| File | Content |
| --- | --- |
| `closure/calibration.json` | `quantities`: for each parameter and `joint`, the `coverage` at 50, 68, 90 and 95 %, `uniformity_p_value` and `verdict`; for the parameters also `mean_standardized_bias`. `binomial_band_95`: the range a calibrated study gives. `n_mocks`, `effective_mocks`, `mocks_with_sampler_flags`, `flags`. `linear`: the linear check |
| `closure/mocks.csv` | One row per `mock`, written as they finish, so that a study that is stopped keeps those it has: `design_id`, `fold`, for each parameter `truth_<name>`, `mean_<name>`, `sd_<name>` and `quantile_<name>` (share of the samples below the truth), `hpd_level` (joint), `prior_weight`, `emulator_inflation` (the factor applied), `n_flags` and `flags` (of the sampler). `linear_...`: the linear check. emcee adds `tau_max`, `walker_gap_max` and `acceptance_mean` |
| `closure/folds.csv` | One row per `design_id`: its `fold`, `inside_prior`, and its `mock` (−1: none). Not with validation points |
| `closure/validation_check.json`, `closure/validation_points.csv` | Only with validation points: the check of the emulator at all points jointly (`joint.factor`, null if there is no estimate, for the reason in `joint.no_estimate`; `joint.factor_interval`; `applied_factor`), and per point |
| `closure/held_out_banks.json` | Only with held-out banks: the groups and their caveats |
| `closure/emulator_inflation.json` | Only with `likelihood.emulator_inflation`: the factors |
| `closure/ignored_shared_noise_error.json` | Only with noise shared between design points and `emulator_uncertainty: false`: the error the likelihood leaves out |

## A sensitivity analysis (`bpk sensitivity`)

The files of `sensitivity/`, as in a run, `emulator/` (not with `--run`, which uses the run's), and `summary.md` and
the others above. `sensitivity/info.json`: `source_run`, the run it used, or null.

## A comparison of emulators (`bpk compare-emulators`)

| File | Content |
| --- | --- |
| `emulators.csv` | One row per `emulator`: `error`, the `noise` of the simulations that was subtracted from it, and `stated_error` (in units of each observable's spread). `error` is empty if nothing was left. `factor_needed`, empty if there is no estimate; at validation points also `factor_joint`, likewise, with its 95 % interval `factor_joint_low` to `factor_joint_high` (0.01 or 100 is a limit of the search: the end lies there or beyond); `components`, `fit_seconds`, `predict_milliseconds`; `failed`: the reason, if it did not run |
| `comparison.json` | The same with every emulator's full settings, and how they were judged |
| `figures/emulators.png` | The table as a figure |
