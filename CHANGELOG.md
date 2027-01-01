# Changelog

What changed for users of BayesianPocketknife, newest first. From 1.0.0 on, the version numbers mean what the
[README](README.md#compatibility) says. The versions before it may differ in anything.

## 1.0.0 (2026-12-25)

The first stable version: what works now [keeps working](README.md#compatibility) in every 1.x version.

**Changed defaults.** To keep the old ones, set them in the configuration.
- `inference.settings.initialization` is now `optimized`: the walkers start around the best point that several
  optimizer runs find. It was `prior`, which could strand walkers in local optima.
- `inference.settings.moves` is now `[{type: de}]`, differential evolution. It was `stretch`, which needs 1.4 to 5
  times as many steps. `de` needs nwalkers ≥ 2 (n_parameter + 1); a configuration with fewer walkers and without
  `moves` is refused with that message.

**Corrected numbers.** These were wrong and are now right, so an analysis that uses them gives other results:
- *Linearized constraints* (`sensitivity.constraints: fast`): the tables could claim that the data constrain a parameter
  several times better than they do, most of all in `bpk sensitivity CONFIG`, before there are data. BPK averaged the
  information over the points; now it averages the variances that the information gives.
- *Their derivatives* were wrong for a parameter whose limits lie far outside its prior.
- *surmise's PCGP on noisy runs* stated the noise of a new run as an error of the emulator. Posteriors were up to twice
  too wide.
- *Emukit's nonlinear model* had its mean shifted by up to 0.3 of its error bar, by the same amount at every point. Fits
  with a parameter that is constant over the source runs could fail badly.
- *Averaged hyperparameters with source runs:* a walker left in a region of low probability could make the emulator's
  error several times too large. Such walkers are now found and moved.
- *Source runs with a constant parameter:* a placeholder such as -999 spoiled the emulator; the source's part now leaves
  that parameter out. And the cross-validation did not leave out the source run at a held-out point, so its error looked
  far too small.
- *The inflation factor*, cross-validated or at validation points, could be 100 where 1 is right, with a scale parameter
  and few, noisy runs. Now the factor nearest to 1 is taken, or none if the data do not fix it.
- *Closure studies at validation points* could call healthy posteriors biased.
- *The bands of the Sobol indices* (`emulator_draws`) included the sampling error of a smaller sample.
- *Posterior predictive bands* were wrong for observables whose numbers are very much smaller than those of the others.
- *Normal priors* that are almost flat between their limits had a wrong standard deviation in the tables.
- *The effective sample size* did not take `thin` into account.

**New**
- After the sampling, BPK checks whether the walkers missed a separate mode of the posterior that the optimizer had
  found.
- [`examples/master_config.yaml`](examples/master_config.yaml) and
  [`master_parameters.yaml`](examples/master_parameters.yaml) explain every option.
- The documentation has pages of its own in [`manual/`](README.md#documentation), and there is this changelog and a
  [citation entry](CITATION.cff).
- `bpk.SamplerResult`: what the result of every sampler has, so that code need not depend on emcee.
- Tested on Python 3.10 to 3.14, with the oldest and the newest versions of the libraries. The oldest scikit-learn is
  1.4.2, matplotlib 3.8.4, corner 2.2.1 and joblib 1.4.
- Every later version is tested with [stored configurations](tests/compatibility/README.md) of this one.
- New warnings: validation points that repeat design points; a scale parameter whose prior or posterior is far from 1; a
  measurement covariance that is nearly singular; `thin` that leaves few draws; exact constraints from a chain that
  failed its checks.
- `bpk compare-emulators` gives the simulations' `noise` beside the error, and says `below the noise` where it gave an
  error of 0.
- `status.json` has `study`, the command that wrote the directory, unless that was `bpk run`.

**Changed**
- The mean acceptance is flagged below 0.02 instead of 0.1, which was a false alarm for healthy chains with
  many weakly constrained parameters.
- Separate optima raise a flag only if the walkers missed a mode, no longer whenever the optimizer found one.
- The optimized start also works for posteriors very much narrower than the prior.
- A saved emulator is refused if it cannot be read, or no longer gives the predictions it gave when it was saved, for
  example with another version of scikit-learn. The message names the versions. A version that changes nothing no
  longer causes a warning.
- Linux is named as the only supported system. Other systems were never tested.
- `bpk.SamplerCheckError` and `bpk.CalibrationCheckError` can be imported from the package itself.
- Refused, because they gave an error later or numbers without meaning:
  - in `sensitivity`, fewer than 32 `samples` or `draw_samples`, and `emulator_draws: 1`;
  - `predictions.posterior_draws: 1`;
  - more `averaging.draws` than the chain has samples;
  - an infinite `weight` of a move or `window` of the optimized start;
  - a measurement covariance that is singular up to rounding. Some of these passed, and gave a far too narrow posterior;
  - an observable whose simulated values vary only by rounding, and a group with a space at the beginning or end;
  - a holdout or folds that leave runs in which a parameter or an observable does not vary: now by `bpk validate`, not
    during the run;
  - `closure.inference.on_diagnostic_flags`, which had no effect: set `closure.on_diagnostic_flags`;
  - in Python: a `Problem` whose covariance is not symmetric, or whose parameters, observables or number of data do not
    fit the emulator; too few `observable_ids` for `posterior_predictive`; a `thin` that keeps nothing; and a
    `Distribution` with parameters that its kind does not have.
- Input files: a CSV row with more fields than the header is refused, usually a comma without quotes. So is a group of
  some observables called `all`, or called like an observable without a group. For a file that is not UTF-8 the message
  says so.

**Fixed**
- No more false warning "no converged L-BFGS-B run reached the selected hyperparameter optimum" on some processors: a run
  that rounding errors stop at the optimum (`ABNORMAL`, with a slope of almost zero) counts as converged. The fits
  themselves are the same.
- `bpk compare-emulators` at validation points stopped if one of the emulators needs source runs that the
  configuration does not have. Now that one is listed as not compared. A joint factor's interval that ends at a limit
  of the search is shown as `<0.01` or `>100`.
- `bpk closure` with `emulator_inflation: cross_validated`, for runs that share no noise but come in the format for
  common random numbers: each mock's factor is now estimated as in `bpk run`.
- `bpk resume --discard` could be refused because of the closure study's shorter chains.
- `bpk closure --jobs` left worker processes behind when it was stopped with SIGTERM (`kill`). Now `bpk closure`,
  `bpk sensitivity` and `bpk compare-emulators` treat Ctrl-C and SIGTERM as `bpk run` does: status `interrupted` and
  exit code 4.
- `bpk sensitivity config.yaml --exact` is refused at once, not after fitting the emulator.
- An observable called `NA` or `null` lost its name in a resumed run, and a `|` in a name broke the summary's tables.
- Stranded walkers are found even if they are more than half of all.
- A compared emulator that changes one key of `averaging` keeps the others, and so do changes of `optimization` for the
  mocks of a closure study.
- Stopping and resuming:
  - Ctrl-C and SIGTERM are no longer lost while figures are drawn, work while the inputs are read, and are reported with
    the stage after which the run stopped. A second one no longer keeps the state from being written.
  - A run stopped while it wrote a file, a run with a name like `1e6`, `bpk resume ..` from inside a run directory, and a
    chain file damaged by a full disk are handled, or explained in the message.
  - A closure study that is stopped or fails keeps the mocks it has finished.
- Closure studies with held-out banks no longer depend on `--jobs`.
- The report:
  - Values are printed with the digits that their standard deviation needs.
  - A label that Matplotlib cannot draw no longer ends the run: the figure shows it as it is written, with a warning.
  - With more than 10 parameters the curves of a figure have different styles.
  - The summary is written in UTF-8 whatever the system's language settings.
- In Python: BPK no longer changes Matplotlib's back end or closes your figures, and changing a result or an array that
  you gave does not change other results.
- YAML files: a value that overrides one of a merged block (`<<`) is no longer called a duplicate.
- Clearer messages for damaged or incomplete files, an output folder that cannot be created, a prior outside the design's
  range, and correlation matrices that were rounded.

## 0.13.0 (2026-12-24)

- Averaged GP hyperparameters work with source runs (multifidelity, `implementation: builtin`).
- `bpk compare-emulators` compares every emulator on the target runs alone, and the averages with the source runs.

## 0.12.0 (2026-12-24)

- Averaged GP hyperparameters work with noise shared between design points.
- The optimized start handles optima at many prior bounds.
- Needs pandas 2.2.2 or newer.

## 0.11.0 (2026-12-24)

- `emulator.settings.hyperparameters: averaged` averages the emulator over the uncertainty of the GP hyperparameters,
  which the best fit ignores. Off by default.
- `emulator.backend: gpy` or `surmise`: other emulator libraries (optional installations).
- `bpk compare-emulators` compares several emulators on the same data.

## 0.10.0 (2026-12-22)

- `bpk closure` and `likelihood.emulator_inflation: cross_validated` work with source runs.
- Runs that share no noise are treated as independent, also in the format for common random numbers.
- A parameter may be constant over the source runs.
- The minimum versions of SALib (1.5.1), h5py (3.11) and emcee (3.1.5) were corrected.

## 0.9.0 (2026-12-21)

- **Results change with `design_correlated_standard_errors`.** The emulator now models the simulator together with its
  realized noise. The earlier treatment was overconfident, more so with more design points. Emulators
  of this kind saved before must be fitted again.
- At least 20 replicates are recommended, whatever the size of the design (before: three per design point).
- Multifidelity emulation takes noisy runs, including common random numbers.
- The cross-validated χ² per observable uses the inflation factor that the likelihood applies.

## 0.8.0 (2026-12-21)

- Multifidelity emulation: runs of a cheaper, possibly biased source model help to emulate the target model
  (`emulator.settings.multifidelity`), with BPK's own model or Emukit's.

## 0.7.0 (2026-12-21)

- `closure.truths: validation_points`: closure studies at points simulated apart from the design, which test the
  emulator that the analysis uses.

## 0.6.0 (2026-12-20)

- `likelihood.emulator_inflation`: an optional factor on the emulator covariance, given or cross-validated along the
  directions in which the parameters move the prediction. Off by default.
- Closure studies split each mock's error into the emulator's part and the measurement's (linear check).

## 0.5.0 (2026-12-20)

- `inputs.simulation_replicates`: BPK estimates the noise shared between design points from banks or bootstrap
  replicates.
- `closure.held_out_banks`: mock data whose simulation noise is independent of the emulator's.
- [`AGENT_GUIDE.md`](AGENT_GUIDE.md), a guide in one file for AI coding agents.

## 0.4.0 (2026-12-16)

- `training_noise: design_correlated_standard_errors`: simulation noise correlated between design points, as with
  common random numbers.

## 0.3.0 (2026-12-11)

- `bpk resume` finishes interrupted runs and extends completed ones. Runs of earlier versions cannot be resumed.

## 0.2.0 (2026-12-10)

- Normal and lognormal priors, optionally truncated.
- Scale parameters, noise correlations per design point, `output_scaling: measurement_sd`, and `de` moves.
- `bpk closure`, `bpk sensitivity`, and the cross-validated check of the emulator's error.

## 0.1.0 (2026-12-10)

- First public version: PCA and Gaussian-process emulator, holdout validation, Gaussian likelihood, emcee.
