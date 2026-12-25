# Multifidelity emulation

Sometimes the model of interest, the *target*, is expensive, and a cheaper model approximates it
(a coarser grid, fewer events, simpler physics). Runs of the cheaper *source* model can then help
emulate the target. The analysis stays at the target model:
- the `design` and `simulations` files hold the target runs;
- the measurement is compared with the target model;
- the source runs only train the emulator.

The two models are also called *fidelities* below.

```yaml
inputs:
  source_design: source_design.csv          # the source runs' parameters, in the format of the design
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

## The model

Each retained PCA component follows the autoregressive model of Kennedy and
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
    ([Independent runs in this format](training_noise.md#independent-runs-in-this-format)); the other
    fidelity is not affected.

## The common PCA basis

Both fidelities share one basis:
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

## Extrapolation

The discrepancy between the models is learned from the target runs, so beyond
their range it is extrapolated even where there are source runs. The checks for posterior samples
and held-out points outside the training bounds, and the Sobol ranges, use the target runs' range.

## Validation

The holdout and the cross-validation hold out target points:
- **Counterparts.** By default (`validation.source_counterparts: drop`), the source run at a
  held-out point's parameters is held out too. The point is then predicted as a new parameter
  point, which is the task inference faces. `keep` keeps that source run. Two runs are at the
  same parameters if every parameter that varies over the source runs agrees within 1e-4 of its
  range. If many target runs have a source run within 5e-3 but not 1e-4, a warning asks whether
  the files round the same points differently.
- **Comparison.** The cross-validation also fits the same folds with the target runs alone. For
  each point it takes the squared error over the training variance, and tests the mean log ratio
  of the two against its standard error (|z| ≥ 2). If the target runs alone cannot be fitted in
  some fold, the comparison is skipped with a warning.
- **Warnings.** A source that makes the emulator worse is reported as negative transfer, with a
  warning. One cause is a source whose outputs vary in patterns the target does not have: they
  take up part of the common basis. A fitted ρ at its lower bound (0.01) means that the source does not
  inform that component; the fit warns about that too.

## Emukit's models

`implementation: emukit` uses [Emukit](https://github.com/EmuKit/emukit)'s models on the same PCA basis.
They need `pip install 'emukit[gpy]'`.
- **`linear`** is Emukit's `GPyLinearMultiFidelityModel`, the same autoregressive model, so it
  cross-checks the builtin one. At fixed hyperparameters, the two agree to 1e-5 in the tests.
  Fitted with BPK's hyperparameter bounds, which BPK applies to Emukit too, their ρ agree to 0.4%
  on the toy.
- **`nonlinear`** models target(θ) = g(θ, source(θ)) (NARGP; Perdikaris et al. 2017). It suits a
  source related to the target nonlinearly. Its prediction is an average over `samples` values of the
  source's prediction. It gives no joint covariance between points and no joint
  draws, so `sensitivity.emulator_draws` must be 0. With few target runs its fit often misses the best
  hyperparameters, though the predictions change little; more `optimizer_restarts` help.
- **Noise.** Both take deterministic runs only: Emukit's noise is one level per fidelity.

## What it gains on a toy

[`examples/synthetic_multifidelity`](../examples/synthetic_multifidelity/README.md):
12 target runs and 60 runs of a biased source.
- **Accuracy.** In cross-validation, every target point is predicted better with the source
  runs. The typical error ratio is 0.33, z = −4.3.
- **Calibration.** The likelihood χ²/m is 1.17, against 2.34 for the target runs alone.
- **Size.** Over random designs, the relative RMSE falls from 0.26 to 0.054 with 8 target runs,
  and from 0.10 to 0.044 with 12. With 24 target runs the two are about equal.
- **Closure.** At 30 validation points the posteriors are calibrated without inflation. The
  cross-validated factor, 2.3 from 12 target runs, is larger than those points need.

## Closure studies

`bpk closure` works as with one fidelity ([Closure studies](closure.md)):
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

## Limits

- **Fidelities.** Two.
- **Training noise.** Every mode for `builtin`; `deterministic` for `emukit`.
- **Few target runs.** By default the hyperparameters are plug-in estimates, as for one fidelity, so
  with very few target runs the predictions are often overconfident. The cross-validation check says
  so, but the factor it estimates is itself rough below about 10 target runs per parameter.
  [Averaging over the hyperparameters](averaging.md#with-source-runs) removes most of the
  overconfidence (`builtin` only).
