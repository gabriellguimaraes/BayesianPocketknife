# The emulator

BPK replaces the simulator by an emulator. A principal component analysis (PCA) compresses the
observables into a few components, and one Gaussian process (GP) per component interpolates between the
design points. Every prediction comes with a covariance across all observables: the GPs' uncertainty plus
the part of the variation that the retained components leave out. The formulas are in
[Statistical model](statistical_model.md#emulator).

This page is about its two main settings and about checking its error bars. Related pages:
- [Averaging over the GP hyperparameters](averaging.md), for designs with few runs;
- [Training noise](training_noise.md), for simulations with statistical noise;
- [Multifidelity emulation](multifidelity.md), which adds runs of a cheaper model;
- [Other emulators](emulator_libraries.md), GPy and surmise, and comparing emulators.

## Number of components

`emulator.settings.pca_components` has no default. Run with a few values and compare the validation
section of `summary.md`:
- the held-out z-scores should have RMS ≈ 1;
- the component χ²/dof should be consistent with 1;
- the truncation-energy ratio should be ≈ 1.

Then take the smallest value that keeps the emulator error small compared with the
measurement errors.

## Output scaling

Before PCA, each observable is centred on its training mean and divided by a scale
(`emulator.settings.output_scaling`):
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

## Emulator error and small designs

With few design points per parameter, the emulator's error bars are often too small, for two reasons:
- the best-fit GP hyperparameters are treated as if they were known exactly;
- the covariance of the part that PCA leaves out is estimated from few residuals.

The posteriors then come out overconfident. In a calibration study on a two-parameter toy problem, 30 and
80 design points gave calibrated posteriors, but with 15 points the joint 95 % regions held the truth only
88 % of the time.

[Averaging over the hyperparameters](averaging.md) removes the first cause. The two checks below tell
whether there is a problem.

### The cross-validation check

`validation.cross_validation_folds` (default 5) predicts every design point with an emulator fitted without
its fold. For each point it computes the χ² per observable that the point's simulated outputs would have as
data at the true parameters, with the likelihood's own covariance:
- the measurement covariance;
- the emulator covariance, if `likelihood.emulator_uncertainty` is on, times the factor that
  `likelihood.emulator_inflation` applies;
- the point's own simulation noise.

The mean over the points is 1 if the emulator error is as large as the likelihood assumes. **The run warns
above 1.10, if the excess is significant (z ≥ 3).** In the study above, every 15-point design triggered the
warning, and none of the larger ones did.

The value is in the summary's validation section and in `validation/metrics.json`. The values per point, in
`validation/cross_validation.csv`, show where the emulator fails, often at the edges of the design. The
check costs one more emulator fit per fold.

When it warns:
- average over the GP hyperparameters, or add design points (with source runs: target runs);
- or check the actual calibration with [`bpk closure`](closure.md);
- with `emulator_uncertainty: false`, the warning also means that the emulator error should be included.

### Along the parameter directions

χ²/m averages over all m observables, but the posterior responds to the emulator error only along the few
directions in which the parameters move the prediction. An emulator can understate its error there and still
give χ²/m ≈ 1.

The same cross-validation therefore also estimates a factor *a* on the emulator covariance: the one at which
the errors along those directions are as large as stated. 1 is right, above 1 the emulator is overconfident
where it matters. The [statistical model](statistical_model.md#the-cross-validated-factor) defines it.

- **Where to look.** The summary and `validation/metrics.json` (`cross_validation.emulator_inflation`) give
  *a*, its value per fold, a leave-one-fold-out standard error, and the excess at a = 1 as a z. The z assumes
  independent points, but the errors of one fold are correlated, so the standard error is the better guide.
- **The run warns** when *a* ≥ 1.2 with an excess of z ≥ 3 and nothing is inflated.
- **Range.** The search spans 0.01 to 100. A factor at an end is reported as "at most 0.01" or "at least 100"
  (`factor_at_limit`), without a standard error.
- **No estimate.** If not even 100 is enough although the errors at *a* = 1 are not significantly too large
  (z < 3), there is no factor: `factor` is null, `no_estimate` gives the reason, and nothing is inflated. That can
  happen with a scale parameter and few, noisy runs.
- **It counts all parameter directions alike,** also those about which the data say little. Parameters that the data
  hardly constrain therefore pull the factor to 1 or below, and the emulator can still be overconfident along
  the others. If the posterior of some parameters is as wide as the prior, check with [`bpk closure`](closure.md).
- **It is rough with few runs.** Each fold's emulator has fewer points than the final one, which matters most
  when points are few. On random smooth functions of three and five parameters (14 designs per size, five
  folds), it was more than 1.5 times the factor that 200 independent points needed in 14–79 % of the designs
  with 6 runs per parameter, in 0–21 % with 10, and in at most 7 % with 15 or more. Below 10 runs per emulated
  parameter (with source runs: target runs) BPK says so. The covariance without a factor is often too small
  there as well: with 6 runs, by more than 1.5 times in 7–93 % of the designs. Only more runs settle it.

### Inflating the emulator covariance

`likelihood.emulator_inflation` is the factor by which the likelihood multiplies the emulator covariance:

```yaml
likelihood:
  emulator_inflation: cross_validated   # default: none. Or a number of at least 1
```

- **`none`** (default): the emulator covariance as it is.
- **A number** ≥ 1: that factor, for example from a study of your own.
- **`cross_validated`**: the factor *a* above, but at least 1.

**When to use it.** The factor is a calibration, not a cure: it widens the error bars, but does not improve
the predictions. Prefer averaging over the hyperparameters, or more design points. When neither is enough, use
`cross_validated` and report the result with and without it. It assumes that all parts of the emulator
covariance understate the error by the same factor. After averaging, look at the check again: usually no
factor is needed.

**What else uses it.** The sensitivity analysis uses the same factor. `bpk closure` estimates each mock
emulator's own factor by cross-validating its training points, so no mock helps to set its own factor; that
costs `closure.folds` × `validation.cross_validation_folds` more fits. A `cross_validated` factor comes from
the same points as the cross-validation check, so the check with it is not independent. Closure is.

**Example.** An analysis with 50 design points, five emulated and two scale parameters, 57 observables, and
noise shared between design points had χ²/m = 1.04 while *a* was 1.45 ± 0.14. Closure studies of the same
mocks, without and with `cross_validated`, gave this joint coverage at 50/68/90/95 %, averaged over
measurement draws:

| Mocks | Without | With `cross_validated` |
| --- | --- | --- |
| at design points | 0.44/0.61/0.84/0.90 | 0.61/0.77/0.92/0.96 |
| with held-out banks (simulation noise independent of the training noise) | 0.36/0.54/0.80/0.88 | 0.48/0.66/0.88/0.94 |
| at 30 validation points | 0.42/0.60/0.85/0.92 | 0.52/0.70/0.91/0.96 |

The posteriors widened by at most 12 %. The joint check of the emulator at the validation points was
inconclusive on its own (factor 1.17, 95 % interval 0.90–1.60).

**With noise shared between design points,** the cross-validation predicts the noisy value, and its whole
covariance is multiplied, including the terms that come from the noise. The likelihood multiplies the
covariance of the noise-free output, where those terms have another share. One factor for both assumes that the
noise model understates the error as much as the GPs do. The run also reports what the factor would amount to
if the noise model were exact (`shared_noise` in `cross_validation.emulator_inflation`). In the example that
was 1.39 instead of 1.45, so the common factor was the more conservative. A large gap between the two means
that the choice matters.
