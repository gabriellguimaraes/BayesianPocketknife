# Averaging over the GP hyperparameters

`emulator.settings.hyperparameters: averaged` replaces the best-fit Gaussian processes by an
average over all hyperparameter values the runs allow. It is off by default.

Turn it on when the design has few runs (fewer than about 10 per emulated parameter), or when the
[checks of the emulator's error](emulator.md#emulator-error-and-small-designs) call it overconfident.

```yaml
emulator:
  settings:
    pca_components: 5
    hyperparameters: averaged
    averaging: {prior: saas, draws: 32, steps: 1000}   # these are the defaults; the line can be left out
```

## Why

Each PCA component's GP has an amplitude and one length scale per parameter. The
length scale says how far one must move in that parameter for the output to change. The
default (`optimized`) takes the best-fitting values and then treats them as known. With few
runs several quite different values fit almost equally well, and each gives different
predictions. The best fit ignores this, so its error bars are too small.

## What it does

An MCMC chain per component samples the hyperparameters from their
posterior, given the runs. 32 of the sampled sets are kept with the emulator, and every
prediction is the equal mixture of the 32 GPs: the mean of their means, and for the variance
the mean of their variances plus the spread of their means. Where the sets disagree, the
error bar grows. The components' overall means are averaged too, analytically.

## The prior

Averaging needs a prior on the hyperparameters, and with few runs it matters:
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
`weak`, or compare both with [`bpk compare-emulators`](emulator_libraries.md#comparing-emulators).

## What it gained in one application

This was an analysis of U–U collisions, with six emulated parameters, 57 observables and independent
runs. The emulators were judged at 30 validation points. The factor is what the emulator covariance must
be multiplied by to match the actual errors along the parameter directions (1 is right, above 1
overconfident), and the error is in units of the observables' spread:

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

## Cost

Fitting takes seconds instead of a fraction of a second (about 1 s per component at
60 runs), and a prediction, hence the MCMC, 1.5 to 2 times as long. The time grows with
`draws`; 16 are a little noisier, and more than 32 gain little.

## What to check

- The run warns if a component's chain is too short (fewer than 200 independent draws) or if
  walkers were still in a region of low probability after the burn-in. In both cases increase `steps`.
  With 20 parameters and exact runs, `saas` needed 3000.
- `summary.md` lists the median hyperparameters. A SAAS length scale far above 1 means that the
  runs show no dependence on that parameter.
- The checks of [Emulator error and small designs](emulator.md#emulator-error-and-small-designs) work as
  before, and `likelihood.emulator_inflation` can be used on top. Usually one of the two is
  enough: averaging corrects the cause and also improves the predictions, the factor only
  widens the error bars.

## With common random numbers

The GPs then model the [realized output](training_noise.md#how-bpk-uses-it), and each has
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

The synthetic data are ten datasets per size, drawn from GPs like those of the U–U runs, with their real
noise factor (medians; for U–U, the averaged rows are the median of three seeds). At 15 runs the best
fit depends on the optimizer's random starts: 12 to 16. The noise estimate alone does not do it:
best fits with it still needed 8.8, 2.2 and 1.8 on the U–U runs.

In closures of these U–U runs (30 validation points, `saas`), the joint coverage at 50/68/90/95 %,
averaged over measurement draws, went from 0.06/0.12/0.30/0.41 to 0.50/0.64/0.80/0.84 at 15 runs
and from 0.41/0.59/0.85/0.92 to 0.48/0.65/0.88/0.94 at 60. At 15 runs the posterior means also came
closer to the truth, by 9 to 26 % depending on the parameter.

## With source runs

With [multifidelity emulation](multifidelity.md) (`implementation: builtin`),
each component's model is target = ρ source + δ, and the chain samples all of it together: the
source's hyperparameters, those of the discrepancy δ, and ρ. The source and δ each get the prior
chosen above, and ln ρ ~ N(0, 1): ρ is positive, as in the best fit, and mostly between 0.4 and 2.7.
With 6 parameters that is 17 numbers per component instead of 8. Common random numbers work too; the
noise the runs do not share is then set for each fidelity from its own noise factor.

In the same analysis, 50 runs of Pb–Pb collisions served as the source. These are the factors needed at the
30 validation points, jointly, for 15 / 30 / 60 U–U runs, and the emulator's rms error in units of the
observables' spread:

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
