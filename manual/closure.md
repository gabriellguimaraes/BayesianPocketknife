# Closure studies

A single closure test (one truth, one noise draw) says little about whether the posteriors
are *calibrated*, meaning the true value falls inside the 68% region about 68% of the time.
`bpk closure` checks this on your own configuration, without a simulator:

```bash
OPENBLAS_NUM_THREADS=1 bpk closure config.yaml --mocks 100 --jobs 8
```

It analyses mock data whose true parameters are known. They can come from:
- **held-out design points** (default), as described first;
- **[held-out banks](#held-out-banks)**, for simulations with common random numbers: BPK chooses this
  itself when it has the per-bank values;
- **[validation points](#validation-points)**, simulated apart from the design. This is the strongest
  check, because it tests the very emulator that the analysis uses.

## How it works

1. **Folds.** The design points are split into `folds` folds. Each fold gets an emulator
   fitted on the other folds, so a mock's truth is never in its emulator's training set.
2. **Mocks.**
   - Each mock takes a design point (with source runs: a target run) inside the prior: its
     parameters are the truth.
   - Scale parameters get a truth drawn from their prior and multiply the outputs.
   - The mock data are the simulated outputs plus a draw from the measurement covariance.
   - With noisy training data, the point's own simulation noise is added to the mock's
     covariance. Otherwise the posteriors would look too narrow for the scatter.
3. **Inference.** Every mock is analysed with the configuration's likelihood, priors and
   sampler. `closure.inference` can override sampler settings, for example shorter chains; of
   `optimization` it changes only the keys that are given. To make a study with calibration flags fail, set
   `closure.on_diagnostic_flags`.
4. **Calibration.**
   - For each parameter, the quantile of the truth in its marginal posterior should be
     uniform over the mocks. So should the joint highest-posterior-density level of the
     truth.
   - The report gives coverage at 50/68/90/95% with binomial 95% bands, Kolmogorov–Smirnov
     uniformity tests (Bonferroni-corrected), the mean standardized bias, a coverage plot
     and rank histograms.
   - Each parameter and the joint posterior get a verdict: consistent with calibration,
     overconfident or underconfident. (Mocks at validation points share one emulator's error;
     their verdicts
     come [from other tests](#validation-points).)
5. **Linear check.** Each mock's error, linearized at its truth, is split into the model's
   part (emulator error and the mock's own simulation noise) and the measurement draw's part.
   The summary ("Linear check") and `calibration.json` (`linear`) give per parameter the RMS z
   of this closure's draws and with the measurement draw averaged out (exact in the linear
   model), the model part's RMS z against its predicted variance, and its share of the
   variance; and the joint coverage both ways (per mock in `mocks.csv`, `linear_*`). The
   prior bounds are ignored, so the 50 and 68 % numbers are the reliable ones. Every mock counts
   equally here, except in the sampled RMS z, which is weighted as [the calibration](#limits-and-advice).
   - **Closures of one `run.seed` share their measurement draws and scale-parameter truths.**
     Two closures that differ in the emulator (k, banks) are then one experiment for the
     parameters the measurement dominates. Compare them by the averaged numbers.
   - A model-part RMS z above 1 means the emulator covariance understates the error along that
     parameter's direction; see [`likelihood.emulator_inflation`](emulator.md#inflating-the-emulator-covariance),
     which the mocks also use.

Results go to `<output_root>/<run.name>-closure/<timestamp>/`: `summary.md`, `figures/`, and the tables of
[Outputs](outputs.md#a-closure-study-bpk-closure).

Each mock has its own seeds, so with `OPENBLAS_NUM_THREADS=1` the results do not depend on `--jobs`. (Another number
of threads changes the last digits, and with them the chains.)

## Limits and advice

- **Where it checks calibration.** The truths are design points, not prior draws, so
  calibration is checked where the design has support. With about 100 mocks, only clear
  miscalibration is detectable.
- **Non-uniform priors.** Calibration is defined for truths drawn from the prior, while the
  design fills the prior box roughly uniformly. So each mock is weighted by the prior density
  at its truth (`prior_weight` in `mocks.csv`), and coverage, bias and the rank tests are
  weighted. Bands and tests use the effective number of mocks, which is reported and flagged
  when below a third of the mocks. Uniform priors give equal weights.
  - The weights assume the design is spread evenly over the prior's range, as a Latin
    hypercube or similar space-filling design is. A design drawn from the prior itself
    would be counted twice.
  - The study checks this assumption for each emulated parameter (a Kolmogorov–Smirnov test
    of evenness) and flags a clearly uneven design.
- **Sampler flags.** Mocks whose sampler raised flags are counted and reported; stranded
  walkers make posteriors too wide.
- **Cost.** It is one inference per mock, so use `--jobs`. Each mock needs fewer steps than
  a final analysis, because only its quantiles are used.

## Held-out banks

With [common random numbers](training_noise.md#common-random-numbers), a design point's simulated
values share their noise with the training values, and the emulator has partly learned it. Mocks built
from design points are therefore easier than real data, which carry no simulation noise. With per-bank
values (the replicates with `kind: banks`, or `inputs.simulation_banks` when the noise comes from a
factor or bootstrap replicates), each mock instead holds out a group of g of the B banks:

- its emulator is fitted without the mock's fold, on the values without those banks,
  (B · value − their sum) / (B − g);
  - with the noise estimated from the banks, its noise is re-estimated from the other banks;
  - otherwise it is the supplied noise times √(B / (B − g));
- its data are the held-out banks' mean at the design point, plus measurement noise;
- its likelihood adds that mean's noise covariance, estimated without those banks.

The mock's simulation noise is then independent of its emulator's training noise, as real
data's is. Banks rotate over the mocks in B / g groups, so mocks in different groups have
independent noise.

**Choosing g (`closure.held_out_banks`).** The mocks' simulation noise is G r times the
measurement variance, with G = B / g groups and r the analysis's simulation variance over the
measurement variance (median). Few banks per mock make the mocks noisier than real data, and
the check less sensitive; many make few groups, whose mocks share their noise. By default BPK
takes G = round(1 / r) groups, at least 5, so the mock noise is about the measurement
variance. On the CRN toy example (120 banks, 40 design points, r ≈ 0.45, 40 mocks):

| Banks per mock (groups) | Mock noise / measurement | Joint 95% coverage, exact noise factor | Same, noise estimated from the banks |
| --- | --- | --- | --- |
| 1 (120) | 55× | 0.95, standardized bias up to 0.6 | 0.93, similar bias |
| 12 (10) | 4.6× | 0.88 | 0.88 |
| 24 (5), automatic | 2.3× | 0.90 | 0.93 |
| 60 (2) | 0.9× | 0.82 | 0.82 |

With 40 mocks none of these is flagged, and a coverage of 0.95 is uncertain by about 0.03.

The study warns:
- when the mocks' noise exceeds 3× the measurement variance;
- when there are fewer than 5 groups;
- when the noise is estimated from the banks and each mock's emulator has fewer than 20 banks.
  Its emulator is then more overconfident than the analysis's, which uses all banks, so the
  study is pessimistic.

**Limits.** The mocks' own simulation noise dilutes errors of about the same size as the
analysis's simulation noise, such as the error the shared noise leaves in the latent mean.
With `likelihood.emulator_uncertainty: false` the likelihood ignores that error. The mocks
contain it but are much less sensitive to it than the real analysis is affected, so BPK
measures it instead and reports it as with design-point mocks. On the toy with 40 mocks,
design-point and held-out-bank mocks both came out moderately overconfident without emulator
uncertainty (joint 68% coverage 0.45 and 0.47), but only the design-point study was flagged. The
check is most sensitive when the simulation noise is small compared with the measurement errors.

## Validation points

Design-point closure tests emulators fitted without each mock's fold, at points the design was
built around. It cannot test the emulator the analysis uses away from its training points, and
with common random numbers it cannot see what the shared noise does to that emulator.
Validation points can: points simulated apart from the design, with random numbers of their
own. Simulate a few tens (an independent space-filling design over the prior box), give them
as `inputs.validation_design`, `validation_simulations` and `validation_replicates`, and set
`closure.truths: validation_points`:

- One emulator is fitted on all design points, as `bpk run` fits it (same seeds), with
  `likelihood.emulator_inflation` applied as in the run (`cross_validated`: the factor
  cross-validated on the design, as the run estimates it).
- **The emulator is checked at all validation points jointly.** The residuals (simulated value
  minus latent prediction) are projected on the directions the parameters move the predictions
  in, and their χ² is compared with its expectation under the emulator's covariance, the points'
  own noise and the measurement covariance (the parameter-direction statistic of
  [The cross-validated factor](statistical_model.md#the-cross-validated-factor)). The emulator's covariance is
  taken over all points at once, including between them:
  the GP posterior covariance between points and, with noise correlated between design points,
  the part driven by the shared noise, which every point inherits. The report gives:
  - the χ² without inflation and at the factor applied;
  - the factor the points need, with a 95 % interval (the factors whose χ² excess lies
    within ±1.96 sd);
  - the same treating the points as independent, which overstates the evidence;
  - per point, χ² over its expectation and the distance to the nearest design point.

  This check needs about 56 × (points × observables)² bytes of memory: 0.16 GB for 30 points and 57
  observables, 5.6 GB for 100 and 100. A warning says when that is more than the computer has free.

  It is a calibration flag if the errors are not as expected at the factor applied (χ² excess beyond
  ±1.96 sd). The search for the factor spans 0.01–100, and an end of the interval there is open: `>100` means
  100 or more. Sometimes no factor makes the errors as expected, because they lie in directions in which the
  emulator's covariance is small, such as a scale parameter's. The report then says `no estimate` and gives
  the interval, or `at least 100` if the errors are far larger than expected (3 sd). As in the
  cross-validation, [all parameter directions count alike](emulator.md#along-the-parameter-directions),
  also those about which the data say little.
- Each validation point also becomes a mock, as with design points: its parameters are the
  truth, scale parameters get prior draws, the data are its simulated values plus a
  measurement draw, and the likelihood adds the point's own noise covariance. Coverage, ranks
  and the linear check are reported as usual.
- **The mocks share the emulator's error**, so their errors are correlated and the binomial
  bands and uniformity tests, which assume independent mocks, overstate the evidence. Their
  verdicts come from shared-error tests instead. Each mock's analysis is linearized at its truth;
  with the emulator's covariance between the points (times the applied factor) and independent
  measurement and simulation noise, this gives the correlation of z = (posterior mean − truth) / sd
  between mocks and parameters. The prior is part of the linearized analysis: in a direction the
  data hardly constrain, the posterior mean stays near the prior's, and the error is the truth's
  scatter about it. Per parameter, the mean of z (bias) is compared with its standard
  error under that correlation, and the mean of z² (spread) with 1 (scaled χ²); jointly, the vector of
  the mean errors, in units of the prior standard deviations, with its covariance (χ²). All are
  two-sided and Bonferroni-corrected (family-wise 0.01).
  The report gives the effective number of mocks per parameter: what the mocks are worth for the
  bias. The coverages and the uniformity p-values are still shown, without verdicts
  (`calibration.json` keeps theirs as `uniformity_verdict`). A mock whose linearization fails is
  left out of these tests; the summary and the flags say how many (`mocks_left_out`).

On the synthetic CRN example (10 points; the emulator's errors in one observable correlate 0.66
between points on average), residuals drawn from the emulator's own joint error model give a
joint excess z with mean 0 and sd 1.0, and the 95 % interval covers the true factor 77 times in
80; treated as independent points the same z has sd 1.6. One draw of the factor is noisy and
skewed (at a true factor 1: median 0.69, 16–84 % 0.27–2.1), so read the interval. For the mocks
(their linearized analyses, with data drawn the same way), the shared-error bias z has sd
1.00–1.05, and the spread and joint p-values are uniform. With the standard error of independent
mocks the same z has sd 1.3–2.8: the first parameter's 10 mocks are worth 2.5–3.7 independent
ones.

The points must not be those of the design, where the emulator is better than elsewhere. BPK warns if they are, as
happens when both come from the same generator with the same seed.

The points' noise must be independent of the design's and of each other's: simulate each point
with random numbers of its own, not the design's common random numbers. BPK cannot check
independence from the design. Between the points, it warns when the replicates correlate
(median over observables of the mean correlation between points above 0.1 and 4 sd of
independent points), as when every point reuses one bank's random numbers. Bootstrap replicates
resampled separately per point cannot show this. Every point uses the configuration's measurement
covariance, and each point's noise covariance is estimated from its replicates (use more replicates
than observables).
