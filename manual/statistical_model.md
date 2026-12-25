# Statistical model

What BPK computes, exactly. The other pages say when to use what.

**Notation.** θ is the parameter vector, with D parameters. y holds the m observables, and d their measured
values. The design has n points, with simulated values y_i at θ_i. a ∘ b is the elementwise product, and
diag(a) the diagonal matrix with diagonal a.

## Sources of uncertainty

| Source | Treatment |
| --- | --- |
| Measurement | C_measurement, given: from the standard errors, or a full covariance |
| Interpolation between design points | The variance of the Gaussian processes |
| Compression by PCA | A constant covariance, from the training residuals |
| Statistical noise of the simulations | Known Gaussian noise ([below](#training-noise)). `deterministic`: none |
| GP hyperparameters | `optimized`: not included. `averaged`: [included](#averaged-hyperparameters) |
| An emulator covariance that is too small | Optional factor, `likelihood.emulator_inflation` |
| Difference between simulator and nature | Not included |

## Emulator

Everything is fitted on the training points only.

1. **Inputs** are scaled to the unit box, x = (θ − a) / (b − a), with a and b the smallest and largest value of
   each parameter in the training design. A later change of the prior does not change a fitted emulator.
2. **Outputs** are scaled per observable, z = (y − ȳ) / s, with ȳ the training mean. s is the standard deviation
   over the training points (`output_scaling: standard`) or the measurement standard error (`measurement_sd`).
   "Standardized" below means these units.
3. **PCA** keeps k components, the rows of W (k × m, orthonormal), and gives the scores t = z Wᵀ. It needs
   k ≤ min(n − 1, m), and every kept eigenvalue above 10⁻¹² of the largest.
4. **GPs.** Each score, divided by its standard deviation, has its own GP with the kernel

       k(x, x′) = σ² (1 + r + r²/3) e^(−r),   r² = 5 Σ_d (x_d − x′_d)² / ℓ_d²      (Matérn-5/2)

   Maximum marginal likelihood gives σ² in [10⁻³, 10²] and each ℓ_d in [10⁻², 10²]. The first optimization starts
   at ℓ_d = 0.3, and `optimizer_restarts` more start at random values. Very smooth outputs reach the upper bound of
   σ²; that is recorded and harmless. A lower bound is reached by rough or noisy outputs and raises a warning.
   `jitter` is a small number on the diagonal for numerical stability, not a noise model.
5. **Truncation covariance.** With R the training residuals z − t W of the discarded components,

       S_trunc = Rᵀ R / (n − 1).

   It is constant in θ and orthogonal to the kept components, so nothing is counted twice. It comes from the
   training points themselves, so it can be too small; the validation checks it.

**Prediction.** With u_j(θ) and v_j(θ) the GPs' predictive means and variances of the scores:

    mean(θ)       = ȳ + s ∘ (u(θ) W)
    C_emulator(θ) = diag(s) [ Wᵀ diag(v(θ)) W + S_trunc ] diag(s)

C_emulator is the uncertainty about the simulator's noise-free output at θ. It does not contain the measurement
errors.

### Training noise

With `independent_standard_errors` or `correlated_standard_errors`, a simulated value is the simulator's
output plus Gaussian noise, independent between design points and known. In standardized units its covariance
at design point i is

    N_i = A_i R_i A_i,   A_i = diag(standard errors of point i / s),

with R_i the noise correlation between observables (the identity in the independent mode).

- **GPs.** The noise of score j at point i, (W N_i Wᵀ)_jj, is fixed observation noise of that GP. The noise
  correlation between scores is neglected. The GPs predict the noise-free output.
- **Truncation.** The residuals contain noise too. Its expected part, P N̄ P with P = I − WᵀW and N̄ the mean of
  the N_i, is subtracted from S_trunc, and negative eigenvalues are set to zero. The noise of the mean ȳ outside
  the kept components, P N̄ P / n, is left out.

### Noise shared between design points

With `design_correlated_standard_errors`, the noise at design point i is F_i ξ, with ξ ~ N(0, I) the same for
all points; in standardized units F_i becomes A_i (m × r). Shared noise is a smooth function of θ, which the data
cannot tell apart from the simulator h. So the emulator models the *realized output* g(θ) = h(θ) + A(θ) ξ:

- **Fit.** PCA and the GPs are fitted to the noisy values as they are, and nothing is subtracted from S_trunc.
- **Noise not shared between runs.** GP j has a white-noise term ν_j ≤ mean_i (W A_i A_iᵀ Wᵀ)_jj, fitted with the
  hyperparameters and left out of u_j and v_j.
- **Latent output.** h differs from g by the noise at θ, which is estimated from the design points nearby:

      Φ(θ) = Σ_i w_i(θ) A_i,
      C_emulator(θ) = diag(s) [ Wᵀ diag(v(θ)) W + Φ(θ) Φ(θ)ᵀ + S_trunc ] diag(s),

  with w_i(θ) normalized Gaussian kernel weights, whose length scales minimize the leave-one-out error
  π = Σ_i ‖A_i − Φ₋ᵢ(θ_i)‖² / Σ_i ‖A_i‖² (Φ₋ᵢ: without point i). π is the share of a run's noise that its
  neighbours' noise does not predict.
- **Other runs with the same random numbers** (held-out points, closure mocks) are g plus their own part of the
  noise: the same mean, and π A Aᵀ in place of Φ Φᵀ, with A the run's own factor.

If no two runs share any noise, the runs are treated as in the section before, with the N_i that their
factors give.

### Averaged hyperparameters

With `hyperparameters: averaged`, a normalized score is modelled as

    t_i = μ + f(x_i) + noise,   f ~ GP(0, k),   μ ~ N(0, 1),

with the noise variances known (with noise shared between design points: π times the projected noise). μ is
integrated out exactly. The other hyperparameters have these priors:

- **`saas`:** 1/ℓ_d² = τ² ρ_d, with ρ_d ~ half-Cauchy(1), τ² ~ half-Cauchy(0.1), and σ² ~ Gamma(shape 2,
  rate 0.15).
- **`weak`:** ln ℓ_d ~ N(ln 2, 1), and σ² uniform in its logarithm, both within the bounds of the best fit.

An emcee chain per score draws from the posterior, with 32 walkers or 2 (dimension + 1) if that is more. The first
third is discarded, and `draws` sets are chosen at random from the rest. A warning says if it holds
fewer than 200 independent draws. The prediction is that of the equal mixture of the GPs:

    u_j = mean over the draws of u_j^(q)
    v_j = mean over the draws of v_j^(q) + variance over the draws of u_j^(q)

### Source runs

With [source runs](multifidelity.md), each score follows t_target(x) = ρ t_source(x) + δ(x), with ρ in [10⁻², 10²]. All
runs of both models are fitted as one GP, with the kernel

    ρ^(l + l′) k_S(x, x′) + l l′ k_δ(x, x′)

between runs of the models l, l′ (0: source, 1: target). k_S and k_δ are each 1 + the Matérn kernel above; the 1 is the
prior variance of that function's mean. u_j and v_j are the prediction for the target.

- **Scales.** ȳ is the target runs' mean, and the source is centred on its own. With `standard`, s² is the mean of
  the two variances. If any observable's spreads differ by more than a factor 3, all source outputs are first
  rescaled to the target's spread.
- **Basis.** W holds the leading eigenvectors of the average of the two covariance matrices, so both models count
  equally, however many runs each has. S_trunc comes from the target runs' residuals.
- **Noise.** As above for each model. With shared noise, each has its own white-noise term, and Φ and π are
  those of the target runs.
- **Averaged:** k_S, k_δ and ρ are sampled together, with ln ρ ~ N(0, 1) and the priors above for each of the two
  GPs.
- **`nonlinear`** (Emukit): t_target(x) = g(x, t_source(x)) with g a GP. Mean and variance are averages over
  `samples` quantiles of the normal distribution of t_source(x).

## Scale parameters

Parameters with a `scales` entry are sampled but not emulated. With the emulated parameters θ_e and the scale
parameters λ_k with powers p_kl:

    F_l(θ)     = ∏_k λ_k^(p_kl)
    model(θ)   = F(θ) ∘ mean(θ_e)
    C_model(θ) = diag(F(θ)) a C_emulator(θ_e) diag(F(θ))

a is the inflation factor, 1 by default. Without scale parameters F = 1. The measurement covariance is not scaled.

## Likelihood

    r(θ) = d − model(θ),   C(θ) = C_measurement + C_model(θ)
    log L(θ) = −½ [ rᵀ C⁻¹ r + log det C + m log 2π ]

- The sum of the covariances assumes that the errors of measurement and emulator are independent.
- `likelihood.emulator_uncertainty: false` sets C_model = 0, and the run warns.
- The computation uses a Cholesky factorization and adds no regularization. If it fails, the error names θ.
- A measurement covariance must list every pair, be symmetric to 10⁻⁸ in correlation units, and be positive
  definite beyond rounding errors. Missing entries are refused, never taken as zero.

### The cross-validation check

Every design point i is predicted by an emulator fitted without its fold. With e_i the simulated values minus the
prediction, S_i the emulator's covariance (0 with `emulator_uncertainty: false`), a the inflation factor
applied, N_i the point's own noise, and
Σ_i = C_measurement + a S_i + N_i, the expected χ² per observable at the true parameters is

    [ tr(Σ_i⁻¹ C_measurement) + e_iᵀ Σ_i⁻¹ e_i ] / m,

whose mean over the points is 1 if the covariances are right. Scale parameters are taken at 1. With noise shared
between design points, the prediction is of the noisy value (its covariance has the π term), and N_i = 0.

### The cross-validated factor

The same predictions give the factor of
[`likelihood.emulator_inflation: cross_validated`](emulator.md#inflating-the-emulator-covariance). J_i is the
derivative of the prediction at point i with respect to all parameters. With Σ_i(a) = C_measurement + a S_i + N_i,
the projection on the directions in which the parameters move the prediction is

    Π_i = Σ_i⁻¹ J_i (J_iᵀ Σ_i⁻¹ J_i)⁻¹ J_iᵀ Σ_i⁻¹,

and a is the factor at which the errors in these directions are as large as expected:

    Σ_i e_iᵀ Π_i(a) e_i = Σ_i tr( Π_i(a) (a S_i + N_i) ),   10⁻² ≤ a ≤ 10².

- **What is reported:** a, its value per fold, a leave-one-fold-out (jackknife) standard error, and the excess at a = 1
  in standard deviations, for independent Gaussian errors with variance Σ_i 2 tr((Π_i (S_i + N_i))²).
- **What is applied:** max(1, a).
- **No estimate.** If no a up to 10² solves the equation, and the excess at a = 1 is below 3 standard deviations, a is
  left out and 1 is applied. The excess then comes from directions in which the emulator's covariance is small, such
  as a scale parameter's. If there are several solutions, a is the first one from 1 on the side of the excess.
- **All directions count alike,** also those of parameters about which the data say little. The emulator's errors along
  them hardly matter for the posterior, but they pull a towards their own value, mostly to 1 or below.
- **With noise shared between design points,** the run also reports what a becomes if only the GP and truncation parts
  are multiplied. That a_exact corresponds to the factor 1 + (a_exact − 1)(1 − q) on the likelihood's covariance, with
  q the noise term's share of it along the parameter directions.

## Priors

The parameters are independent, each with one of these priors:
- uniform on [minimum, maximum];
- normal, with mean and standard deviation;
- lognormal, with median and the standard deviation σ of ln θ.

Normal and lognormal priors are truncated to [minimum, maximum], if given, and normalized again. Emulated
parameters always need both bounds, and scale parameters need a positive range.

Prior draws, the optimizer's start and the Sobol sampling use the inverse distribution functions, so these work with
every prior.

## Sampling

emcee samples θ from prior × likelihood, with the moves in `inference.settings.moves`. The random state comes from the
run's seed.

**Start (`initialization: optimized`).** The search coordinates are the position in units of the prior width
for uniform priors, and (θ − mean) / sd or (ln θ − ln median) / σ for normal and lognormal ones.
1. `candidates` prior draws are scored by the log posterior.
2. From the best `starts` of those that are better than their nearest neighbours, a bounded L-BFGS-B search with central
   finite differences finds optima.
3. An optimum is *connected* to the best one if it lies within `window` nats of it, and the log posterior on the
   straight line between them never falls more than 3 nats below the lower of the two.
4. The walkers are drawn from Gaussian balls around the connected optima, and kept if they lie within `window` nats of
   the best. The ball's standard deviation is `initial_scale` prior widths, halved until enough walkers fit. If an
   optimum at prior bounds leaves too few inside the prior, the others are reflected at the bounds.

A `truth`, if given, is never used.

**Missed modes.** The optima within the window that are not connected to the best one are grouped into modes: two are of
one mode if the log posterior does not fall by more than 3 nats on the straight line between them. Around an optimum, BPK
takes the ellipsoid that the curvature of the log posterior gives, up to a Mahalanobis distance of √D. (Where the
curvature is small, a standard deviation of the ellipsoid is that of the prior.) The posterior probability in it comes
from the mean density at random points. The same calculation around samples drawn at random from the chain gives the
number of samples per probability, and with it the share of the samples that should lie near the optimum. The flag is
raised if that is at least 1 % of the samples (and 10 independent ones), but fewer than a third of them do.

**Stranded walkers.** A walker is stranded if at any step kept it lies more than ½ q nats below the others, with q the
1 − 10⁻¹² quantile of χ² with D degrees of freedom. The others are represented by the median log posterior of all
walkers at that step or, if that lies more than ¼ q below the best walker, by the best one. For a Gaussian posterior,
the log posterior falls χ²_D / 2 below its maximum.

Walkers of one ensemble are not independent chains, so BPK computes no Gelman–Rubin statistic. The other
[checks](sampling.md#checks) use the autocorrelation time and the acceptance.

## Posterior predictive

For random posterior draws θ_s:

| Level | Definition | Uncertainty it contains |
| --- | --- | --- |
| `emulator_mean` | model(θ_s) | the parameters' |
| `latent` | f_s ~ N(model(θ_s), C_model(θ_s)) | also the emulator's: the simulator's output |
| `replicate` | N(f_s, C_measurement) | also the measurement's: a new measurement |

## Validation

A random `validation.fraction` of the design points is held out, and the emulator, with all its scalings, is fitted on the
others. With a prediction (mean, C), a held-out value y_t and its own noise covariance E_t:

- **z-scores:** (y − mean) / √(C + E_t), per value. Observables are correlated, so these are not independent tests.
- **Kept components:** Σ (t − u)² / (v + noise), compared with χ² with (points × k) degrees of freedom and its 95 % range.
- **Truncation:** the held-out residuals' energy outside the kept components over tr(S_trunc) plus the
  noise expected there.
- **Error over measurement:** the mean of eᵀ C_measurement⁻¹ e / m, with e the emulator mean's error.

The thresholds of the warnings are heuristic and saved with the metrics. If you tune settings with these
results, the held-out points are no longer an independent test.

## Closure

**Mock data.** With θ* the truth and F* its scale factors: d = F* ∘ y* + a draw from N(0, C_measurement), with y* the
simulated values at that design point. The mock's likelihood adds the noise of y*, diag(F*) N* diag(F*), to the
covariance. With noise shared between design points and no held-out banks, the prediction is instead that of y*,
the noisy value, with the π term [above](#noise-shared-between-design-points).

**Calibration.** For each parameter, the share of the posterior samples below the truth, and jointly the share of samples
with a higher posterior density than the truth, are uniform on [0, 1] for calibrated posteriors. Kolmogorov–Smirnov
tests check this, with a significance level of 0.01 shared by all tests of the study (Bonferroni). Each mock is weighted by the
prior density of its emulated truth, because the design fills the prior box evenly. The tests and bands
use the effective number of mocks, (Σ w)² / Σ w².

**Linear check.** At the truth, with J the derivative of the model, Σ the mock's covariance and
A = (Jᵀ Σ⁻¹ J)⁻¹ Jᵀ Σ⁻¹, the estimate's error is A (e_model + e_measurement) to first order. This separates the
error of the emulator (and of the mock's own noise), with covariance A (Σ − C_measurement) Aᵀ, from the measurement
draw's. The average over the measurement draws is then exact. The bounds of the priors are ignored.

**Validation points.** One emulator predicts all points, so its errors are correlated between them. Between points p and q,
their covariance is

    diag(s) [ Σ_j W_jᵀ W_j c_j(p, q) + Φ(p) Φ(q)ᵀ + (S_trunc if p = q) ] diag(s),

with W_j the j-th row of W and c_j the posterior covariance of GP j (the Φ term only with noise shared between design
points). The factor the emulator needs is defined as above, but with all points in one vector and this matrix as S.
Its 95 % interval holds all a at which the observed value lies within 1.96 standard deviations of the expected one.

**Verdicts at validation points** take the same correlation into account. z = (posterior mean − truth) / sd has, in the
linear approximation with the prior included, a known correlation matrix R between the mocks. For each parameter:
- *bias:* the mean of z over the mocks, against its standard deviation √(wᵀ R w), with w the mocks' weights;
- *spread:* the mean of z², against its expectation 1 and variance 2 tr((diag(w) R)²), as a scaled χ².

Jointly, the vector of the mean errors, in units of the prior standard deviations, is tested against its covariance.

## Sensitivity

**Sobol indices.** The model is F(θ) ∘ mean(θ_e), the parameters are drawn from their priors, and the emulated ones only
within the range of the training design. S1 is the share of an output's variance caused by one parameter alone, ST the
share that includes its interactions. For a group of observables,

    S_group = Σ_l V_l S_l / Σ_l V_l,   V_l = Var(y_l) / σ_l²,

with σ_l the measurement standard error.

**Constraints.** For a set 𝒮 of observables, J_𝒮 and C_𝒮𝒮 are the rows and the block of the model's derivative and of
the likelihood's covariance that belong to it. If the truth were θ, the posterior covariance would be about

    ( J_𝒮(θ)ᵀ C_𝒮𝒮(θ)⁻¹ J_𝒮(θ) + P )⁻¹,   P = diag(1 / prior variances).

Its diagonal, the parameters' variances, is averaged over points θ drawn from the posterior, or from the prior before
there is one. This neglects how C depends on θ. It is accurate if these posteriors are nearly Gaussian and not cut off by
the limits of the priors.

## Approximations

- There is no term for the difference between simulator and nature.
- Measurement and emulator errors are independent.
- The noise of the simulations is Gaussian and known, including its correlation.
- The best-fit hyperparameters are taken as known, unless they are averaged.
- The GPs of the scores are independent, and the noise correlation between scores is neglected in their fits.
- The truncation covariance does not depend on θ.

## References

- M. C. Kennedy and A. O'Hagan, *Predicting the output from a complex computer code when fast approximations are
  available*, Biometrika 87, 1 (2000): the autoregressive model of the source runs.
- D. Higdon, J. Gattiker, B. Williams and M. Rightley, *Computer model calibration using high-dimensional output*,
  J. Am. Stat. Assoc. 103, 570 (2008): PCA and GPs in calibration.
- D. Eriksson and M. Jankowiak, *High-dimensional Bayesian optimization with sparse axis-aligned subspaces*,
  [arXiv:2103.00349](https://arxiv.org/abs/2103.00349): the `saas` prior.
- P. Perdikaris, M. Raissi, A. Damianou, N. D. Lawrence and G. E. Karniadakis, *Nonlinear information fusion algorithms
  for data-efficient multi-fidelity modelling*, Proc. R. Soc. A 473, 20160751 (2017): the nonlinear model.
- C. J. F. ter Braak, *A Markov chain Monte Carlo version of the genetic algorithm differential evolution*, Stat. Comput.
  16, 239 (2006), [doi:10.1007/s11222-006-8769-1](https://doi.org/10.1007/s11222-006-8769-1), and B. E. Nelson, E. B. Ford
  and M. J. Payne, *RUN DMC*, ApJS 210, 11 (2014), [arXiv:1311.5229](https://arxiv.org/abs/1311.5229): the
  differential-evolution move.
