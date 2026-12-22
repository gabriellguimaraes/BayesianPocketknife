# Synthetic example with common random numbers

The toy simulator of [`examples/synthetic`](../synthetic/README.md), but with noisy training
data simulated with common random numbers (CRN): every design point uses the same random
numbers, so the training noise is correlated between design points, not only between
observables. It exercises `training_noise: design_correlated_standard_errors`
(see [the README](../../README.md#noise-correlated-between-design-points-common-random-numbers)).
It runs in about 15 seconds.

| | |
| --- | --- |
| Parameters | `theta_1` ∈ [0, 1], `theta_2` ∈ [0, 2], uniform priors |
| Observables | `curve_00`…`curve_07` and `scalar_a`, as in `examples/synthetic` |
| Design | 40-point seeded Latin hypercube (`d000`…`d039`) |
| Training noise | f_l(θ) + σ_l(θ) u_l(θ) · ξ, with ξ ~ N(0, I₆) drawn once for all design points; u_l(θ) a unit vector that turns smoothly with θ; σ_l = 0.6 × the measurement sd |
| `simulation_correlation.h5` | the exact noise factor σ_l(θᵢ) u_l(θᵢ) at every design point (rank 6) |
| Truth | θ* = (0.35, 1.2), never part of the design |
| Measurement | f(θ*) + noise with σ = 3% of the value + 0.01 (no simulation noise) |

On average, an observable's noise is correlated 0.80–0.98 between design points (median 0.96
over observables). Most of it is therefore a common offset that changes slowly across the
design.

```bash
python examples/synthetic_crn/generate.py                # regenerate the files
bpk run examples/synthetic_crn/config.yaml
bpk closure examples/synthetic_crn/config.yaml --jobs 4  # 40 mocks
```

## What to expect

**Emulator (k = 3).** The noise of the retained scores is correlated 0.74–0.94 between design
points (`noise correlation between points` in the summary). The emulator models the realized
output (version 0.9, decision 44). The factor's leave-one-out error is 0.004: the noise is
almost entirely shared, and the GPs learn no independent noise.

**Validation.** It compares the held-out simulations with predictions of their noisy values,
given the training values whose noise they share:
- RMS z = 1.12, with 93% of the values within 2 sd;
- component χ²/dof = 0.91, consistent;
- cross-validated likelihood χ²/m = 1.03.

**Posterior.** θ₁ = 0.369 ± 0.019 and θ₂ = 1.21 ± 0.06. The truth lies on the 45% joint
highest-posterior-density contour.

**Calibration** (measured with the treatment before version 0.9; not yet repeated). With the
same generator and 150 design points (`generate.py --out DIR --n-design 150`),
`bpk closure` with 100 mocks gives joint coverage 0.54 / 0.69 / 0.89 / 0.97 at 50 / 68 / 90 /
95%, consistent with calibration for both parameters and the joint posterior. With
`likelihood.emulator_uncertainty: false` the same study reports the joint posterior as
overconfident (95% coverage 0.84), as it should: the emulator's error matters here.

## Variations to try

- **Estimate the noise from replicates.** `python examples/synthetic_crn/generate.py --out DIR
  --replicates 120` writes the example as 120 banks, with 5% of the noise private to each design
  point, and a configuration using `inputs.simulation_replicates`. BPK then estimates the
  standard errors and the noise factor itself:
  - the factor's leave-one-out error is 0.060, the private share BPK adds for held-out runs; the
    GPs' learned independent share is 0.048;
  - validation RMS z is 1.05, component χ²/dof 1.08 (1.01 on average over 20 splits);
  - cross-validated χ²/m is 1.00.

  Over noise realizations the latent predictions' full χ²/m is 1.89 with 10 banks (BPK warns
  below 20), 1.01 with 20 and 0.88 with 120. Since the replicates are banks, `bpk closure` holds
  out banks (24 per mock, in 5 groups). Before version 0.9 that study gave joint coverage 0.35 /
  0.57 / 0.82 / 0.93, consistent with calibration; it has not been repeated.

- **Declare the noise independent.** Set `training_noise: independent_standard_errors` and
  remove `inputs.simulation_correlation`. Over noise realizations the emulator's latent
  predictions are then overconfident, with RMS z ≈ 2.4 against the true simulator, compared
  with ≈ 1.0 when the correlation is declared.

  Closure cannot detect this. Its mocks carry the same shared noise as the training data, so
  they look *better* than real data would. In the 150-point study it reports the joint
  posterior as underconfident (95% coverage 1.00).
- **More components.** `pca_components: 5` makes the truncation error negligible. With CRN the
  in-sample truncation estimate is optimistic (see the README's caveat), so prefer enough
  components.
