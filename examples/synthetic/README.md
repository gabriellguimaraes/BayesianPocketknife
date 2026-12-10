# Synthetic closure example

A deterministic toy "simulator" with two parameters and nine observables, small enough to run
on a laptop in about 10 seconds.

| | |
| --- | --- |
| Parameters | `theta_1` ∈ [0, 1], `theta_2` ∈ [0, 2], uniform priors |
| Observables | `curve_00`…`curve_07` = θ₁·exp(−θ₂x) + 0.2·θ₂·x at x = 0, 0.25, …, 1.75 (group `curve`); `scalar_a` = 100·(θ₁² + 0.3·θ₂) (group `scalar`, different scale) |
| Design | 50-point seeded Latin hypercube over the prior box (`d000`…`d049`) |
| Truth | θ* = (0.35, 1.2), evaluated separately and never part of the design |
| Measurement (diagonal) | f(θ*) + noise, with σ = 3% of the value + 0.01 → `measurements.csv` |
| Measurement (full) | Noise drawn from diag(σ²) + a fully correlated 2% normalization term → `measurements_full.csv`, `measurement_covariance.csv` |

All files come from `generate.py`, which uses fixed seeds; a test checks that it reproduces
the checked-in files exactly.

```bash
python examples/synthetic/generate.py              # regenerate the files
bpk run examples/synthetic/config.yaml             # diagonal measurement covariance
bpk run examples/synthetic/config_full_covariance.yaml
```

## What to expect

**Emulator (k = 3 PCA components).**
- The retained components carry 99.8% of the standardized variance. The truncation error is
  comparable to the measurement errors for `curve_00` and `scalar_a`, so the truncation
  covariance genuinely matters here.
- On the 10 held-out runs:
  - The total predictive uncertainty is well calibrated (RMS z ≈ 1.0).
  - The held-out truncation error matches the training-residual estimate (ratio ≈ 1.05).
  - The component GP variances are conservative (χ²/dof ≈ 0.11). This is reported as a
    note.

**Diagonal example.** The posterior is θ₁ = 0.321 ± 0.014, θ₂ = 1.28 ± 0.05. The truth lies
on the 89% joint highest-posterior-density contour (consistent), even though the marginal
95% interval of θ₁ just misses it (truth percentile 0.977).

This comes from the noise realization, not from the emulator. The posterior computed on a
grid with the true simulator (no emulator) is θ₁ = 0.324 ± 0.014, θ₂ = 1.27 ± 0.04. It puts
the truth at Mahalanobis² ≈ 4.0 (about the 86% contour). The emulator posterior is about 20%
wider in θ₂, reflecting its own uncertainty. With noise-free data, the exact posterior is
centred on the truth. `tests/test_pipeline.py` checks these comparisons.

**Full-covariance example.** This uses a different noise draw. The posterior is
θ₁ = 0.350 ± 0.016, θ₂ = 1.21 ± 0.06, with the truth near the centre (2% HPD contour).

These are single closure checks with one noise realization each. They are not a calibration
study.

## Variations to try

- `pca_components: 4` or `5` makes the emulator error negligible: the posterior then matches
  the exact one.
- `likelihood.emulator_uncertainty: false` ignores emulator error. The run warns about it.
- Fewer `nsteps` trigger the sampler diagnostic flags.
