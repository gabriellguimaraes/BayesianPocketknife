# Synthetic multifidelity example

The toy simulator of [`examples/synthetic`](../synthetic/README.md) is the *target* model, run at
only 12 design points, as an expensive model would be. A cheaper *source* model approximates it
with a bias that varies with the parameters, and is run at 60 points of its own. The analysis is at
the target model: the source runs only help emulate it (see
[Multifidelity emulation](../../README.md#multifidelity-emulation)). The run takes about 15 seconds.

| | |
| --- | --- |
| Parameters | `theta_1` ∈ [0, 1], `theta_2` ∈ [0, 2], uniform priors |
| Observables | `curve_00`…`curve_07` and `scalar_a`, as in `examples/synthetic` |
| Target model (`design.csv`, `simulations.csv`) | curve θ₁ exp(−θ₂ x) + 0.2 θ₂ x, scalar 100 (θ₁² + 0.3 θ₂); 12-point Latin hypercube (`t000`…`t011`) |
| Source model (`source_design.csv`, `source_simulations.csv`) | curve θ₁ exp(−0.8 θ₂ x) + 0.17 θ₂ x + 0.03, scalar 90 (θ₁² + 0.35 θ₂) + 4; its own 60-point Latin hypercube (`s000`…`s059`) |
| Truth | θ* = (0.35, 1.2), never part of either design |
| Measurement | the target model at θ* + noise with σ = 3% of the value + 0.01 |

Both models are deterministic. `generate.py --out DIR --nested` writes the example to `DIR`, with a
source design that contains the 12 target points (and 48 of its own). Every option that changes the
data needs `--out`, so the files here stay as they are.

```bash
python examples/synthetic_multifidelity/generate.py   # regenerate the files
bpk run examples/synthetic_multifidelity/config.yaml
```

## What to expect

**Emulator (k = 3).** The source's coefficient ρ is 1.13–1.15 per component. The source explains
98–99% of the target's variance (`rho` and `source share` in the summary), and the discrepancy GP
carries the rest. The toy is very smooth: the source GP's variance sits at its upper bound, as it
does for the target-only emulator of `examples/synthetic`.

**Cross-validation (4 folds).** The same folds are fitted with and without the source runs. With
them, every one of the 12 points is predicted better: the typical error ratio is 0.33 (RMS 0.16),
with a paired log-ratio z of −4.3. The cross-validated likelihood χ²/m is 1.17, against 2.34 for
the target runs alone. That 1.17 is still flagged: with 12 target runs the emulator error is
somewhat larger than its covariance says.

**Posterior.** θ₁ = 0.321 ± 0.015 and θ₂ = 1.282 ± 0.051. The truth lies on the 87% HPD contour.

**Nested.** With `--nested`, the 12 target points also have source runs:
- the typical error ratio is 0.35, z = −4.2, χ²/m 1.20;
- with `validation.source_counterparts: keep`, the error ratio is 0.34.

Keeping counterparts matters little here: 60 source runs leave little for the held-out point's
own source run to add.

**Fewer target runs.** Over 8 random target designs per size, with one 60-run source design, the
median relative RMSE (multifidelity against target alone) is:
- 0.054 against 0.26 with 8 target runs;
- 0.044 against 0.10 with 12;
- 0.041 against 0.045 with 24.

So the source helps most when target runs are fewest. With 8 runs both emulators are often
overconfident (rms z 1.5 and 1.3).

**Closure.** `bpk closure` with `closure: {folds: 4, inference: {nsteps: 3000, discard: 1000}}` takes
about half a minute with `--jobs 3`. Joint coverage at 50/68/90/95 %, averaged over measurement
draws, without inflation and with `emulator_inflation: cross_validated`:

| Mocks | Without | With | Factors applied |
| --- | --- | --- | --- |
| 12 held-out target runs | 0.40/0.57/0.80/0.87 | 0.61/0.78/0.95/0.98 | 4.9–15 |
| the same, `--nested` | | 0.61/0.78/0.95/0.98 | 8.8–16 |
| 12, held-out banks (`--replicates 20 --shared`) | 0.39/0.56/0.78/0.85 | 0.65/0.80/0.95/0.97 | 5.8–11 |
| 30 validation points (not part of the example) | 0.51/0.69/0.91/0.95 | 0.52/0.70/0.91/0.96 | 2.3 |

- The held-out target runs make the emulator look worse than it is: each fold's emulator has only 9
  of the 12 target runs, and without inflation the study comes out overconfident.
- The validation points test the emulator of the analysis itself. It is calibrated without
  inflation: they need a factor of 0.57 (95 % interval 0.39–1.15) on its covariance.
- The cross-validated factor, 2.3, is larger than that, and `bpk closure` flags it. With 12 target
  runs for two parameters it is a rough estimate, as `bpk validate` warns. The posteriors barely
  change, because the emulator error is a small part of the total here.

No coverage verdict is flagged: with 12 mocks only gross miscalibration would be. The table shows the
direction, not precise values.

**Common random numbers.** `generate.py --out DIR --replicates 20` writes both fidelities as 20
banks with common random numbers across each fidelity's runs (95% of the noise shared), noise
6/10 of the measurement sd, and a configuration with `design_correlated_standard_errors` and both
replicates files. `--shared` also gives the two fidelities the same random numbers. With
`--shared`:
- the run completes with no emulator warnings;
- the target factor's leave-one-out error is 0.069, the private share added for held-out runs;
- cross-validated χ²/m is 1.14, against 2.44 for the target runs alone (error ratio 0.40);
- the truth lies on the 81% HPD contour.

Over 10 noise realizations with 20 banks, the latent target predictions were calibrated whether or
not the fidelities share random numbers (full χ²/m 1.08 and 0.99).
