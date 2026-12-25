# Training noise

Simulators that average over finitely many events or samples produce outputs with
statistical noise. Interpolating that noise would understate the emulator's error and
overfit. `emulator.settings.training_noise` says what kind of noise the simulated values have:

| Setting | When | Inputs |
| --- | --- | --- |
| `deterministic` (default) | The simulator is exact | `value` |
| `independent_standard_errors` | Every value has noise of its own | `value`, `standard_error` |
| `correlated_standard_errors` | The observables of a design point come from the same simulated events | `value`, `standard_error`, and their correlation (`simulation_correlation`, CSV) |
| `design_correlated_standard_errors` | The design points were simulated with the same random numbers ([below](#common-random-numbers)) | `value` and replicates (`simulation_replicates`), or `value`, `standard_error` and a factor (`simulation_correlation`, HDF5) |

Noise is treated as known. In the first three settings it is independent between design points.
- **In the GPs.** At each design point the noise is projected onto every retained principal
  component, and that projected variance becomes the component's GP observation noise. The
  GPs therefore predict the noise-free simulator mean.
- **In the truncation covariance.** The expected noise contribution is subtracted.
- **In validation.** Predictions are compared with noisy held-out values, so each
  comparison adds the target's own noise variance.

Observables computed from the same simulated events are usually correlated. For example,
centrality classes defined by percentiles of one sample share edges with their neighbours.
Use `correlated_standard_errors` for such data. If the correlation is ignored, the noise on combined
directions is underestimated, and the validation reports retained-component errors that
are too large. The [TRENTo example](../examples/trento_pbpb/README.md) shows both settings.

The correlation can be given once for the whole design, or per design point when it varies
across the design (for example, when the relative size of the correlated observables
changes with the parameters). For the per-point form, add a `design_id` column to the
file and give the full matrix for every design point:

```text
design_id,observable_id_i,observable_id_j,correlation
d000,mult_0_5,mult_0_5,1.0
d000,mult_0_5,mult_5_10,0.31
...
```

With per-point matrices, each held-out point in the validation uses its own matrix.

## Common random numbers

A simulator can be run at every design point with the *same* random numbers (common random numbers,
CRN); a heavy-ion model, for example, can use the same nucleon configurations at each point. Its noise is
then correlated between design points: neighbouring points see nearly the same
fluctuations. Differences between design points are then much less noisy than the values
themselves. Use `training_noise: design_correlated_standard_errors`.

Give the noise as replicates (the simpler way) or as a factor. Either way, the shared noise is known, and
[the emulator takes it into account](#how-bpk-uses-it).

### The noise as a factor

The standard errors stay in the `simulations` table. The correlation goes in an HDF5 file
(`inputs.simulation_correlation`) with exactly three datasets:

| Dataset | Shape | Content |
| --- | --- | --- |
| `design_id` | (n,) strings | every design point, in any order |
| `observable_id` | (m,) strings | every observable, in any order |
| `factor` | (n, m, r) floats | the noise of value (i, l) is `factor[i, l] · ξ`, with ξ ~ N(0, I_r) shared by all values |

The correlation between values (i, l) and (j, q) is the cosine of `factor[i, l]` and
`factor[j, q]`. Only these directions are used; the size of the noise comes from
`standard_error`. The factor form scales to large designs: its size grows as n·m·r, while a
full correlation matrix would grow as (n·m)².

- **From banks or bootstrap replicates:** [give the replicates](#from-replicates-banks-or-bootstrap) instead;
  BPK builds the factor and the standard errors itself.
- **From a full correlation matrix** C of the n·m values (rows in design-major order):
  ```python
  eigval, eigvec = np.linalg.eigh(C)
  keep = eigval > 1e-12 * eigval.max()
  factor = (eigvec[:, keep] * np.sqrt(eigval[keep])).reshape(n, m, -1)
  ```
- **Writing the file** with h5py:
  ```python
  with h5py.File("simulation_correlation.h5", "w") as f:
      f.create_dataset("design_id", data=design_ids, dtype=h5py.string_dtype())
      f.create_dataset("observable_id", data=observable_ids, dtype=h5py.string_dtype())
      f.create_dataset("factor", data=factor)
  ```

### Independent runs in this format

If no two runs share a column of the factor (each column is nonzero for at most one design point),
the runs share no noise, and BPK treats them as `correlated_standard_errors` with one correlation
matrix per run: each run's noise is known GP observation noise, its expected contribution is
subtracted from the truncation covariance, and the latent prediction has no noise term.
`bpk validate` and the report say so. For one fidelity that mode is the simpler way to give the same
noise; the format matters when only one of two fidelities uses common random numbers.

Zeros must be exact: the test is on the columns, not on the correlations they give. The
eigenvectors of a block-diagonal correlation matrix can mix the runs; use one Cholesky factor per
run instead. The file has n·m columns, (n·m)² numbers: 30 MB for 60 runs of 32 observables, 20 GB
for 500 runs of 100.

### From replicates (banks or bootstrap)

Instead of a factor and standard errors, give replicates of every simulated value, and BPK
estimates both:

```yaml
inputs:
  simulation_replicates: simulation_replicates.h5   # instead of simulation_correlation
emulator:
  settings:
    training_noise: design_correlated_standard_errors
```

The `simulations` table then has no `standard_error` column. The HDF5 file has three datasets,
`design_id` (n), `observable_id` (m) and `replicates` (n, m, R), and a root attribute `kind`:

| `kind` | Replicates | Noise factor |
| --- | --- | --- |
| `banks` | R independent banks of events; bank b uses the same random numbers at every design point | (O_b − mean) / √(R(R − 1)): the covariance of the estimate from all R banks |
| `bootstrap` | R bootstrap replicates of the value, resampling the same events at every design point (a paired bootstrap) | (O_r − mean) / √(R − 1): the covariance of the value itself |

The value in the `simulations` table is the estimate you use: the mean over banks, or the estimate
from all events pooled. BPK warns if a value lies more than 4 standard errors from the mean of
its replicates, which usually means the files do not belong together. The standard errors are
the lengths of the factor rows.

```python
with h5py.File("simulation_replicates.h5", "w") as f:
    f.create_dataset("design_id", data=design_ids, dtype=h5py.string_dtype())
    f.create_dataset("observable_id", data=observable_ids, dtype=h5py.string_dtype())
    f.create_dataset("replicates", data=replicates)   # (n, m, R)
    f.attrs["kind"] = "bootstrap"
```

**How many replicates.** The noise factor is estimated from R − 1 deviations. On the synthetic
CRN example (40 design points, 5% of the noise not shared between design points), the latent
predictions' full χ²/m (the measure the likelihood uses; 1 = calibrated) was 1.9 with 10 banks
and 1.0–1.1 from 20 (RMS z 1.03 with 20, 0.99 with 120). A multifidelity toy with 20 banks per
fidelity agreed. **Use R ≥ 20**; BPK warns below it. The number does not grow with the design,
because the emulator never estimates the noise covariance between design points, only each
point's factor and its neighbours'. A paired bootstrap costs no extra simulation: resample the
simulated events, take the same resampled events at every design point, and recompute every observable in
each replicate, with everything that is estimated from the events (centrality boundaries, for example).

### How BPK uses it

- **The realized output.** CRN noise is a smooth function of the parameters: neighbouring design
  points see nearly the same fluctuation, and no number of design points can separate it from the
  simulator. So the emulator models the *realized output*, the simulator plus this realization of
  the shared noise, as one smooth function. PCA and the GPs are fitted to the noisy values as they
  are, and the truncation covariance is the training residuals' (nothing subtracted).
- **Noise not shared between runs.** Each component's GP learns a white-noise level for the part
  of the noise that is independent between design points (finite banks always leave some). The
  level is capped at the component's projected supplied noise, so it cannot absorb lack of fit,
  and is left out of predictions. The run summary reports it as a share of the supplied noise
  (`independent_noise_share` in the emulator metadata). A level that reaches its cap raises a
  warning: the values scatter as if their noise were not shared, so check the factor. On few
  points these maximum-likelihood levels run low (0.13 for a true 0.16), so they are only
  reported. With [averaged hyperparameters](averaging.md#with-common-random-numbers) the level is
  not learned but set to π times the supplied noise (π: see validation below).
- **The latent prediction** adds the realized noise at the point, Φ(θ) Φ(θ)ᵀ: the supplied factor
  averaged over the design points near θ, with Gaussian kernel weights whose length scales are
  chosen by leave-one-out (the summary reports them and the leave-one-out error). The emulator's
  uncertainty on absolute levels therefore stays about as large as the shared noise, which no
  number of design points averages away. Its dependence on the parameters, which CRN makes
  precise, is learned well. Joint covariances between points include Φ(θ) Φ(θ′)ᵀ, and sensitivity
  draws (`emulator_draws`) use one draw of the shared noise for all components and points.
- **Validation, cross-validation and closure.** A held-out run that shares the training random
  numbers is the emulated realized output plus its own noise not shared between runs. These
  checks compare it with the emulator mean and the covariance of that noise: π times the run's
  supplied noise covariance, where π, the share of a run's noise that its neighbours' noise does
  not predict, is the leave-one-out error of the factor interpolation (`private_noise_share`).
  On the CRN example (8 of 40 points held out, 20 splits) the held-out full χ²/m was 0.96–1.12
  with 5% or 30% private noise, against 1.22–1.68 with the GPs' learned share. For closure mocks
  the noise realization of the mock's design point is taken as fixed across the posterior. With
  `likelihood.emulator_uncertainty: false`, these checks keep only that noise term
  (`emulator.noise_covariance`). With per-bank values, closure instead uses
  [held-out banks](closure.md#held-out-banks), whose
  noise is independent of the training noise.
- **Keep the emulator uncertainty on.** The shared noise leaves an error in the latent emulator
  mean about as large as the noise itself (Φ Φᵀ), and the emulator uncertainty is what carries it
  into the likelihood. With it off, closure and cross-validation cannot show what is lost: their
  held-out targets share the training noise. BPK then measures the ignored error instead, with the
  fold emulators at the held-out points: its variance relative to the measurement variance per
  observable, and the χ²/m it would add at the true parameters. It reports these in a warning, the
  run summary and the closure summary (`ignored_shared_noise_error` in the cross-validation
  metrics and in `closure/ignored_shared_noise_error.json`).

### What to expect

- On the CRN toy example (noise correlated 0.80–0.98 between design points on average), the latent
  predictions are calibrated against the true noise-free simulator: RMS z 1.04 over 12 noise
  realizations (at most 1.33 for any observable), full χ²/m 1.09. Noisy held-out values: RMS z at
  most 1.05 for any observable. The same data declared as `independent_standard_errors` give RMS z
  ≈ 2.4–2.9: the posteriors would be overconfident.
- On a smoother toy with 12 to 120 design points, the full χ²/m was 0.9–1.15 at every size.

**Caveat: PCA truncation.** PCA chooses its components from the realized outputs, and the
truncation covariance is in-sample. The latent prediction's Φ Φᵀ covers the realized noise in the
discarded directions too, so its truncation part was calibrated on both toys. A held-out run that
shares the training random numbers gets only the truncation covariance there. With few design
points and no noise private to each run, that can be too small: full χ²/m 2.3 with 32 training
points on the smooth toy (1.0 with 96). Choose `pca_components` so that the truncation error is
small compared with the measurement errors.
