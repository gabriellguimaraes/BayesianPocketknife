# TRENTo Pb–Pb closure example (finite-statistics training data)

A seven-parameter closure test with a real (cheap) simulator: TRENTo 2.0 initial
conditions for Pb–Pb collisions. Its training outputs are event averages, so they carry
statistical noise. That noise is correlated between observables, and this example
exercises `training_noise: correlated_standard_errors`.

```bash
.venv/bin/bpk run examples/trento_pbpb/config.yaml      # about 1 min (OPENBLAS_NUM_THREADS=1)
```

## Model and data

**Parameters** (uniform priors). The Pb density is split into protons (Z = 82) and neutrons
(N = 126), each with its own Woods–Saxon profile:

| name | meaning | prior | truth |
| --- | --- | --- | --- |
| `R_p`, `a_p` | proton radius and diffuseness [fm] | [6.4, 6.9], [0.40, 0.55] | 6.68, 0.447 |
| `R_n`, `a_n` | neutron radius and diffuseness [fm] | [6.4, 7.2], [0.45, 0.70] | 6.69, 0.56 |
| `p` | reduced-thickness parameter | [−1, 1] | 0 |
| `w` | nucleon width [fm] | [0.4, 1.0] | 0.6 |
| `k` | fluctuation shape | [0.5, 2.0] | 1.2 |

Fixed: σ_NN = 7.0 fm², normalization 1, one constituent per nucleon, no minimum nucleon
distance, grid ±10 fm with 0.2 fm steps.

**Observables** (35). Each run's events are ordered by entropy and split into centrality
classes 0–10, …, 60–70%. In each class: the mean entropy ⟨S⟩ and the eccentricities
ε_n{2} = √⟨ε_n²⟩ for n = 2–5. These are the quantities TRENTo reports per event, and
nothing is measurable beyond them.

**Training data.** 200 design points (Latin hypercube, random-cd optimized), 10,000 events
each.

**Pseudodata.** A separate 200,000-event run at the truth point, which is not a design point,
plus an independent 3% Gaussian "measurement" error per observable. The measurement
covariance (`measurement_covariance.csv`, full mode) is that 3% plus the truth run's own
bootstrap covariance.

## Statistical uncertainty of the training data

`generate.py` estimates each run's uncertainty with a bootstrap over events (400
replicates). Every replicate recomputes the centrality edges. This matters for two reasons:

- **Edge fluctuations dominate ⟨S⟩.** The class edges are percentiles of the same finite
  sample. Per-class errors (std/√n, or the delta method for ε_n{2}) miss this. For ⟨S⟩
  the bootstrap error is 1.75× (0–10%) to 5× (60–70%) larger; for ε_n{2}, 1.0–1.4×.
- **Neighbouring classes are correlated.** They share an edge: the correlation reaches
  0.88 between neighbouring ⟨S⟩ classes. Within a class, ⟨S⟩ and ε_n are also correlated.

`simulation_correlation.csv` is the mean of the 200 per-point bootstrap correlation
matrices. Individual entries vary across the design: the largest per-point deviation from
the mean has a median of 0.32 over design points. Bootstrap noise alone (at most about 0.05
per entry with 400 replicates) would explain about 0.18 for the largest of 595 entries.
What the emulator uses, though, is the
noise projected onto each principal component. Compared with each point's own bootstrap
covariance, the shared matrix gives that within ±20% (5–95% range 0.80–1.33). Assuming
independence gives values down to 0.14× (leading component).

Relative standard errors range from 0.5% to 4%. The simulation standard error is typically
half the measurement uncertainty (median ratio 0.52), and the full measurement uncertainty
for ⟨S⟩ 60–70% (ratio 1.03). So the training noise is far from negligible.

## Emulator choice and validation

Holdout (160 training / 40 held-out runs), correlated noise model:

| k | RMS z | within 2 sd | component χ²/dof | truncation ratio | error vs measurement (part from target noise) |
| --- | --- | --- | --- | --- | --- |
| 4 | 1.06 | 0.940 | 1.10 | 1.02 | 0.598 (0.297) |
| 5 | 1.03 | 0.944 | 1.06 | 1.00 | 0.515 (0.297) |
| 6 | 1.03 | 0.943 | 1.14 | 0.95 | 0.442 (0.297) |
| 7 | 1.04 | 0.944 | 1.08 | 0.97 | 0.425 (0.297) |
| 8 | 1.04 | 0.944 | 1.08 | 0.97 | 0.424 (0.297) |

`pca_components: 7`. Beyond it the emulator error stops improving, and from component 7
on the training noise is about half of each component's variance.

With the same data and k = 7, the independent noise model fails the retained-component
check: χ²/dof = 1.32, outside the 95% band 0.84–1.17. The GPs are told the noise is
smaller than it is. The truncation ratio also drops to 0.71, because unsubtracted noise is
counted as truncation error.

## Results (seed 5021)

No sampler flags (64 walkers × 10,000 steps from an optimized start, DE moves; τ ≈ 31–37,
ESS ≈ 14,000–16,500).

| parameter | posterior mean ± sd | truth | posterior sd / prior sd |
| --- | --- | --- | --- |
| R_p | 6.65 ± 0.14 | 6.68 | 1.00 |
| a_p | 0.475 ± 0.043 | 0.447 | 1.01 |
| R_n | 6.83 ± 0.23 | 6.69 | 0.99 |
| a_n | 0.549 ± 0.028 | 0.56 | 0.38 |
| p | 0.022 ± 0.035 | 0 | 0.06 |
| w | 0.578 ± 0.023 | 0.6 | 0.13 |
| k | 1.38 ± 0.21 | 1.2 | 0.49 |

The truth lies on the 56% highest-posterior-density contour, which is consistent.

The radii R_p and R_n and the proton diffuseness are not constrained individually. These
observables see the combined nucleon density, and through it mainly the surface thickness
dominated by the neutrons. a_n is constrained in combination with R_p (+0.49 correlation),
a_p (−0.36) and the nucleon width w (+0.58), which smears the surface too. A neutron skin
is not resolvable from these observables alone.

The run warns that 1.5% of the posterior samples lie outside the emulator's training
bounds. Unconstrained parameters keep their posterior mass up to the prior edges. The Latin
hypercube's outermost points sit about 0.25% of each range inside them.

## Calibration (closure study)

One truth with one noise draw is a single check. `bpk closure` tests calibration over many truths:

```bash
OPENBLAS_NUM_THREADS=1 bpk closure examples/trento_pbpb/config.yaml --mocks 100 --jobs 20   # ~3.5 min
```

How it works:
- 100 held-out design points serve as mock truths.
- Each mock is emulated by a 5-fold emulator that never saw that point.
- Each mock is analysed with this configuration.
- Every parameter and the joint posterior are consistent with calibration, with no sampler
  flags:

| | R_p | a_p | R_n | a_n | p | w | k | joint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 68% coverage | 0.73 | 0.71 | 0.64 | 0.71 | 0.70 | 0.62 | 0.67 | 0.65 |
| 95% coverage | 0.97 | 0.96 | 0.96 | 0.92 | 0.97 | 0.93 | 0.95 | 0.92 |

With 100 mocks, calibrated posteriors give 0.59–0.77 at 68% and 0.90–0.99 at 95%.

BPK's default start and moves of the walkers come partly from this study. The earlier defaults
were stretch moves with walkers started from the prior. They were fine for the measured data, but
63 of the 100 mocks raised sampler flags:
- 60 had chains shorter than 50 autocorrelation times (τ ≈ 165);
- 22 had walkers stranded at a local optimum.

With the optimized start and DE moves, now the defaults: τ ≈ 42, and none raised flags.

The cross-validation check gives likelihood χ²/m = 1.00. The emulator error is as large as
the likelihood assumes.

## Regenerating the data

```bash
.venv/bin/python examples/trento_pbpb/generate.py --trento /path/to/trento   # ~2 min on 24 cores
```

This needs TRENTo 2.0 with split proton/neutron Woods–Saxon options (`--pb-proton-radius`,
…); the script checks the version and options. `generation.json` records:
- the binary's path, version and SHA-256;
- all options and seeds;
- the statistical-uncertainty summaries and timing.

Generation is seed-reproducible: 48 design points re-simulated in a second run matched to
every written digit. One TRENTo detail matters here. TRENTo caches the partonic cross
section in `$XDG_DATA_HOME/trento/cross_section.cache`, rounded to 7 digits. A run that
reads the rounded value generates different events than one that computes it. So the
script gives every TRENTo run an empty data directory, and TRENTo always computes the value.

## Limits

- One closure point with one noise realization is a single check, not calibration.
- Treating noise as known Gaussian errors with a shared correlation is an approximation:
  - the per-point bootstrap standard errors are themselves estimates (about 3.5% relative
    with 400 replicates);
  - correlations vary across the design (see above);
  - noise correlation between principal components is neglected.
- The pseudo-measurement uses a uniform 3% error; it is not modelled on any experiment.
