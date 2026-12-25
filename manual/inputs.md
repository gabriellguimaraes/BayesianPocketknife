# Input files

A configuration names its input files under `inputs`. The paths are relative to the configuration
file, and the files can have any name. Tables are joined by identifier, so their row order does not
matter: parameters follow the order of `parameters.yaml`, and observables that of `observables.csv`.

CSV files start with the column names, have commas between the columns and write numbers with a decimal
point. A text with a comma in it, such as a label, needs quotes: `"Yield, 0-5 %"`. CSV and YAML files must
be UTF-8 text.

`bpk validate config.yaml` checks all files and writes nothing.

## Needed in every analysis

| Key | Content |
| --- | --- |
| `parameters` | YAML: the parameters with their [priors](#priors). Every option of this file is in [`examples/master_parameters.yaml`](../examples/master_parameters.yaml) |
| `design` | CSV, one row per simulated parameter point: `design_id` and one column per emulated parameter (every parameter without `scales`) |
| `observables` | CSV, one row per observable: `observable_id`, `label`, `unit`, optionally `group`. Other columns are kept as metadata |
| `simulations` | CSV: `design_id`, `observable_id`, `value`, and with [noisy simulations](#with-noisy-simulations) `standard_error`. One row for every design point and observable |
| `measurements` | CSV: `observable_id`, `value`, and `standard_error` unless a covariance is given |

## Optional

| Key | Content |
| --- | --- |
| `measurement_covariance` | CSV: `observable_id_i`, `observable_id_j`, `covariance`, for every ordered pair including the diagonal. With `likelihood.measurement_covariance: full` only |
| `truth` | YAML: `schema_version: 1` and `parameters: {name: value}`, the true values of a test with simulated data |

## With noisy simulations

These files describe the statistical noise of the simulated values; [Training noise](training_noise.md)
says which one to use.

| Key | Content |
| --- | --- |
| `simulation_correlation` | With `training_noise: correlated_standard_errors`, a CSV: `observable_id_i`, `observable_id_j`, `correlation`, for every ordered pair. One matrix for all design points or, with a `design_id` column, one per design point. With `design_correlated_standard_errors`, an HDF5 file: the correlation between all design points and observables, [as a factor](training_noise.md#the-noise-as-a-factor) |
| `simulation_replicates` | With `design_correlated_standard_errors`, instead of the file above and of the `standard_error` column. HDF5: [replicates of every simulated value](training_noise.md#from-replicates-banks-or-bootstrap), from which BPK estimates both |
| `simulation_banks` | Optional, with `design_correlated_standard_errors`: per-bank values for [closure with held-out banks](closure.md#held-out-banks), when the noise comes from a factor or from bootstrap replicates. In the format of `simulation_replicates`, `kind: banks` |

## With validation points

For [`closure.truths: validation_points`](closure.md#validation-points): points simulated apart from the design.

| Key | Content |
| --- | --- |
| `validation_design` | CSV: the columns of `design`. Every point must lie inside the prior |
| `validation_simulations` | CSV: `design_id`, `observable_id`, `value`, for every point and observable. No `standard_error` |
| `validation_replicates` | HDF5: replicates of every value, in the format of `simulation_replicates` (`kind: banks` or `bootstrap`), from which each point's noise is estimated |

## With runs of a cheaper model

For [multifidelity emulation](multifidelity.md) (`emulator.settings.multifidelity`).

| Key | Content |
| --- | --- |
| `source_design` | CSV: the source model's runs, in the format of `design`. Their points are their own, and may include the design's |
| `source_simulations` | CSV: their values, in the format of `simulations` |
| `source_simulation_correlation` | Their noise, in the format of `simulation_correlation` |
| `source_simulation_replicates` | Their replicates, in the format of `simulation_replicates`, instead of the file above |

A parameter may be constant over the source runs, also at a value outside the prior (a source model
that does not have it). BPK then warns: only the design's runs tell its effect. An observable may be
constant over them too, with a warning.

## Priors

The parameters and their independent priors, one of each kind:

```yaml
schema_version: 1
parameters:
  - name: theta_1
    label: First parameter
    unit: ""
    prior: {distribution: uniform, minimum: 0, maximum: 1}
  - name: theta_2
    label: Second parameter
    unit: fm
    prior: {distribution: normal, mean: 0.4, sd: 0.15, minimum: 0, maximum: 1}
  - name: norm
    label: Overall normalization
    unit: ""
    prior: {distribution: lognormal, median: 1.0, sigma: 0.05}   # sigma: sd of ln(value)
    scales: [{group: multiplicity}]                              # a scale parameter, see below
```

- **Truncation.** `minimum` and `maximum` truncate a normal or lognormal prior, which is
  renormalized. A lognormal prior is always positive.
- **Emulated parameters** need both bounds, whatever the distribution, so that the emulator is
  never asked for values far outside a finite range. Ideally the design covers that range.
- **Scale parameters** may be left unbounded, but their prior must be positive: a lognormal
  prior, or a uniform or normal one with `minimum > 0`. A lognormal prior suits a
  normalization known to a few percent.

## Scale parameters

Some parameters do not need to be simulated, because their effect on the observables is
known exactly. Examples:
- an overall normalization of a yield;
- a luminosity or cross-section uncertainty;
- a conversion factor that enters some observables squared.

Declare such a parameter with a `scales` list. Each entry selects observables, either by `group`
(from the `observables` file) or as a list of `observables`, and gives their `power` (default 1):

```yaml
schema_version: 1
parameters:
  - name: norm
    label: Overall normalization
    unit: ""
    prior: {distribution: lognormal, median: 1.0, sigma: 0.05}
    scales:
      - group: multiplicity          # every observable in this group: norm ** 1
      - observables: [ratio_a]       # these observables: norm ** 2
        power: 2
```

- **Sampling.** A scale parameter is sampled with the other parameters, but it is not an
  emulator input. The design contains only the emulated parameters, so one design serves
  any value of the scale parameters.
- **The model.** The prediction for each observable is the emulator's output times the product of
  the scale parameters, each to its power. The emulator covariance is scaled by the same factors.
- **What is not scaled.** The measurement covariance stays unchanged. The checks of the design's
  coverage and of extrapolation consider only the emulated parameters.
- **Rules.** Each observable gets at most one power per scale parameter. Several scale parameters
  may act on the same observable; their factors multiply.

## What is refused

BPK stops with a message that names the file, key or identifier if it finds:
- duplicate or unknown identifiers;
- missing or non-finite values, and incomplete tables;
- invalid priors, for example a normal prior on an emulated parameter without `minimum` and
  `maximum`;
- constant observables or parameters (over the source runs they only warn);
- repeated design points (combine replicated runs into one value and its standard error);
- columns it would not use, such as `standard_error` while `training_noise` is
  `deterministic`. Uncertainties are never dropped silently;
- covariances that are asymmetric or not positive definite, and correlation matrices that are not
  symmetric, unit-diagonal and positive semidefinite.
