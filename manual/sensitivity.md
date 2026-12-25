# Sensitivity analysis

Three questions, answered at the end of every `bpk run` (`sensitivity.enabled`) and by
`bpk sensitivity`:
1. [Which parameters drive each observable?](#which-parameters-drive-each-observable)
2. [Which observables constrain which parameters?](#which-observables-constrain-which-parameters)
3. [How does each observable respond to each parameter?](#how-does-each-observable-respond-to-each-parameter)

## Which parameters drive each observable?

Sobol indices answer this:
- **What they measure.** For each parameter, the share of an observable's variance over the
  prior that it causes:
  - alone: the first-order index S1;
  - including its interactions with other parameters: the total index ST.
- **How they're computed.** [SALib](https://salib.readthedocs.io) samples the parameters
  (Sobol' sequences) and computes the indices with bootstrap confidence intervals.
  - The model is the emulator mean times the scale factors.
  - Parameters are drawn from their priors. Emulated parameters are restricted to the
    emulator's training bounds (the prior truncated there; with multifidelity, the target
    runs' range); the prior probability removed is reported.
- **What's reported:**
  - indices for each observable and each principal component;
  - for each observable group and for `all`: the observables' indices, weighted by their
    variance in units of the measurement standard deviation;
  - `observables.csv`, which gives each observable's prior spread over its measurement sd
    (how strongly it responds at all) and its emulator-variance share.
- **Emulator uncertainty.** With `emulator_draws: 20`, the indices are recomputed on joint
  draws of the emulator's GP functions, giving emulator-uncertainty bands about the index. This costs about
  10 s per 20 draws at 2,000 points on TRENTo.
- **How many samples.** The default of 4096 (`samples`) makes the indices' own error small. With fewer
  than 32 the confidence intervals are too narrow, so BPK refuses that.

## Which observables constrain which parameters?

`sensitivity.constraints` chooses how this is computed:
- **`fast` (default).**
  - **How.** At each of 200 posterior draws (`constraint_points`), a linearized Gaussian
    (Fisher-information) approximation gives the posterior for data from there. The variances of the
    parameters are averaged over the draws. It uses the full likelihood covariance, including
    correlations between groups.
  - **What it reports per observable group:**
    - the sd of each parameter with the group *alone*, over the prior sd (small: the group
      constrains it);
    - the sd *without* the group, over the sd with all observables (well above 1: the
      constraint depends on that group).
  - **Accuracy.** The summary compares the linearized sd with the MCMC posterior sd. Values
    near 1 mean the approximation holds.
- **`exact`.** Reruns the inference once per left-out group; `both` runs both methods. The
  reruns always start from optimized walker positions, because leaving observables out moves
  and widens the posterior. If a rerun fails the [sampler checks](sampling.md#checks), BPK warns, and
  the tables and the figure mark the group with (!).
- **Per observable.** With `by_observable: true` (default), each observable is also analysed
  on its own in the linearized method.

## How does each observable respond to each parameter?

The derivatives behind the constraints, in measurement sd per prior sd of the parameter, averaged over
the same points. They are signed, so they show the direction, and given per observable, so they show
*where* along the observables (centrality bins, for instance) each parameter acts.

## Why both kinds of answer matter

A parameter can matter little for the observables' variance and still be constrained by them. On the
[TRENTo example](../examples/trento_pbpb/README.md):
- **Sobol indices:** over the prior, the variance of every group is dominated by `p` and
  `w`. The neutron diffuseness `a_n` has a total index of only 0.03.
- **Constraints:** once the data pin down `p` and `w`, `a_n` is still constrained to 0.38 of
  its prior width. No group does that alone: the best, `eps3`, leaves 0.72. But without `mean_S`, which
  alone leaves 0.94, its sd grows 1.7×.
- **Agreement:** here the ratios without a group agree between the two methods to within 10 %.

## Commands and files

```bash
bpk sensitivity config.yaml                    # before any data: emulator fitted on all design
                                               # points, constraints averaged over the prior
bpk sensitivity --run <run directory>          # a completed run's emulator and posterior
bpk sensitivity --run <run directory> --exact  # plus the leave-one-group-out MCMC reruns
```

The files are in `sensitivity/` ([Outputs](outputs.md#sensitivity)), and the figures in `figures/`:
- by observable group: `sensitivity_sobol.png` (total and first-order indices) and
  `sensitivity_constraints.png`;
- by observable, in panels per group: `sensitivity_sobol_observables.png` (indices along
  the observables, with bootstrap bands), `sensitivity_constraints_observables.png` and
  `sensitivity_derivatives.png` (the responses).

Observables without a `group` count as their own group. `all` stands for all the observables, so no group
of some of them can have that name.

- **In `bpk run` the stage is best effort.** If it fails, the run still completes with a
  warning, and `bpk sensitivity --run` can retry it.
- **`--run` checks the run first.** It refuses a run that failed before its posterior was
  valid, for example on sampler checks, or that lacks posterior samples.
- **Only use `--run` on run directories you trust.** It loads the run's emulator with joblib
  (pickle), which can execute code.
