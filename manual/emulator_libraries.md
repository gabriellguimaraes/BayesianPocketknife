# Other emulators, and comparing them

## Emulator libraries

`emulator.backend` chooses the library that fits the emulator. Inputs, validation, likelihood,
closure and reports are the same for all.

| `backend` | What it is | Use it for |
| --- | --- | --- |
| `sklearn` (default) | BPK's PCA and GPs with scikit-learn; best fit or averaged | Everything |
| `gpy` | The same model fitted by [GPy](https://github.com/SheffieldML/GPy), best fit only | A cross-check of the fit |
| `surmise` | The BAND collaboration's [surmise](https://github.com/bandframework/surmise), with its own PCA, kernel and fit | An independent emulator |

The last two are installed separately: `pip install GPy` or `pip install surmise` (Python 3.11 or newer).

`gpy` takes the settings of `sklearn`. With few runs the two can settle on different, almost
equally good optima; that is the ambiguity [averaging](averaging.md) deals with.

`surmise` has settings of its own:

```yaml
emulator:
  backend: surmise
  settings:
    method: PCSK                     # required; or: PCGP
    training_noise: independent_standard_errors
    pca_components: auto             # or a number (PCSK only; PCGP always chooses itself)
    truncation_error: training_residual   # or: library
    ignore_training_noise: false     # PCGP with noisy runs: must be true
```

- **`PCSK`** (principal components with stochastic kriging) uses every run's standard errors,
  so it needs noisy runs. It uses the errors' sizes only: BPK warns if the runs also have
  noise correlations between observables, which its fit leaves out.
- **`PCGP`** (Higdon et al. 2008) has no input for noise. BPK refuses noisy runs unless
  `ignore_training_noise: true` says to leave their standard errors out. PCGP then fits one noise level per
  component, the same for all runs. That is the scatter of new runs, not an error of the emulator, so BPK
  leaves it out of the stated error.
- **`truncation_error`.** PCSK leaves the components it drops out of its error bars. BPK adds
  their covariance, estimated from the training residuals as for its own emulator.
  `library` gives surmise's own covariance unchanged (for PCGP, a variance per observable).
- **No covariance between points.** surmise gives none, so closure at validation points treats
  the emulator's errors at different points as independent, and its report says so. Bands on
  the Sobol' indices (`sensitivity.emulator_draws`) are not available.

Neither library supports noise shared between design points, multifidelity or averaging here.

## Comparing emulators

```bash
bpk compare-emulators config.yaml
```

This fits several emulators to the same runs and judges them at the same points, without any
inference. The points are the validation points if the configuration gives them
(`closure.truths: validation_points`), and otherwise the design points, predicted with the
same cross-validation folds for every emulator. (With `cross_validation_folds: null` the comparison takes 5 folds
of its own, or as many as there are points.) The result goes to
`<output_root>/<run.name>-emulators/<timestamp>/`: `summary.md`, `emulators.csv`,
`comparison.json` (with every emulator's full settings) and `figures/emulators.png`. Per
emulator it gives:
- **error**: the rms error, in units of each observable's spread over the design. The simulations' own noise is
  subtracted. If nothing is left the table says `below the noise`, with the size of the noise: these points
  cannot tell how good the emulator is. Errors well below the noise are uncertain too;
- **stated error**: the rms of the emulator's own error bars;
- **factor needed**: on its covariance, so that the errors along the parameter directions are as
  large as stated; above 1, posteriors come out overconfident. It is the factor of
  [the cross-validation](emulator.md#along-the-parameter-directions), also with `no estimate`;
- the time to fit, and to predict for one MCMC step.

Prefer a factor near 1, then the smaller error. A factor well below 1 means that the error bars are mostly wider than
needed. It does not show that they are wide enough for every parameter, because all directions count alike.

With source runs, the summary says how many of the points also have a source run on which the emulators
were trained. The errors there tend to be smaller than at new points.

By default it compares the configured emulator, scikit-learn's best fit, averaging with both
priors (and the configured `draws` and `steps`), GPy, and surmise's methods. With source runs, the
first three are fitted both with them (the linear model) and without. An emulator that is not
installed, does not support the data or fails is listed with the reason, and the others continue. To
choose them yourself:

```yaml
comparison:
  emulators:
    - {name: best fit}                                     # emulator.settings as configured
    - {name: 8 components, settings: {pca_components: 8}}  # with changes
    - {name: averaged, settings: {hyperparameters: averaged}}
    - {name: PCGP, backend: surmise, settings: {method: PCGP}}   # noisy runs: method: PCSK
```

`settings` changes the configured `emulator.settings`: the keys that are given replace theirs, also inside
`averaging`, while `multifidelity` is replaced as a whole. Without `backend`, an entry uses the configured one. With
another `backend`, only
`training_noise` carries over (between `sklearn` and `gpy` also `pca_components`,
`output_scaling`, `jitter` and `optimizer_restarts`), so an entry for `sklearn` or `gpy` needs its
own `pca_components` when surmise is configured. In the default list those entries take the
number of components surmise kept if it chooses the number itself. With another surmise
`method`, `pca_components` and `ignore_training_noise` do not carry over.

Choosing the emulator by its cross-validation on the design uses no measured values, so it does
not bias the posterior. If you choose by the validation points, those points no longer test
the chosen emulator independently.
