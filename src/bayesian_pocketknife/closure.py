"""Closure (calibration) study: are the posteriors of a configuration calibrated?

Held-out design points serve as mock truths, so no simulator is needed:

1. The design points are split into ``closure.folds`` folds (seeded permutation).  Each fold
   gets an emulator fitted on the other folds, so a mock's truth is never in its emulator's
   training set.
2. Each mock takes one design point inside the prior: its emulated parameters are the truth;
   scale parameters (if any) get a truth drawn from their prior and multiply the outputs.
   The mock data are the simulated outputs plus a draw from the measurement covariance.
   Noisy training data carry their own simulation noise N_i, so the mock's likelihood uses
   C_meas + F N_i F (otherwise the posteriors would be too narrow for the scatter).
   With noise correlated between design points (common random numbers) and per-bank values,
   each mock instead holds out a group of banks (``closure.held_out_banks``, see
   :class:`BankHoldout`): its emulator is fitted without them, and its data are their mean, whose
   noise is independent of the training noise, as real data's is.
3. Every mock is analysed with the configuration's likelihood, priors and sampler
   (``closure.inference`` overrides the sampler settings).
4. Calibration: for each parameter the quantile of the truth in its marginal posterior, and
   for the joint posterior the highest-posterior-density level of the truth, should be
   uniform on [0, 1] over the mocks.  Reported as coverage at fixed levels (with binomial
   bands), rank histograms, uniformity tests and the mean standardized bias.

Each mock has its own seeds, derived from ``run.seed``; results do not depend on ``--jobs``.
"""

from __future__ import annotations

import logging
import time
import traceback
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from .config import Config, EmceeSettings, load_config
from .data import MIN_REPLICATES_PER_DESIGN_POINT, Dataset, TrainingData, load_dataset
from .emulator import (
    PCAGPEmulator,
    check_pca_components,
    ignored_noise_error,
    ignored_noise_message,
    output_scale_for,
)
from .errors import CalibrationCheckError, ConfigError, PocketknifeWarning
from .inference import OptimizedStart, minimum_walkers, run_emcee, truth_credible_level
from .likelihood import Problem
from .priors import Prior
from .runner import (
    RunRecord,
    _archive_inputs,
    _now,
    _stage,
    _write_json,
    create_run_directory,
    derive_seeds,
    logger,
    preflight,
)
from .validation import applied_emulator_inflation, check_cross_validation_feasible, cross_validated_inflation

#: Credible levels at which coverage is reported.
LEVELS = (0.5, 0.68, 0.9, 0.95)
#: Family-wise significance of the uniformity tests (Bonferroni over parameters + joint).
UNIFORMITY_ALPHA = 0.01
#: KS p-value below which the design is taken to be unevenly spread (the prior weights assume it is even).
DESIGN_EVENNESS_P_MIN = 1e-3
DEFAULT_MOCKS = 100
#: Measurement draws per mock over which the linear check averages the joint coverage (decision 40).
LINEAR_DRAWS = 2000
#: Finite-difference step of the linear check's Jacobian, as a fraction of each prior's central 95 % width.
LINEAR_STEP = 1e-4


@dataclass(eq=False)
class ClosureRecord(RunRecord):
    """Everything produced by one closure study; returned by :func:`run_closure`."""

    n_mocks: int = 0
    ignored_noise: dict[str, Any] | None = None
    bank_holdout: BankHoldout | None = None
    bank_info: dict[str, Any] | None = None
    jobs: int = 1
    inference_settings: EmceeSettings | None = None
    folds: pd.DataFrame | None = None
    mocks: pd.DataFrame | None = None
    calibration: dict[str, Any] | None = None
    inflation: dict[str, Any] | None = None


# --------------------------------------------------------------------------- planning


def _inside_prior(dataset: Dataset) -> np.ndarray:
    lower, upper = dataset.design_prior_lower, dataset.design_prior_upper
    return np.all((dataset.design >= lower) & (dataset.design <= upper), axis=1)


def plan_folds(dataset: Dataset, n_mocks: int, folds: int, seed: int) -> pd.DataFrame:
    """Fold of every design point and the mock order: one row per design point.

    A seeded permutation of the (canonically sorted) design points assigns folds round-robin;
    the first ``n_mocks`` points inside the prior, in permutation order, become mocks, so the
    mocks are spread evenly over the folds.
    """
    order = np.random.default_rng([seed, 0]).permutation(dataset.n_design)
    fold = np.empty(dataset.n_design, dtype=int)
    fold[order] = np.arange(dataset.n_design) % folds
    inside = _inside_prior(dataset)
    candidates = [row for row in order if inside[row]]
    mock_index = np.full(dataset.n_design, -1)
    for j, row in enumerate(candidates[:n_mocks]):
        mock_index[row] = j
    return pd.DataFrame({
        "design_id": dataset.design_ids,
        "fold": fold,
        "inside_prior": inside,
        "mock": mock_index,
    })


@dataclass(frozen=True)
class BankHoldout:
    """Closure mocks from held-out banks (noise correlated between design points; decision 38).

    The B banks are split into groups of ``size`` (seeded permutation; leftover banks are never held
    out).  A mock holding out group G at design point i:

    * is emulated by an emulator fitted without i's fold, on the leave-group-out values
      (B value - sum_{b in G} O_b) / (B - g) (the mean of the other banks when the value is the bank
      mean), whose noise factor is re-estimated from the other banks when the noise came from the
      banks, (O_b - their mean) / sqrt((B - g)(B - g - 1)), and is otherwise the supplied factor
      times sqrt(B / (B - g));
    * has the simulated data mean_{b in G} O_b(i), whose noise is independent of the training noise,
      with covariance (B - g) / g F_i F_i^T from that leave-group-out factor (the targets' own banks
      never enter it).

    The likelihood then compares data and the latent emulator as for independent noise.
    """

    groups: tuple[tuple[int, ...], ...]
    n_banks: int

    @classmethod
    def plan(cls, n_banks: int, size: int, seed: int) -> BankHoldout:
        order = np.random.default_rng([seed, 3]).permutation(n_banks)
        return cls(tuple(tuple(sorted(int(b) for b in order[k * size:(k + 1) * size]))
                         for k in range(n_banks // size)), n_banks)

    @property
    def size(self) -> int:
        return len(self.groups[0])

    def _others(self, group: int) -> list[int]:
        held = set(self.groups[group])
        return [b for b in range(self.n_banks) if b not in held]

    def noise_factor(self, dataset: Dataset, group: int, rows=slice(None)) -> np.ndarray:
        """Noise factor of the leave-group-out values at ``rows``, (n, m, r), output units."""
        B, g = self.n_banks, self.size
        if dataset.noise_from_banks:
            rest = np.asarray(dataset.bank_values.replicates[rows])[..., self._others(group)]
            return (rest - rest.mean(axis=-1, keepdims=True)) / np.sqrt((B - g) * (B - g - 1))
        return np.asarray(dataset.simulation_noise_factor[rows]) * np.sqrt(B / (B - g))

    def training(self, dataset: Dataset, group: int, design_ids: list[str]) -> TrainingData:
        """Training data of the emulator for ``group``, restricted to ``design_ids``."""
        B, g = self.n_banks, self.size
        held = list(self.groups[group])
        values = (B * dataset.simulations - dataset.bank_values.replicates[:, :, held].sum(axis=2)) / (B - g)
        factor = self.noise_factor(dataset, group)
        data = replace(dataset.training_data(), outputs=values, output_se=np.sqrt((factor**2).sum(axis=2)),
                       output_noise_factor=factor)
        return data.subset(design_ids)

    def target(self, dataset: Dataset, group: int, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Simulated data of a mock at design point ``row`` and their noise covariance, (m,) and (m, m)."""
        B, g = self.n_banks, self.size
        value = dataset.bank_values.replicates[row][:, list(self.groups[group])].mean(axis=1)
        F = self.noise_factor(dataset, group, slice(row, row + 1))[0]
        return value, (B - g) / g * (F @ F.T)


#: Automatic closure.held_out_banks: at least this many bank groups (independent noise realizations).
MIN_BANK_GROUPS = 5
#: Warn when the mocks' simulation noise exceeds this many times the measurement variance (median).
MOCK_NOISE_RATIO_MAX = 3.0


def resolve_held_out_banks(config: Config, dataset: Dataset) -> int:
    """Banks held out per mock (closure.held_out_banks).

    Automatic (unset) with per-bank values: B / G banks for G = round(1 / r) groups, at least
    ``MIN_BANK_GROUPS`` and at most B, where r is the median of the analysis's simulation variance over
    the measurement variance.  Holding out B / G banks gives the mocks G r times the measurement
    variance as simulation noise, about the measurement variance, while G independent noise
    realizations keep the mocks from all sharing one (decision 38).  0 without per-bank values.
    """
    size = config.closure.held_out_banks
    banks = dataset.bank_values
    if size == 0 or (size is None and banks is None):
        return 0
    if banks is None:
        raise ConfigError(
            f"closure.held_out_banks = {size} needs per-bank values: inputs.simulation_replicates with kind "
            "'banks', or inputs.simulation_banks"
        )
    n_banks = banks.replicates.shape[2]
    needed = 2 if dataset.noise_from_banks else 1
    if size is None:
        ratio = float(np.median(np.asarray(dataset.simulation_se) ** 2 / np.diag(np.asarray(dataset.measurement_cov))))
        groups = n_banks if ratio <= 0 else int(np.clip(round(1 / ratio), min(MIN_BANK_GROUPS, n_banks), n_banks))
        size = min(n_banks // groups, n_banks - needed)
        if size < 1:
            warnings.warn(f"closure: {n_banks} banks are too few to hold any out; mocks use the design points' values",
                          PocketknifeWarning, stacklevel=2)
            return 0
        return size
    if n_banks - size < needed:
        raise ConfigError(
            f"closure.held_out_banks = {size} leaves {n_banks - size} of {n_banks} banks for the emulators; "
            f"at least {needed} are needed"
            + (" (their noise is estimated from the remaining banks)" if dataset.noise_from_banks else "")
        )
    return size


def closure_preflight(config: Config, dataset: Dataset, mocks: int | None) -> tuple[int, EmceeSettings]:
    """Check that the study is feasible; returns the number of mocks and the mock sampler settings."""
    settings = config.closure_inference_settings()
    folds = config.closure.folds
    if folds > dataset.n_design:
        raise ConfigError(f"closure.folds = {folds} exceeds the {dataset.n_design} design points")
    largest_fold = -(-dataset.n_design // folds)
    check_pca_components(config.emulator.settings.pca_components, dataset.n_design - largest_fold,
                         dataset.n_observable)
    if config.likelihood.emulator_inflation == "cross_validated":
        try:
            check_cross_validation_feasible(dataset.n_design - largest_fold, dataset.n_observable,
                                            config.validation.cross_validation_folds,
                                            config.emulator.settings.pca_components)
        except ConfigError as error:
            raise ConfigError(
                "likelihood.emulator_inflation is 'cross_validated': each mock emulator estimates its factor by "
                f"cross-validating its {dataset.n_design - largest_fold} training points, but {error}"
            ) from None
    available = int(_inside_prior(dataset).sum())
    if available == 0:
        raise ConfigError("no design point lies inside the prior support; there are no mock truths")
    requested = mocks if mocks is not None else config.closure.mocks
    n_mocks = min(DEFAULT_MOCKS, available) if requested is None else int(requested)
    if n_mocks < 1:
        raise ConfigError("the number of mocks must be positive")
    if n_mocks > available:
        raise ConfigError(
            f"{n_mocks} mocks requested but only {available} design points lie inside the prior support"
        )
    move_types = [m.type for m in settings.moves]
    needed = minimum_walkers(dataset.n_parameter, move_types)
    if settings.nwalkers < needed:
        raise ConfigError(
            f"the mock analyses use nwalkers = {settings.nwalkers} (inference.settings with closure.inference); "
            f"at least {needed} are needed"
        )
    return n_mocks, settings


# --------------------------------------------------------------------------- one mock


def _target_noise_cov(dataset: Dataset, row: int) -> np.ndarray:
    """Covariance of the simulation noise of design point ``row`` (zero if deterministic)."""
    m = dataset.n_observable
    if dataset.simulation_se is None:
        return np.zeros((m, m))
    se = dataset.simulation_se[row]
    corr = dataset.simulation_corr
    if corr is None:
        return np.diag(se**2)
    corr = corr[row] if corr.ndim == 3 else corr
    return se[:, None] * corr * se[None, :]


class NoisyTarget:
    """An emulator predicting the simulated (noisy) values of one design point's random numbers.

    With training noise correlated between design points, a mock built from design point i carries
    i's noise, which is correlated with the noise of the emulator's training values.  At every
    parameter point this predicts the simulated values *with that noise realization*, given the noisy
    training values (``PCAGPEmulator.predict`` with i's noise factor).  The noise is taken as fixed
    while the parameters move away from the design point, which holds while the posterior is narrow
    compared with how fast the noise changes across the design.
    """

    def __init__(self, emulator, noise_factor: np.ndarray) -> None:
        self.emulator = emulator
        self.noise_factor = np.asarray(noise_factor, dtype=float)

    def check_compatible(self, parameter_names, observable_ids) -> None:
        self.emulator.check_compatible(parameter_names, observable_ids)

    def predict(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        factor = np.broadcast_to(self.noise_factor, (len(points),) + self.noise_factor.shape)
        return self.emulator.predict(points, noise_factor=factor)


def mock_problem(
    dataset: Dataset,
    emulator,
    row: int,
    rng: np.random.Generator,
    emulator_uncertainty: bool = True,
    target: tuple[np.ndarray, np.ndarray] | None = None,
    emulator_inflation: float = 1.0,
) -> tuple[Problem, np.ndarray]:
    """The analysis of one mock, and its truth (all parameters, in parameters.yaml order).

    ``target``: the mock's simulated data and their noise covariance, when they do not come from the
    design point's values (held-out banks, :meth:`BankHoldout.target`); their noise is independent
    of the emulator's training noise.  ``emulator_inflation`` multiplies the emulator covariance in
    the mock's likelihood (decision 40).
    """
    prior = Prior.from_parameters(dataset.parameters)
    truth = np.empty(dataset.n_parameter)
    truth[dataset.emulated_index] = dataset.design[row]
    factors = np.ones(dataset.n_observable)
    for j, parameter in enumerate(dataset.parameters):
        if parameter.is_scale:
            truth[j] = float(parameter.prior.ppf(rng.uniform()))  # a prior draw
            factors *= truth[j] ** dataset.scale_powers[parameter.name]
    measurement_cov = np.asarray(dataset.measurement_cov)
    noise = rng.standard_normal(dataset.n_observable)
    simulated = dataset.simulations[row] if target is None else target[0]
    data = factors * simulated + np.linalg.cholesky(measurement_cov) @ noise
    if target is not None:
        cov = measurement_cov + factors[:, None] * target[1] * factors[None, :]
    elif dataset.simulation_noise_factor is None:
        cov = measurement_cov + factors[:, None] * _target_noise_cov(dataset, row) * factors[None, :]
    else:
        # The target's noise is correlated with the training noise: the emulator predicts the noisy
        # values, and its covariance includes their noise.  With the emulator uncertainty off, only
        # the noise-driven part of that covariance is kept, evaluated at the mock's design point.
        factor = dataset.simulation_noise_factor[row : row + 1]
        if emulator_uncertainty:
            cov = measurement_cov
        else:
            noise = emulator.noise_covariance(dataset.design[row : row + 1], factor)[0]
            cov = measurement_cov + factors[:, None] * noise * factors[None, :]
        emulator = NoisyTarget(emulator, factor[0])
    problem = Problem(prior, emulator, data, cov, emulator_uncertainty=emulator_uncertainty,
                      observable_ids=dataset.observable_ids, scale_powers=dataset.scale_powers,
                      emulator_inflation=emulator_inflation)
    return problem, truth


def _fit_emulator(settings, seed: int, training: TrainingData, output_scale, inflation: dict | None = None):
    """Fit one closure emulator; returns it, its cross-validated inflation factor (with ``inflation``,
    the arguments of :func:`cross_validated_inflation` other than the training data and settings;
    else None) and the warnings raised, as (message, category).

    The warnings are returned rather than raised because the fit may run in a worker process, where
    the parent's stage would not record them; the caller re-raises them (:func:`_fit_emulators`).
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        emulator = PCAGPEmulator(settings, seed=seed).fit(training, output_scale)
        factor = None if inflation is None else cross_validated_inflation(training, settings, **inflation)
    return emulator, factor, [(str(w.message), w.category) for w in caught]


def _fit_emulators(fits: list, jobs: int) -> list[tuple[PCAGPEmulator, float | None]]:
    """Fit the closure emulators (and their nested cross-validations), in parallel with ``jobs`` > 1;
    returns (emulator, inflation factor or None) per fit.  Their warnings are raised here, once per
    distinct message, so that the calling stage records them whichever process fitted them."""
    if jobs == 1 or len(fits) == 1:
        results = [_fit_emulator(*job) for job in fits]
    else:
        results = Parallel(n_jobs=min(jobs, len(fits)), backend="loky")(delayed(_fit_emulator)(*job) for job in fits)
    seen = set()
    for _, _, caught in results:
        for message, category in caught:
            if (message, category) not in seen:
                seen.add((message, category))
                warnings.warn(message, category, stacklevel=2)
    return [(emulator, factor) for emulator, factor, _ in results]


def _bank_info(dataset: Dataset, holdout: BankHoldout, mocks: pd.DataFrame, automatic: bool) -> dict[str, Any]:
    """The held-out-bank plan and the size of the mocks' simulation noise relative to the measurement."""
    meas = np.diag(np.asarray(dataset.measurement_cov))
    ratios = np.array([np.diag(holdout.target(dataset, int(r.bank_group), int(i))[1]) / meas
                       for i, r in mocks.iterrows()])
    median = float(np.median(ratios))
    remaining = holdout.n_banks - holdout.size
    caveats = []
    if median > MOCK_NOISE_RATIO_MAX:
        caveats.append(
            f"the mocks' simulation noise is {median:.2g}x the measurement variance (median): the mock posteriors "
            "are wider than the real one and less sensitive to emulator errors; hold out more banks per mock "
            "(closure.held_out_banks)"
        )
    if len(holdout.groups) < MIN_BANK_GROUPS:
        caveats.append(
            f"only {len(holdout.groups)} groups of held-out banks: mocks in one group share its noise, so the "
            "coverages scatter more than the binomial bands; hold out fewer banks per mock"
        )
    per_point = remaining / dataset.n_design
    if dataset.noise_from_banks and per_point < MIN_REPLICATES_PER_DESIGN_POINT:
        caveats.append(
            f"each mock's emulator estimates the noise from {remaining} banks ({per_point:.2g} per design point, "
            f"below {MIN_REPLICATES_PER_DESIGN_POINT}), fewer than the analysis's {holdout.n_banks}: it is more "
            "overconfident than the analysis's emulator, so the study is pessimistic"
            + (" (the analysis itself also has too few)" if holdout.n_banks / dataset.n_design
               < MIN_REPLICATES_PER_DESIGN_POINT else "")
        )
    return {
        "n_banks": holdout.n_banks,
        "banks_per_mock": holdout.size,
        "automatic": automatic,
        "groups": [list(g) for g in holdout.groups],
        "training_noise": "re-estimated from the other banks" if dataset.noise_from_banks
        else "the supplied noise factor times sqrt(B / (B - g))",
        "mock_noise_variance_over_measurement": {"median": median, "max": float(ratios.max())},
        "caveats": caveats,
        "note": "mock data = mean of the held-out banks at the design point; its noise is independent of the "
        "emulator's training noise, unlike real data it is not zero, and the likelihood includes it",
    }


def _ignored_message(record: ClosureRecord) -> str:
    mock_noise = (None if record.bank_info is None
                  else record.bank_info["mock_noise_variance_over_measurement"]["median"])
    return ignored_noise_message(record.ignored_noise, mock_noise)


def _mock_seeds(seed: int, n_mocks: int) -> list[np.ndarray]:
    """Per mock: (data, walkers, emcee) seeds, independent of how the mocks are scheduled."""
    return [child.generate_state(3) for child in np.random.SeedSequence([seed, 2]).spawn(n_mocks)]


def _run_chunk(dataset, emulators, inflations, settings, emulator_uncertainty, holdout, tasks) -> list[dict[str, Any]]:
    """Analyse a chunk of mocks (one worker call; the emulators are unpickled once per chunk)."""
    return [_run_mock(dataset, emulators, inflations, settings, emulator_uncertainty, holdout, task)
            for task in tasks]


def _run_mock(dataset, emulators, inflations, settings, emulator_uncertainty, holdout, task) -> dict[str, Any]:
    """Analyse one mock; returns its summary row."""
    index, row, fold, group, seeds = task
    start = time.perf_counter()
    target = None if group < 0 else holdout.target(dataset, group, row)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem, truth = mock_problem(dataset, emulators[(fold, group)], row, np.random.default_rng(int(seeds[0])),
                                      emulator_uncertainty, target, inflations[(fold, group)])
        result = run_emcee(
            problem,
            nwalkers=settings.nwalkers,
            nsteps=settings.nsteps,
            discard=settings.discard,
            thin=settings.thin,
            init_seed=int(seeds[1]),
            sampler_seed=int(seeds[2]),
            initialization=settings.initialization,
            optimization=(OptimizedStart(**settings.optimization.model_dump())
                          if settings.optimization is not None else None),
            moves=[(m.type, m.weight) for m in settings.moves],
        )
        samples = result.flat_samples()
        hpd = truth_credible_level(problem, result, truth)["hpd_level_of_truth"]
    mean, sd = samples.mean(axis=0), samples.std(axis=0)
    diag = result.diagnostics
    simulated = dataset.simulations[row] if target is None else target[0]
    linear = linear_check(problem, dataset, truth, simulated, np.random.default_rng([int(seeds[0]), 11]))
    out: dict[str, Any] = {"mock": index, "design_id": dataset.design_ids[row], "fold": fold}
    if group >= 0:
        out["held_out_banks"] = " ".join(str(b) for b in holdout.groups[group])
    out["emulator_inflation"] = problem.emulator_inflation
    for j, name in enumerate(dataset.parameter_names):
        out[f"truth_{name}"] = truth[j]
        out[f"mean_{name}"] = mean[j]
        out[f"sd_{name}"] = sd[j]
        out[f"quantile_{name}"] = float(np.mean(samples[:, j] < truth[j]))
    out["hpd_level"] = hpd
    out["n_flags"] = len(diag["flags"])
    out["flags"] = "; ".join(diag["flags"])
    out.update(linear)
    out["walker_gap_max"] = diag["walker_log_posterior_gap"]["max"]
    out["tau_max"] = diag["autocorrelation_time_max"]
    out["acceptance_mean"] = diag["acceptance_fraction"]["mean"]
    out["seconds"] = round(time.perf_counter() - start, 2)
    return out


def linear_check(problem: Problem, dataset: Dataset, truth: np.ndarray, simulated: np.ndarray,
                 rng: np.random.Generator) -> dict[str, float]:
    """The mock's error, linearized at the truth, split into the model's part and the measurement draw's
    part (decision 40).

    With the mock likelihood's covariance Sigma = C_meas + (the rest: emulator, and the mock's own
    simulation noise), the Jacobian J of the prediction at the truth (central differences) and
    P = (J^T Sigma^-1 J)^-1, A = P J^T Sigma^-1, the linearized error is A (e_model + e_meas):
    e_model = scaled simulated values - prediction, e_meas = the measurement draw.  Per parameter:
    z (this draw), the model part's z against its predicted variance (A (Sigma - C_meas) A^T), the
    model part's share of the variance, and E[z^2] averaged over the measurement draw (exact in this
    model).  Joint: chi2 of this draw and the coverage averaged over LINEAR_DRAWS measurement draws.
    The prior's bounds are ignored, so this is a check of the emulator and the measurement draw, not
    of the sampled posterior.  Closures of one run.seed share their measurement draws: compare them by
    the averaged columns.
    """
    names, D = dataset.parameter_names, len(truth)
    prediction = problem.predict(truth[None])
    mu, S = prediction.mean[0], prediction.cov[0]
    factors = problem.scale_factors(truth[None])[0]
    C = np.asarray(dataset.measurement_cov)
    widths = np.array([p.prior.ppf(0.975) - p.prior.ppf(0.025) for p in dataset.parameters], dtype=float)
    h = LINEAR_STEP * widths
    shifted = problem.predict(np.concatenate([truth + np.diag(h), truth - np.diag(h)])).mean
    J = ((shifted[:D] - shifted[D:]) / (2 * h)[:, None]).T
    sigma = np.asarray(problem.measurement_cov) + S
    model_cov = sigma - C
    Si = np.linalg.inv(sigma)
    F = J.T @ Si @ J
    P = np.linalg.pinv(F, hermitian=True)
    A = P @ J.T @ Si
    d_model = A @ (factors * simulated - mu)
    d_meas = A @ (problem.data - factors * simulated)
    var = np.diag(P)
    v_model = np.diag(A @ model_cov @ A.T)
    out: dict[str, float] = {}
    for j, name in enumerate(names):
        ok = var[j] > 0
        out[f"linear_z_{name}"] = float((d_model[j] + d_meas[j]) / np.sqrt(var[j])) if ok else np.nan
        out[f"linear_z_model_{name}"] = float(d_model[j] / np.sqrt(v_model[j])) if v_model[j] > 0 else np.nan
        out[f"linear_model_share_{name}"] = float(v_model[j] / var[j]) if ok else np.nan
        out[f"linear_z2_averaged_{name}"] = float(1 - v_model[j] / var[j] + d_model[j] ** 2 / var[j]) if ok else np.nan
    rank = int(np.linalg.matrix_rank(F, hermitian=True))
    total = d_model + d_meas
    out["linear_rank"] = rank
    out["linear_joint_chi2"] = float(total @ F @ total)
    draws = d_model[None] + (A @ np.linalg.cholesky(C) @ rng.standard_normal((len(mu), LINEAR_DRAWS))).T
    chi2 = np.einsum("ij,jk,ik->i", draws, F, draws)
    for level in LEVELS:
        out[f"linear_joint_coverage_{level}"] = float(np.mean(chi2 < stats.chi2.ppf(level, rank))) if rank else np.nan
    return out


def linear_summary(mocks: pd.DataFrame, parameter_names: tuple[str, ...]) -> dict[str, Any] | None:
    """The linear check over the mocks (unweighted): per parameter the RMS z of this closure's draws and
    with the measurement draw averaged out, the model part's RMS z and median share; joint coverage of
    this closure's draws and averaged over the draws."""
    if f"linear_z_{parameter_names[0]}" not in mocks:
        return None

    def rms(values) -> float:
        values = np.asarray(values, dtype=float)
        return float(np.sqrt(np.nanmean(values**2))) if np.isfinite(values).any() else None

    parameters = {}
    for name in parameter_names:
        z = (mocks[f"mean_{name}"] - mocks[f"truth_{name}"]) / mocks[f"sd_{name}"]
        averaged = mocks[f"linear_z2_averaged_{name}"].to_numpy(dtype=float)
        share = mocks[f"linear_model_share_{name}"].to_numpy(dtype=float)
        parameters[name] = {
            "rms_z_sampled": rms(z),
            "rms_z_linear": rms(mocks[f"linear_z_{name}"]),
            "rms_z_linear_measurement_averaged": (float(np.sqrt(np.nanmean(averaged)))
                                                  if np.isfinite(averaged).any() else None),
            "rms_z_model_part": rms(mocks[f"linear_z_model_{name}"]),
            "model_share_median": float(np.nanmedian(share)) if np.isfinite(share).any() else None,
        }
    ranks = mocks["linear_rank"].to_numpy()
    chi2 = mocks["linear_joint_chi2"].to_numpy(dtype=float)
    joint = {
        "coverage_linear": {str(level): float(np.mean(chi2 < stats.chi2.ppf(level, ranks))) for level in LEVELS},
        "coverage_linear_measurement_averaged": {
            str(level): float(np.nanmean(mocks[f"linear_joint_coverage_{level}"])) for level in LEVELS},
    }
    return {
        "parameters": parameters,
        "joint": joint,
        "note": "each mock's error linearized at its truth (prior bounds ignored) and split into the model's part "
        "(emulator error and the mock's own simulation noise) and the measurement draw's; 'measurement averaged' "
        "removes the luck of the measurement draws, which every closure of one run.seed shares. Model-part RMS z "
        "above 1 means the emulator covariance understates the error along that parameter's direction",
    }


# --------------------------------------------------------------------------- calibration


def binomial_band(n: int, level: float, probability: float = 0.95) -> tuple[float, float]:
    """Central ``probability`` range of the observed coverage of n calibrated mocks at ``level``."""
    tail = (1.0 - probability) / 2
    return (float(stats.binom.ppf(tail, n, level) / n), float(stats.binom.ppf(1 - tail, n, level) / n))


def _verdict(p_value: float, alpha: float, coverage_68: float) -> str:
    if p_value >= alpha:
        return "consistent with calibration"
    return "overconfident (truth too often in the tails)" if coverage_68 < 0.68 else \
        "underconfident (truth too often near the centre)"


def prior_weights(dataset: Dataset, truths: np.ndarray) -> np.ndarray:
    """Importance weight of each mock (mean 1): the prior density of its emulated truth.

    Mock truths are held-out design points, which fill the prior box roughly uniformly.  Calibration
    is defined for truths drawn from the prior, so with non-uniform priors each mock is weighted by
    its prior density (relative to the uniform design density).  Uniform priors give equal weights.
    Scale-parameter truths are drawn from their prior and need no weight.
    """
    log_w = np.zeros(len(truths))
    for j in dataset.emulated_index:
        log_w += dataset.parameters[j].prior.logpdf(truths[:, j])
    w = np.exp(log_w - log_w.max())
    return w / w.mean()


def design_evenness(dataset: Dataset) -> dict[str, float]:
    """KS p-value, per emulated parameter, that the design values inside the prior are spread evenly
    between their smallest and largest value.  Distinct values are tested, so the repeated levels of
    a grid or factorial design count once.

    The prior weights assume an evenly spread design (Latin hypercube or similar).  A design drawn
    from a non-uniform prior fails this test; then the weights would count the prior twice.
    """
    inside = _inside_prior(dataset)
    design = dataset.design[inside]
    out = {}
    for j, name in enumerate(dataset.emulated_names):
        x = np.unique(design[:, j])
        span = x.max() - x.min()
        out[name] = 1.0 if span <= 0 or len(x) < 3 else float(stats.kstest((x - x.min()) / span, "uniform").pvalue)
    return out


def _weights(mocks: pd.DataFrame) -> tuple[np.ndarray | None, float]:
    """The mock weights (None when all equal) and the effective number of mocks."""
    if "prior_weight" not in mocks or np.ptp(mocks["prior_weight"].to_numpy()) == 0:
        return None, float(len(mocks))
    w = mocks["prior_weight"].to_numpy(dtype=float)
    return w / w.mean(), float(w.sum() ** 2 / np.sum(w**2))


def _weighted_ks(x: np.ndarray, w: np.ndarray, n_eff: float) -> float:
    """Kolmogorov-Smirnov p-value of weighted values against U(0, 1), with the effective sample size."""
    order = np.argsort(x)
    x, cdf = x[order], np.cumsum(w[order]) / w.sum()
    before = np.concatenate([[0.0], cdf[:-1]])
    statistic = max(float(np.max(cdf - x)), float(np.max(x - before)))
    return float(stats.kstwo.sf(statistic, max(1, round(n_eff))))


def calibration_summary(
    mocks: pd.DataFrame, parameter_names: tuple[str, ...], design_evenness_p: dict[str, float] | None = None
) -> dict[str, Any]:
    """Coverage, uniformity tests and bias over the mocks (prior-weighted if ``prior_weight`` varies).

    ``design_evenness_p`` (from :func:`design_evenness`) is checked when the mocks are weighted.
    """
    n = len(mocks)
    w, n_eff = _weights(mocks)
    n_band = n if w is None else max(1, round(n_eff))
    alpha = UNIFORMITY_ALPHA / (len(parameter_names) + 1)
    bands = {str(level): binomial_band(n_band, level) for level in LEVELS}

    def mean(values):
        return float(np.mean(values)) if w is None else float(np.average(values, weights=w))

    def uniformity(values):
        return float(stats.kstest(values, "uniform").pvalue) if w is None else _weighted_ks(values, w, n_eff)

    quantities: dict[str, Any] = {}
    for name in parameter_names:
        q = mocks[f"quantile_{name}"].to_numpy()
        z = ((mocks[f"mean_{name}"] - mocks[f"truth_{name}"]) / mocks[f"sd_{name}"]).to_numpy()
        coverage = {str(level): mean(np.abs(q - 0.5) < level / 2) for level in LEVELS}
        p_value = uniformity(q)
        if w is None:
            se = float(z.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        else:
            se = float(np.sqrt(np.average((z - mean(z)) ** 2, weights=w) / n_eff)) if n_eff > 1 else None
        quantities[name] = {
            "kind": "marginal central interval",
            "coverage": coverage,
            "uniformity_p_value": p_value,
            "mean_standardized_bias": mean(z),
            "bias_standard_error": se,
            "verdict": _verdict(p_value, alpha, coverage["0.68"]),
        }
    hpd = mocks["hpd_level"].to_numpy()
    coverage = {str(level): mean(hpd <= level) for level in LEVELS}
    p_value = uniformity(hpd)
    quantities["joint"] = {
        "kind": "joint highest-posterior-density region",
        "coverage": coverage,
        "uniformity_p_value": p_value,
        "verdict": _verdict(p_value, alpha, coverage["0.68"]),
    }
    flags = [f"{name}: {info['verdict']} (uniformity p = {info['uniformity_p_value']:.2g})"
             for name, info in quantities.items() if info["verdict"] != "consistent with calibration"]
    flagged = int((mocks["n_flags"] > 0).sum())
    if flagged:
        flags.append(f"{flagged} of {n} mock analyses raised sampler flags; their posteriors may be unreliable")
    if w is not None and n_eff < n / 3:
        flags.append(f"the prior weights leave {n_eff:.0f} effective mocks of {n}: the design covers the prior's "
                     "bulk sparsely, so only gross miscalibration is detectable there")
    uneven = []
    if w is not None and design_evenness_p:
        uneven = [name for name, p in design_evenness_p.items() if p < DESIGN_EVENNESS_P_MIN]
        if uneven:
            flags.append(
                f"the design points of {', '.join(uneven)} are not spread evenly (KS p < {DESIGN_EVENNESS_P_MIN:g}); "
                "the prior weights assume an evenly spread design (Latin hypercube or similar), so the weighted "
                "calibration may be wrong (a design drawn from the prior itself would be counted twice)"
            )
    weighting = None if w is None else {
        "method": "each mock weighted by the prior density of its emulated truth (truths are design points, not "
                  "prior draws); coverage, bias and rank tests are weighted, bands and tests use the effective "
                  "number of mocks",
        "assumption": "the design points are spread evenly over the prior's range (Latin hypercube or similar)",
        "design_evenness_p_values": design_evenness_p,
        "uneven_parameters": uneven,
        "effective_mocks": n_eff,
        "max_weight": float(w.max()),
    }
    return {
        "n_mocks": n,
        "effective_mocks": n_eff,
        "weighting": weighting,
        "levels": list(LEVELS),
        "binomial_band_95": bands,
        "quantities": quantities,
        "uniformity_test": "Kolmogorov-Smirnov against U(0, 1) of the truth's marginal quantiles and joint HPD "
        f"levels; Bonferroni-corrected significance {alpha:.3g} (family-wise {UNIFORMITY_ALPHA})",
        "mocks_with_sampler_flags": flagged,
        "flags": flags,
        "note": "mock truths are held-out design points (not prior draws), so this checks calibration where "
        "the design has support; with few mocks only gross miscalibration is detectable",
    }


# --------------------------------------------------------------------------- the study


def run_closure(
    config: str | Path | Config,
    output_root: str | Path | None = None,
    mocks: int | None = None,
    jobs: int = 1,
) -> ClosureRecord:
    """Run a closure study into ``<output_root>/<run.name>-closure/<timestamp>``."""
    started = _now()
    if jobs < 1:
        raise ConfigError("jobs must be at least 1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if not isinstance(config, Config):
            config = load_config(config, output_root)
        elif output_root is not None:
            raise ValueError("output_root override requires a configuration path")
        dataset = load_dataset(config)
        summary = preflight(config, dataset)
        n_mocks, settings = closure_preflight(config, dataset, mocks)
        held_out_banks = resolve_held_out_banks(config, dataset)

    run_dir = create_run_directory(config.output_root / f"{config.run.name}-closure")
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    record = ClosureRecord(run_dir=run_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                           preflight=summary, started=started, n_mocks=n_mocks, jobs=jobs,
                           inference_settings=settings)
    if held_out_banks:
        record.bank_holdout = BankHoldout.plan(dataset.bank_values.replicates.shape[2], held_out_banks,
                                               record.seeds["closure"])
    record.add_warnings("inputs", caught)
    record.write_status()
    logger.info("closure run directory: %s", run_dir)
    try:
        _execute(record)
        record.status = "completed"
    except BaseException as error:
        record.status = "failed"
        record.error = f"{type(error).__name__}: {error}"
        logger.error("closure study failed in stage %s:\n%s", record.failed_stage, traceback.format_exc())
        raise
    finally:
        record.finished = record.finished or _now()
        record.write_status()
        logger.removeHandler(handler)
        handler.close()
    logger.info("closure study completed: %s", run_dir)
    return record


def _execute(record: ClosureRecord) -> None:
    config, dataset, run_dir = record.config, record.dataset, record.run_dir
    seed = record.seeds["closure"]
    settings = config.emulator.settings

    with _stage(record, "archive"):
        _archive_inputs(record)
        (run_dir / "closure").mkdir()

    with _stage(record, "folds"):
        record.folds = plan_folds(dataset, record.n_mocks, config.closure.folds, seed)
        holdout = record.bank_holdout
        mock_rows = record.folds["mock"] >= 0
        record.folds["bank_group"] = -1
        if holdout is not None:
            record.folds.loc[mock_rows, "bank_group"] = record.folds.loc[mock_rows, "mock"] % len(holdout.groups)
        record.folds.to_csv(run_dir / "closure" / "folds.csv", index=False)
        fold_seeds = np.random.SeedSequence([seed, 1]).generate_state(config.closure.folds)
        output_scale = output_scale_for(settings, dataset.measurement_cov)
        keys = sorted({(int(k), int(g)) for k, g in record.folds.loc[mock_rows, ["fold", "bank_group"]].itertuples(
            index=False)})
        fits = []
        setting = config.likelihood.emulator_inflation
        for k, g in keys:
            ids = record.folds.loc[record.folds["fold"] != k, "design_id"].tolist()
            data = dataset.training_data().subset(ids) if g < 0 else holdout.training(dataset, g, ids)
            fit_seed = int(fold_seeds[k]) if g < 0 else int(np.random.SeedSequence([seed, 4, k, g]).generate_state(1)[0])
            nested = None
            if setting == "cross_validated":
                # Each mock emulator's own factor, from its training points only: no mock helps set it.
                nested = {"folds": config.validation.cross_validation_folds, "split_seed": config.validation.seed,
                          "fit_seed": int(np.random.SeedSequence([seed, 5, k, g + 1]).generate_state(1)[0]),
                          "measurement_cov": dataset.measurement_cov, "scale_powers": dataset.scale_powers}
            fits.append((settings, fit_seed, data, output_scale, nested))
        fitted = _fit_emulators(fits, record.jobs)
        emulators = {key: emulator for key, (emulator, _) in zip(keys, fitted)}
        inflations = {key: applied_emulator_inflation(setting, None if setting != "cross_validated"
                                                      else {"emulator_inflation": {"factor": factor}})
                      for key, (_, factor) in zip(keys, fitted)}
        logger.info("%d emulators fitted (%s)", len(keys), "fold x held-out bank group" if holdout else "folds")
        if setting != "none":
            estimates = [factor for _, factor in fitted]
            record.inflation = {
                "setting": setting,
                "emulators": [{"fold": k, "bank_group": g, "estimate": est, "applied": inflations[(k, g)]}
                              for (k, g), est in zip(keys, estimates)],
                "note": "factor on each mock emulator's covariance in the mock likelihoods"
                + ("; estimated by cross-validating that emulator's own training points "
                   f"({config.validation.cross_validation_folds} folds) and clipped at 1"
                   if setting == "cross_validated" else ""),
            }
            _write_json(run_dir / "closure" / "emulator_inflation.json", record.inflation)
        if holdout is not None:
            record.bank_info = _bank_info(dataset, holdout, record.folds[mock_rows],
                                          config.closure.held_out_banks is None)
            _write_json(run_dir / "closure" / "held_out_banks.json", record.bank_info)
            for caveat in record.bank_info["caveats"]:
                warnings.warn(f"closure: {caveat}", PocketknifeWarning, stacklevel=1)
        if dataset.simulation_noise_factor is not None and not config.likelihood.emulator_uncertainty:
            # The likelihood ignores the error the shared noise leaves in the latent emulator mean.
            # Design-point mocks cannot show it; held-out-bank mocks contain it, diluted by their own
            # simulation noise.  Measure it with each mock's emulator at its design point.
            mocks = record.folds[mock_rows]
            covs = [emulators[(int(r.fold), int(r.bank_group))].noise_covariance(dataset.design[i:i + 1])[0]
                    for i, r in mocks.iterrows()]
            record.ignored_noise = ignored_noise_error(np.array(covs), dataset.measurement_cov, dataset.observable_ids)
            _write_json(run_dir / "closure" / "ignored_shared_noise_error.json", record.ignored_noise)
            warnings.warn(f"closure: {_ignored_message(record)}", PocketknifeWarning, stacklevel=1)

    with _stage(record, "mocks"):
        chosen = record.folds[record.folds["mock"] >= 0].sort_values("mock")
        seeds = _mock_seeds(seed, record.n_mocks)
        tasks = [(int(r.mock), int(i), int(r.fold), int(r.bank_group), seeds[int(r.mock)]) for i, r in chosen.iterrows()]
        shared = (dataset, emulators, inflations, record.inference_settings, config.likelihood.emulator_uncertainty,
                  holdout)
        rows: list[dict[str, Any]] = []
        if record.jobs == 1:
            for task in tasks:
                rows.append(_run_mock(*shared, task))
                logger.info("mock %d/%d done", len(rows), len(tasks))
        else:
            # joblib's loky workers never re-run the caller's __main__ and fail loudly if a worker dies.
            size = max(1, -(-len(tasks) // (4 * record.jobs)))
            chunks = [tasks[i:i + size] for i in range(0, len(tasks), size)]
            # Each chunk gets only the emulators its mocks use (one per fold x held-out bank group).
            results = Parallel(n_jobs=record.jobs, backend="loky", return_as="generator")(
                delayed(_run_chunk)(dataset, {(c[2], c[3]): emulators[(c[2], c[3])] for c in chunk},
                                    {(c[2], c[3]): inflations[(c[2], c[3])] for c in chunk}, *shared[3:], chunk)
                for chunk in chunks
            )
            for chunk_rows in results:
                rows.extend(chunk_rows)
                logger.info("mock %d/%d done", len(rows), len(tasks))
        record.mocks = pd.DataFrame(rows).sort_values("mock").reset_index(drop=True)
        truths = record.mocks[[f"truth_{name}" for name in dataset.parameter_names]].to_numpy()
        record.mocks["prior_weight"] = prior_weights(dataset, truths)
        record.mocks.to_csv(run_dir / "closure" / "mocks.csv", index=False)

    with _stage(record, "calibration"):
        record.calibration = calibration_summary(record.mocks, dataset.parameter_names, design_evenness(dataset))
        record.calibration["linear"] = linear_summary(record.mocks, dataset.parameter_names)
        _write_json(run_dir / "closure" / "calibration.json", record.calibration)
        for flag in record.calibration["flags"]:
            warnings.warn(f"closure: {flag}", PocketknifeWarning, stacklevel=1)

    with _stage(record, "report"):
        record.figures = [plot_coverage(record, run_dir / "figures" / "closure_coverage.png"),
                          plot_ranks(record, run_dir / "figures" / "closure_ranks.png")]
    record.status = "completed"
    record.finished = _now()
    write_closure_summary(record)
    if record.calibration["flags"] and config.closure.on_diagnostic_flags == "fail":
        raise CalibrationCheckError(
            "the closure study raised flags and closure.on_diagnostic_flags is 'fail': "
            + "; ".join(record.calibration["flags"]) + f". Results are in {run_dir}"
        )


# --------------------------------------------------------------------------- report


def _linear_lines(linear: dict[str, Any] | None) -> list[str]:
    from .report import _fmt, markdown_table

    if not linear:
        return []

    def fmt(value, digits=3):
        return "n/a" if value is None else _fmt(value, digits)

    rows = []
    for name, info in linear["parameters"].items():
        rows.append({"parameter": name, "RMS z sampled": fmt(info["rms_z_sampled"]),
                     "RMS z linear": fmt(info["rms_z_linear"]),
                     "measurement averaged": fmt(info["rms_z_linear_measurement_averaged"]),
                     "model part": fmt(info["rms_z_model_part"]),
                     "model share": fmt(info["model_share_median"], 2)})
    joint = linear["joint"]
    levels = " / ".join(f"{int(float(level) * 100)}" for level in joint["coverage_linear"])
    return ["", "## Linear check: the measurement draws' luck and the emulator's part", "",
            "Each mock's error linearized at its truth (prior bounds ignored) and split into the model's part "
            "(emulator, and the mock's own simulation noise) and the measurement draw's. Closures of one "
            "`run.seed` draw the same measurement errors, so their sampled coverages are not independent: compare "
            "them by the measurement-averaged numbers. A model-part RMS z above 1 means the emulator covariance "
            "understates the error along that parameter's direction (see `likelihood.emulator_inflation`).", "",
            markdown_table(pd.DataFrame(rows)), "",
            f"Joint coverage {levels} %: linear "
            + " / ".join(f"{v:.2f}" for v in joint["coverage_linear"].values())
            + "; measurement draws averaged out "
            + " / ".join(f"{v:.2f}" for v in joint["coverage_linear_measurement_averaged"].values()) + ".", ""]


def _inflation_text(record: ClosureRecord) -> str:
    info = record.inflation
    if info is None:
        return ""
    applied = [e["applied"] for e in info["emulators"]]
    if info["setting"] != "cross_validated":
        return f", its covariance multiplied by {applied[0]:.3g} (likelihood.emulator_inflation)"
    estimates = [e["estimate"] for e in info["emulators"] if e["estimate"] is not None]
    spread = f"{min(estimates):.2f}-{max(estimates):.2f}" if estimates else "none"
    return (f", its covariance multiplied by each mock emulator's own cross-validated factor (estimates {spread}; "
            f"applied {min(applied):.2f}-{max(applied):.2f}, at least 1; `closure/emulator_inflation.json`)")


def plot_coverage(record: ClosureRecord, path: Path) -> str:
    """Observed against nominal coverage, per parameter and joint, with a 95% binomial band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .report import _save

    path.parent.mkdir(exist_ok=True)
    mocks, names = record.mocks, record.dataset.parameter_names
    w, n_eff = _weights(mocks)
    n = len(mocks) if w is None else max(1, round(n_eff))
    weights = np.ones(len(mocks)) if w is None else w
    grid = np.linspace(0.02, 0.98, 49)
    band = np.array([binomial_band(n, level) for level in grid])
    fig, ax = plt.subplots(figsize=(5.2, 5))
    label = f"95% band ({n} calibrated mocks)" if w is None else f"95% band ({n} effective mocks, prior-weighted)"
    ax.fill_between(grid, band[:, 0], band[:, 1], color="0.88", label=label)
    ax.plot([0, 1], [0, 1], color="0.4", lw=1)
    for name in names:
        q = mocks[f"quantile_{name}"].to_numpy()
        ax.plot(grid, [np.average(np.abs(q - 0.5) < level / 2, weights=weights) for level in grid], lw=1.3,
                label=name)
    hpd = mocks["hpd_level"].to_numpy()
    ax.plot(grid, [np.average(hpd <= level, weights=weights) for level in grid], color="k", lw=2, ls="--",
            label="joint (HPD)")
    ax.set_xlabel("nominal credible level")
    ax.set_ylabel("fraction of mocks whose truth is inside")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Closure coverage (below the band: overconfident)", fontsize=9)
    return _save(fig, path)


def plot_ranks(record: ClosureRecord, path: Path) -> str:
    """Histograms of the truth's marginal quantiles and joint HPD level (flat if calibrated)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .report import _save

    path.parent.mkdir(exist_ok=True)
    mocks, names = record.mocks, list(record.dataset.parameter_names)
    columns = [f"quantile_{name}" for name in names] + ["hpd_level"]
    titles = names + ["joint HPD level"]
    n, k = len(mocks), len(columns)
    w, n_eff = _weights(mocks)
    bins = int(np.clip(round(np.sqrt(n)), 4, 20))
    expected = n / bins
    low, high = stats.binom.ppf([0.025, 0.975], n, 1 / bins)
    if w is not None:  # weights have mean 1, so the histogram total stays n; the band uses the effective n
        m = max(1, round(n_eff))
        low, high = np.array(stats.binom.ppf([0.025, 0.975], m, 1 / bins)) * n / m
    cols = min(k, 4)
    rows = -(-k // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.5 * rows), squeeze=False)
    for ax, column, title in zip(axes.ravel(), columns, titles):
        ax.axhspan(low, high, color="0.88")
        ax.axhline(expected, color="0.4", lw=1)
        ax.hist(mocks[column], bins=bins, range=(0, 1), histtype="step", lw=1.5, color="C0", weights=w)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 1)
    for ax in axes.ravel()[k:]:
        ax.axis("off")
    fig.suptitle("Quantile of the truth in its posterior (flat within the band if calibrated)", fontsize=9, y=1.04)
    return _save(fig, path)


def write_closure_summary(record: ClosureRecord) -> Path:
    from .report import _fmt, markdown_table

    d, cal, s = record.dataset, record.calibration, record.inference_settings
    lines = [f"# Closure study: {record.config.run.name}", ""]
    lines.append(
        f"{cal['n_mocks']} mocks from held-out design points ({int(record.folds['inside_prior'].sum())} of "
        f"{d.n_design} lie inside the prior), {record.config.closure.folds}-fold emulators "
        f"(each mock is emulated without its own fold). Mock data: simulated outputs"
        + (f" from {record.bank_holdout.size} held-out bank(s) of {record.bank_holdout.n_banks} (their mean; each "
           "mock's emulator is fitted on the other banks, so the mock's simulation noise is independent of its "
           "training noise)" if record.bank_holdout is not None else "")
        + (" times scale factors drawn from the prior" if any(p.is_scale for p in d.parameters) else "")
        + " plus a draw from the measurement covariance"
        + ("; the likelihood adds the held-out banks' noise covariance, estimated without them."
           if record.bank_holdout is not None
           else "; the emulator predicts the target point's noisy values, given the training values its noise "
           "is correlated with (the noise realization taken as fixed across the posterior)."
           if d.simulation_noise_factor is not None
           else "; the likelihood adds the target point's own simulation noise covariance."
           if d.simulation_se is not None else ".")
    )
    lines.append("")
    lines.append(
        f"Mock analyses: {s.nwalkers} walkers x {s.nsteps} steps (discard {s.discard}), initialization "
        f"{s.initialization}, moves {' + '.join(m.type for m in s.moves)}; emulator uncertainty "
        f"{'included' if record.config.likelihood.emulator_uncertainty else 'ignored'}"
        + _inflation_text(record) + "."
    )
    if record.ignored_noise is not None:
        lines += ["", f"**Caveat:** {_ignored_message(record)}."]
    if record.bank_info is not None:
        info = record.bank_info
        ratio = info["mock_noise_variance_over_measurement"]
        lines += ["", f"Held-out banks: {info['banks_per_mock']} of {info['n_banks']} per mock"
                  + (" (automatic)" if info["automatic"] else "") + f", in {len(info['groups'])} groups; the "
                  f"emulators' training noise is {info['training_noise']}. The mocks' simulation noise has "
                  f"{ratio['median']:.2g}x the measurement variance (median; up to {ratio['max']:.2g}x); real data "
                  "have none."]
        lines += [f"- **Caveat:** {caveat}." for caveat in info["caveats"]]
    if cal.get("weighting"):
        lines += ["", f"Prior weighting: the priors of the emulated parameters are not uniform, so each mock is "
                  f"weighted by the prior density at its truth; {cal['effective_mocks']:.1f} effective mocks "
                  f"(largest weight {cal['weighting']['max_weight']:.2f} x the mean). This assumes the design "
                  "points are spread evenly over the prior's range (Latin hypercube or similar)"
                  + (f"; they are not for {', '.join(cal['weighting']['uneven_parameters'])}, see the flags."
                     if cal["weighting"].get("uneven_parameters") else ".")]
    lines += ["", "## Calibration", ""]
    rows = []
    for name, info in cal["quantities"].items():
        row = {"quantity": name}
        for level in LEVELS:
            lo, hi = cal["binomial_band_95"][str(level)]
            row[f"{int(level * 100)}%"] = f"{info['coverage'][str(level)]:.2f} [{lo:.2f}, {hi:.2f}]"
        row["uniformity p"] = f"{info['uniformity_p_value']:.2g}"
        bias = info.get("mean_standardized_bias")
        se = info.get("bias_standard_error")
        row["mean bias / sd"] = ("" if bias is None else f"{bias:+.2f}" + ("" if se is None else f" ± {se:.2f}"))
        row["verdict"] = info["verdict"]
        rows.append(row)
    lines.append("Coverage = fraction of mocks whose truth is inside the central (marginal) or highest-density "
                 "(joint) credible region; brackets: 95% range for calibrated posteriors.")
    lines += ["", markdown_table(pd.DataFrame(rows)), ""]
    lines.append(f"Uniformity test: {cal['uniformity_test']}.")
    lines.append("")
    if cal["flags"]:
        lines += ["**Flags:**", ""] + [f"- {flag}" for flag in cal["flags"]] + [""]
    else:
        lines += ["No calibration flags.", ""]
    lines.append(f"Note: {cal['note']}.")
    lines += _linear_lines(cal.get("linear"))
    timing = record.mocks["seconds"]
    lines += ["", "## Mock analyses", "",
              f"Median autocorrelation time (max over parameters) {_fmt(record.mocks['tau_max'].median(), 3)}; "
              f"mean acceptance {_fmt(record.mocks['acceptance_mean'].mean(), 3)}; "
              f"{cal['mocks_with_sampler_flags']} mock(s) with sampler flags; "
              f"{_fmt(timing.median(), 3)} s per mock (median), {record.jobs} job(s).", "",
              "Per-mock results: `closure/mocks.csv`; folds: `closure/folds.csv`; "
              "summary statistics: `closure/calibration.json`.", ""]
    lines += ["## Figures", ""] + [f"![{Path(f).stem}](figures/{Path(f).name})" for f in record.figures] + [""]
    if record.warnings:
        lines += ["## Warnings", ""] + [f"- [{w['stage']}] {w['message']}" for w in record.warnings] + [""]
    path = record.run_dir / "summary.md"
    path.write_text("\n".join(lines))
    return path


__all__ = ["BankHoldout", "ClosureRecord", "calibration_summary", "linear_check", "linear_summary", "mock_problem",
           "plan_folds", "run_closure"]
