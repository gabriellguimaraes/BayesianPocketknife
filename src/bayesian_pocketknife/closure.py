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

With ``closure.truths: validation_points`` the truths are points simulated apart from
the design, all emulated by the emulator ``bpk run`` fits on the whole design.  That emulator is
checked at all of them jointly (:func:`~bayesian_pocketknife.validation.validation_point_check`).
The mocks share its error, so their verdicts come from :func:`shared_error_tests`, which take the
correlation between mocks from the emulator's covariance between the points; coverage and
uniformity are still reported.

Each mock has its own seeds, derived from ``run.seed``; results do not depend on ``--jobs``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from ._figures import drawn, legend_label, line_styles, save, subplots
from .config import Config, EmceeSettings, load_config
from .data import MIN_REPLICATES, Dataset, TrainingData, load_dataset, source_runs_at
from .emulator import (
    PCAGPEmulator,
    check_pca_components,
    ignored_noise_error,
    ignored_noise_message,
    output_scale_for,
)
from .errors import CalibrationCheckError, ConfigError, PocketknifeWarning, RunInterrupted
from .inference import OptimizedStart, minimum_walkers, run_emcee, truth_credible_level
from .jsonio import replacing
from .likelihood import Problem
from .multifidelity import make_emulator
from .priors import Prior
from .runner import (
    RunRecord,
    _archive_inputs,
    _now,
    _stage,
    _study,
    _write_json,
    create_run_directory,
    derive_seeds,
    logger,
    preflight,
)
from .validation import (
    INFLATION_BRACKET,
    applied_emulator_inflation,
    check_cross_validation_feasible,
    check_training_subset,
    check_training_subsets,
    cross_validated_inflation,
    few_runs_for_inflation,
    few_runs_text,
    inflation_limit,
    inflation_text,
    interval_text,
    validation_point_check,
    whitened_svd,
)

#: Credible levels at which coverage is reported.
LEVELS = (0.5, 0.68, 0.9, 0.95)
#: Peak memory of the joint check at the validation points, per (points x observables)^2 (measured).
JOINT_CHECK_BYTES = 56
#: Family-wise significance of the uniformity tests (Bonferroni over parameters + joint).
UNIFORMITY_ALPHA = 0.01
#: KS p-value below which the design is taken to be unevenly spread (the prior weights assume it is even).
DESIGN_EVENNESS_P_MIN = 1e-3
DEFAULT_MOCKS = 100
#: Measurement draws per mock over which the linear check averages the joint coverage.
LINEAR_DRAWS = 2000
#: Finite-difference step of the linear check's Jacobian, as a fraction of each prior's central 95 % width
#: (for a scale parameter, at most that fraction of the truth).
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
    #: The joint check at the validation points (closure.truths: validation_points).
    point_check: dict[str, Any] | None = None
    #: Multifidelity: the fewest and most source runs in the mock emulators' training data.
    source_runs: tuple[int, int] | None = None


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


def plan_validation_points(dataset: Dataset, n_mocks: int, seed: int) -> pd.DataFrame:
    """The mocks among the validation points: the first ``n_mocks`` of a seeded permutation; one row per
    point, with the columns of :func:`plan_folds` (fold and bank group -1: one emulator for all)."""
    points = dataset.validation_points
    order = np.random.default_rng([seed, 6]).permutation(points.n_point)
    mock = np.full(points.n_point, -1)
    mock[order[:n_mocks]] = np.arange(n_mocks)
    return pd.DataFrame({"design_id": points.ids, "fold": -1, "inside_prior": True, "mock": mock, "bank_group": -1})


@dataclass(frozen=True)
class BankHoldout:
    """Closure mocks from held-out banks (noise correlated between design points).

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

    With a supplied factor in which no two runs share noise, the dataset holds the runs' own noise
    covariances N_i instead (``Dataset.simulation_corr``), which are scaled in the same way.

    The likelihood then compares data and the latent emulator as for independent noise.

    Multifidelity: source runs whose banks used the held-out banks' random numbers would bring that noise back
    into the training data.  Nothing in the inputs says whether they do, so with as many source banks as target
    banks (:attr:`Dataset.paired_source_banks`) the same ones are held out of the source values; if they are
    independent, that costs only their share of the source statistics.  Otherwise the source runs stay as they
    are, taken as independent.  (Noise common to all source runs mostly moves the source model as a whole, which
    the discrepancy, fitted to target runs without that noise, takes out again: on the multifidelity example the
    choice made no measurable difference.)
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
        """Noise factor of the leave-group-out values at ``rows``, (n, m, r), output units (runs that share
        noise only)."""
        B, g = self.n_banks, self.size
        if dataset.noise_from_banks:
            return self._estimated_factor(dataset.bank_values.replicates[rows], group)
        return np.asarray(dataset.simulation_noise_factor[rows]) * np.sqrt(B / (B - g))

    def _estimated_factor(self, replicates: np.ndarray, group: int) -> np.ndarray:
        """Noise factor of the mean of the banks that ``group`` leaves, estimated from their spread."""
        # Contiguous, as the array a worker process receives: the sums over another memory order round differently.
        rest = np.ascontiguousarray(np.asarray(replicates)[..., self._others(group)])
        left = self.n_banks - self.size
        return (rest - rest.mean(axis=-1, keepdims=True)) / np.sqrt(left * (left - 1))

    def _independent_runs(self, dataset: Dataset) -> bool:
        return not dataset.noise_from_banks and dataset.simulation_noise_factor is None

    def _without_group(self, data: TrainingData, replicates: np.ndarray, factor: np.ndarray | None,
                       group: int) -> TrainingData:
        """``data`` with the leave-group-out values and their noise (``factor`` None: that of independent runs)."""
        B, g = self.n_banks, self.size
        values = (B * data.outputs - replicates[:, :, list(self.groups[group])].sum(axis=2)) / (B - g)
        if factor is None:
            return replace(data, outputs=values, output_se=data.output_se * np.sqrt(B / (B - g)))
        return replace(data, outputs=values, output_se=np.sqrt((factor**2).sum(axis=2)), output_noise_factor=factor)

    def training(self, dataset: Dataset, group: int, design_ids: list[str]) -> TrainingData:
        """Training data of the emulator for ``group``, restricted to ``design_ids``."""
        factor = None if self._independent_runs(dataset) else self.noise_factor(dataset, group)
        data = self._without_group(dataset.training_data(), dataset.bank_values.replicates, factor, group)
        paired = dataset.paired_source_banks
        if paired is not None:
            data = replace(data, source=self._without_group(
                data.source, paired.replicates, self._estimated_factor(paired.replicates, group), group))
        return data.subset(design_ids)

    def target(self, dataset: Dataset, group: int, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Simulated data of a mock at design point ``row`` and their noise covariance, (m,) and (m, m)."""
        B, g = self.n_banks, self.size
        value = dataset.bank_values.replicates[row][:, list(self.groups[group])].mean(axis=1)
        if self._independent_runs(dataset):
            return value, B / g * _target_noise_cov(dataset, row)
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
    realizations keep the mocks from all sharing one.  0 without per-bank values.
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
    needed = 2 if dataset.noise_from_banks or dataset.paired_source_banks is not None else 1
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
            + (" (their noise is estimated from the remaining banks)" if needed == 2 else "")
        )
    return size


def closure_preflight(config: Config, dataset: Dataset, mocks: int | None) -> tuple[int, EmceeSettings]:
    """Check that the study is feasible; returns the number of mocks and the mock sampler settings."""
    settings = config.closure_inference_settings()
    if config.closure.truths == "validation_points":
        return _validation_preflight(config, dataset, mocks, settings)
    folds = config.closure.folds
    if folds > dataset.n_design:
        raise ConfigError(f"closure.folds = {folds} exceeds the {dataset.n_design} design points")
    largest_fold = -(-dataset.n_design // folds)
    check_pca_components(config.emulator.settings.min_components, dataset.n_design - largest_fold,
                         dataset.n_observable)
    if config.likelihood.emulator_inflation == "cross_validated":
        try:
            check_cross_validation_feasible(dataset.n_design - largest_fold, dataset.n_observable,
                                            config.validation.cross_validation_folds,
                                            config.emulator.settings.min_components, required=True)
        except ConfigError as error:
            raise ConfigError(
                "likelihood.emulator_inflation is 'cross_validated': each mock emulator estimates its factor by "
                f"cross-validating its {dataset.n_design - largest_fold} training points, but {error}"
            ) from None
        n_emulated, left = len(dataset.emulated_names), dataset.n_design - largest_fold
        if few_runs_for_inflation(left, n_emulated) and not few_runs_for_inflation(dataset.n_design, n_emulated):
            warnings.warn(
                f"closure: each mock emulator's inflation factor comes from its own training points: with "
                f"{few_runs_text(left, n_emulated)}. The analysis's factor comes from {dataset.n_design} runs and is "
                "likely smaller, so the study may look more conservative than the analysis is",
                PocketknifeWarning, stacklevel=2)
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
    _check_folds(config, dataset, n_mocks)
    return n_mocks, settings


def _check_folds(config: Config, dataset: Dataset, n_mocks: int) -> None:
    """Reject a study in which a mock emulator, or one of its nested cross-validation fits, would get runs that it
    cannot be fitted to."""
    training = dataset.training_data().without_noise()
    folds = config.closure.folds
    plan = plan_folds(dataset, n_mocks, folds, derive_seeds(config.run.seed)["closure"])
    for k in sorted(set(plan.loc[plan["mock"] >= 0, "fold"])):
        ids = plan.loc[plan["fold"] != k, "design_id"].tolist()
        name = f"fold {k + 1} of closure.folds = {folds}"
        check_training_subset(training, ids, name, seed="run.seed")
        if config.likelihood.emulator_inflation == "cross_validated":
            check_training_subsets(training.subset(ids), config.validation.fraction,
                                   config.validation.cross_validation_folds, config.validation.seed,
                                   within=f" within {name}")


def _validation_preflight(config: Config, dataset: Dataset, mocks: int | None,
                          settings: EmceeSettings) -> tuple[int, EmceeSettings]:
    """closure_preflight for validation points: one emulator on the full design (its pca_components and
    cross-validation are checked by the run's preflight)."""
    mf = config.emulator.settings.multifidelity
    if mf is not None and mf.model == "nonlinear":
        raise ConfigError(
            "closure.truths: validation_points needs the emulator's covariance between the points, which the nonlinear "
            "multifidelity model does not give; use closure.truths: design_points, or multifidelity.model: linear")
    available = dataset.validation_points.n_point
    requested = mocks if mocks is not None else config.closure.mocks
    n_mocks = min(DEFAULT_MOCKS, available) if requested is None else int(requested)
    if n_mocks < 1:
        raise ConfigError("the number of mocks must be positive")
    if n_mocks > available:
        raise ConfigError(f"{n_mocks} mocks requested but only {available} validation points are given")
    needed = minimum_walkers(dataset.n_parameter, [m.type for m in settings.moves])
    if settings.nwalkers < needed:
        raise ConfigError(
            f"the mock analyses use nwalkers = {settings.nwalkers} (inference.settings with closure.inference); "
            f"at least {needed} are needed"
        )
    with_source = _points_with_source_runs(dataset)
    if with_source and config.validation.source_counterparts == "drop":
        warnings.warn(
            f"closure: {with_source} of {available} validation points also have a source run at the same parameters, "
            "and the emulator is trained on it. The emulator knows more there than elsewhere, so these points do not "
            "represent the rest of the parameter space: its errors tend to be smaller there, and the inflation factor "
            "they need can still come out larger. Use validation points without source runs",
            PocketknifeWarning, stacklevel=2)
    needed_bytes = JOINT_CHECK_BYTES * (available * dataset.n_observable) ** 2
    free = _available_memory()
    if free is not None and needed_bytes > 0.8 * free:
        warnings.warn(
            f"closure: the joint check at {available} validation points x {dataset.n_observable} observables needs about "
            f"{needed_bytes / 1e9:.1f} GB of memory, and about {free / 1e9:.1f} GB are available: the system may stop the "
            "study without a message. Use fewer validation points, or a computer with more memory",
            PocketknifeWarning, stacklevel=2)
    return n_mocks, settings


def _points_with_source_runs(dataset: Dataset) -> int | None:
    """Validation points with a source run at the same parameters (None without source runs).  They stay in the
    training data whatever ``validation.source_counterparts`` says: the study tests the emulator of ``bpk run``."""
    if dataset.source_design is None:
        return None
    return int(source_runs_at(dataset.validation_points.design, dataset.source_design).any(axis=1).sum())


def _available_memory() -> int | None:
    """Bytes of memory available to new processes (Linux); None where that is not known."""
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return None
    return next((1024 * int(line.split()[1]) for line in text.splitlines() if line.startswith("MemAvailable:")), None)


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
    point: np.ndarray | None = None,
) -> tuple[Problem, np.ndarray]:
    """The analysis of one mock, and its truth (all parameters, in parameters.yaml order).

    ``target``: the mock's simulated data and their noise covariance, when they do not come from the
    design point's values (held-out banks, :meth:`BankHoldout.target`); their noise is independent
    of the emulator's training noise.  ``emulator_inflation`` multiplies the emulator covariance in
    the mock's likelihood.  ``point``: the emulated truth, when it is not design point
    ``row`` (a validation point, whose ``target`` is then required).
    """
    if point is not None and target is None:
        raise ValueError("a mock at a point other than a design point needs its target (data and noise covariance)")
    prior = Prior.from_parameters(dataset.parameters)
    truth = np.empty(dataset.n_parameter)
    truth[dataset.emulated_index] = dataset.design[row] if point is None else point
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
        emulator = make_emulator(settings, seed=seed).fit(training, output_scale)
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
    if dataset.noise_from_banks and remaining < MIN_REPLICATES:
        caveats.append(
            f"each mock's emulator estimates the noise from {remaining} banks (below {MIN_REPLICATES}), fewer than "
            f"the analysis's {holdout.n_banks}: it is more overconfident than the analysis's emulator, so the study "
            "is pessimistic" + (" (the analysis itself also has too few)" if holdout.n_banks < MIN_REPLICATES else "")
        )
    source = {}
    if dataset.source_design is not None:
        source["source_banks"] = (
            "the same banks are held out of the source runs, in case the two fidelities share random numbers"
            if dataset.paired_source_banks is not None else
            "the source runs keep all their banks, and their noise is taken as independent of the target's: they do "
            f"not come as {holdout.n_banks} banks, so none can be matched to the held-out ones")
    return {
        "n_banks": holdout.n_banks,
        "banks_per_mock": holdout.size,
        "automatic": automatic,
        "groups": [list(g) for g in holdout.groups],
        "training_noise": "re-estimated from the other banks" if dataset.noise_from_banks
        else "the supplied noise times sqrt(B / (B - g))",
        "mock_noise_variance_over_measurement": {"median": median, "max": float(ratios.max())},
        **source,
        "caveats": caveats,
        "note": "mock data = mean of the held-out banks at the design point; its noise is independent of the "
        "emulator's training noise, unlike real data it is not zero, and the likelihood includes it",
    }


def _ignored_message(record: ClosureRecord) -> str:
    mock_noise = (None if record.bank_info is None
                  else record.bank_info["mock_noise_variance_over_measurement"]["median"])
    return ignored_noise_message(record.ignored_noise, mock_noise,
                                 validation_points=record.config.closure.truths == "validation_points")


def _mock_seeds(seed: int, n_mocks: int) -> list[np.ndarray]:
    """Per mock: (data, walkers, emcee) seeds, independent of how the mocks are scheduled."""
    return [child.generate_state(3) for child in np.random.SeedSequence([seed, 2]).spawn(n_mocks)]


def _run_mock(dataset, emulators, inflations, settings, emulator_uncertainty, holdout, validation,
              task) -> dict[str, Any]:
    """Analyse one mock; returns its summary row.  ``row`` indexes the design points, or with
    ``validation`` (closure.truths: validation_points) the validation points."""
    index, row, fold, group, seeds = task
    start = time.perf_counter()
    point = None
    if validation is not None:
        target, point = (validation.simulations[row], validation.noise_cov[row]), validation.design[row]
    else:
        target = None if group < 0 else holdout.target(dataset, group, row)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem, truth = mock_problem(dataset, emulators[(fold, group)], row, np.random.default_rng(int(seeds[0])),
                                      emulator_uncertainty, target, inflations[(fold, group)], point)
        try:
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
                interruptible=True,
            )
        except RunInterrupted as error:  # without what it says about the chain file, which a mock has not
            raise RunInterrupted(str(error).partition(":")[0]) from None
        samples = result.flat_samples()
        hpd = truth_credible_level(problem, result, truth)["hpd_level_of_truth"]
        simulated = dataset.simulations[row] if target is None else target[0]
        linear = linear_check(problem, dataset, truth, simulated, np.random.default_rng([int(seeds[0]), 11]))
    mean, sd = samples.mean(axis=0), samples.std(axis=0)
    diag = result.diagnostics
    out: dict[str, Any] = {"mock": index, "design_id": dataset.design_ids[row] if validation is None
                           else validation.ids[row], "fold": fold}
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


@dataclass(frozen=True)
class Linearization:
    """A mock analysis linearized at its truth, without the prior (:func:`_linearized`)."""

    mean: np.ndarray  # (m,) the prediction there
    factors: np.ndarray  # (m,) the scale factors
    sigma: np.ndarray  # (m, m) the likelihood covariance
    jacobian: np.ndarray  # (m, D) d prediction / d parameter
    weighted: np.ndarray  # (D, m) J^T Sigma^-1
    fisher: np.ndarray  # (D, D) F = J^T Sigma^-1 J
    covariance: np.ndarray  # (D, D) P, a generalized inverse of F
    estimator: np.ndarray  # (D, m) A = P J^T Sigma^-1: the estimate moves by A times a data error
    rank: int  # directions of the parameters the data constrain


def _linearized(problem: Problem, dataset: Dataset, truth: np.ndarray) -> Linearization:
    """The mock's estimate linearized at the truth: the prediction and likelihood covariance Sigma there, the
    Fisher matrix F = J^T Sigma^-1 J (J by central differences) and its pseudo-inverse.  The directions the
    data constrain, and the pseudo-inverse, are found with the parameters in units of their prior widths, so
    they do not depend on the parameters' units.

    The step is LINEAR_STEP times the prior's central 95 % width; for a scale parameter at most
    LINEAR_STEP times the truth, so that it stays positive."""
    D = len(truth)
    prediction = problem.predict(truth[None])
    mu, S = prediction.mean[0], prediction.cov[0]
    factors = problem.scale_factors(truth[None])[0]
    widths = np.array([p.prior.ppf(0.975) - p.prior.ppf(0.025) for p in dataset.parameters], dtype=float)
    h = LINEAR_STEP * widths
    scale = problem.scale_index
    h[scale] = LINEAR_STEP * np.minimum(widths[scale], truth[scale])
    shifted = problem.predict(np.concatenate([truth + np.diag(h), truth - np.diag(h)])).mean
    J = ((shifted[:D] - shifted[D:]) / (2 * h)[:, None]).T
    sigma = np.asarray(problem.measurement_cov) + S
    sd = np.sqrt(np.diag(sigma))  # each observable in units of its own, so that the rounding does not depend on them
    correlation, scaled = sigma / np.outer(sd, sd), J / sd[:, None]
    weighted = scaled.T @ np.linalg.inv(correlation) / sd
    _, s, Vt = whitened_svd(np.linalg.cholesky(correlation), scaled * widths)
    root = widths[:, None] * Vt.T / s
    P = root @ root.T
    return Linearization(mean=mu, factors=factors, sigma=sigma, jacobian=J, weighted=weighted, fisher=weighted @ J,
                         covariance=P, estimator=P @ weighted, rank=len(s))


def linear_check(problem: Problem, dataset: Dataset, truth: np.ndarray, simulated: np.ndarray,
                 rng: np.random.Generator) -> dict[str, float]:
    """The mock's error, linearized at the truth, split into the model's part and the measurement draw's
    part.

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
    names = dataset.parameter_names
    lin = _linearized(problem, dataset, truth)
    F, P, A, rank = lin.fisher, lin.covariance, lin.estimator, lin.rank
    C = np.asarray(dataset.measurement_cov)
    model_cov = lin.sigma - C
    d_model = A @ (lin.factors * simulated - lin.mean)
    d_meas = A @ (problem.data - lin.factors * simulated)
    var = np.diag(P)
    v_model = np.diag(A @ model_cov @ A.T)
    out: dict[str, float] = {}
    for j, name in enumerate(names):
        ok = var[j] > 0
        out[f"linear_z_{name}"] = float((d_model[j] + d_meas[j]) / np.sqrt(var[j])) if ok else np.nan
        out[f"linear_model_z_{name}"] = float(d_model[j] / np.sqrt(v_model[j])) if v_model[j] > 0 else np.nan
        out[f"linear_model_share_{name}"] = float(v_model[j] / var[j]) if ok else np.nan
        out[f"linear_z2_averaged_{name}"] = float(1 - v_model[j] / var[j] + d_model[j] ** 2 / var[j]) if ok else np.nan
    total = d_model + d_meas
    out["linear_rank"] = rank
    out["linear_joint_chi2"] = float(total @ F @ total)
    draws = d_model[None] + (A @ np.linalg.cholesky(C) @ rng.standard_normal((len(C), LINEAR_DRAWS))).T
    chi2 = np.einsum("ij,jk,ik->i", draws, F, draws)
    for level in LEVELS:
        out[f"linear_joint_coverage_{level}"] = float(np.mean(chi2 < stats.chi2.ppf(level, rank))) if rank else np.nan
    return out


def linear_summary(mocks: pd.DataFrame, parameter_names: tuple[str, ...]) -> dict[str, Any] | None:
    """The linear check over the mocks: per parameter the RMS z of this closure's draws and with the
    measurement draw averaged out, the model part's RMS z and median share; joint coverage of this closure's
    draws and averaged over the draws.  Every mock counts equally, except in the RMS z of the sampled
    posteriors, which is weighted with the prior as the calibration is."""
    if f"linear_z_{parameter_names[0]}" not in mocks:
        return None

    def rms(values, weights=None) -> float | None:
        values = np.asarray(values, dtype=float)
        known = np.isfinite(values)
        weights = known.astype(float) if weights is None else np.where(known, weights, 0.0)
        return float(np.sqrt(np.average(np.where(known, values, 0.0) ** 2, weights=weights))) if weights.any() else None

    weights, _ = _weights(mocks)

    parameters = {}
    for name in parameter_names:
        z = (mocks[f"mean_{name}"] - mocks[f"truth_{name}"]) / mocks[f"sd_{name}"]
        averaged = mocks[f"linear_z2_averaged_{name}"].to_numpy(dtype=float)
        share = mocks[f"linear_model_share_{name}"].to_numpy(dtype=float)
        parameters[name] = {
            "rms_z_sampled": rms(z, weights),
            "rms_z_linear": rms(mocks[f"linear_z_{name}"]),
            "rms_z_linear_measurement_averaged": (float(np.sqrt(np.nanmean(averaged)))
                                                  if np.isfinite(averaged).any() else None),
            "rms_z_model_part": rms(mocks[f"linear_model_z_{name}"]),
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
        "above 1 means the emulator covariance understates the error along that parameter's direction. Every mock "
        "counts equally" + ("" if weights is None else ", except in rms_z_sampled, which is prior-weighted"),
    }


def shared_error_correlation(dataset: Dataset, emulator, inflation: float, emulator_uncertainty: bool,
                             mocks: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of the validation-point mocks' standardized errors, (n, D, n, D), in the linear model of
    :func:`linear_check` with the prior added, and the errors' standard deviations there in units of the
    prior's, (n, D).

    ``mocks``: (validation point row, the mock's seeds) in mock order.  One emulator predicts every mock,
    so their emulator errors are correlated (:meth:`PCAGPEmulator.joint_covariance`, times the inflation
    factor and each mock's scale factors); the measurement draws and the points' own simulation noise are
    independent between mocks.  With L the prior's precision (diagonal) and P_i = (F_i + L)^-1, mock i's
    posterior mean moves by A_i = P_i J_i^T Sigma_i^-1 times its data error and by P_i L times the distance
    of the prior mean from its truth (covariance P_i L P_i, truths being spread as the prior), so the errors of
    mocks i and j covary as A_i Cov(e_i, e_j) A_j^T, plus P_i L P_i for i = j; divided by their standard
    deviations this is the correlation of z = (estimate - truth) / sd between mocks and parameters.  Without
    the prior, a direction the data leave to it (fewer PCA components than parameters) would be given the
    tiny error the data allow in the other directions, and calibrated mocks would look biased.  Without the
    emulator uncertainty in the likelihood the emulator's error is still shared: it is counted the same way.
    """
    points = dataset.validation_points
    rows = [row for row, _ in mocks]
    prior_sd = np.array([p.prior.sd for p in dataset.parameters], dtype=float)
    A, factors, own, prior_part = [], [], [], []
    for row, seeds in mocks:
        problem, truth = mock_problem(dataset, emulator, row, np.random.default_rng(int(seeds[0])),
                                      emulator_uncertainty, (points.simulations[row], points.noise_cov[row]),
                                      inflation, points.design[row])
        lin = _linearized(problem, dataset, truth)
        # (F + L)^-1 with the parameters in units of their prior sd, where L is the identity.
        unit = np.linalg.inv(prior_sd[:, None] * lin.fisher * prior_sd + np.eye(len(prior_sd)))
        A.append(prior_sd[:, None] * unit @ (prior_sd[:, None] * lin.weighted))
        prior_part.append(prior_sd[:, None] * (unit @ unit) * prior_sd)
        factors.append(lin.factors)
        own.append(np.asarray(problem.measurement_cov))  # measurement + the point's own noise, scaled
    A, factors = np.array(A), np.array(factors)
    scale = inflation if emulator_uncertainty else 1.0
    cov = scale * emulator.joint_covariance(points.design[rows])
    cov *= factors[:, :, None, None] * factors[None, None, :, :]
    index = np.arange(len(rows))
    cov[index, :, index, :] += np.array(own)
    z = np.einsum("ikm,imjn,jln->ikjl", A, cov, A, optimize=True)
    z[index, :, index, :] += np.array(prior_part)
    n, D = A.shape[:2]
    flat = z.reshape(n * D, n * D)
    sd = np.sqrt(np.clip(np.diag(flat), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = flat / np.outer(sd, sd)
    corr[~np.isfinite(corr)] = np.nan
    return (0.5 * (corr + corr.T)).reshape(n, D, n, D), sd.reshape(n, D) / prior_sd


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


def _shared_verdict(bias: dict, spread: dict, alpha: float) -> str:
    if bias["p_value"] is None:
        return "not tested (no mock has a defined standardized error for this parameter)"
    parts = []
    if bias["p_value"] < alpha:
        parts.append("biased (posterior means " + ("above" if bias["mean"] > 0 else "below") + " the truths)")
    if spread["p_value"] is not None and spread["p_value"] < alpha:
        parts.append("overconfident (truth too often in the tails)" if spread["mean"] > spread["expected"]
                     else "underconfident (truth too often near the centre)")
    return "; ".join(parts) or "consistent with calibration"


def shared_error_tests(z: np.ndarray, correlation: np.ndarray, weights: np.ndarray | None,
                       parameter_names: tuple[str, ...], alpha: float,
                       sds: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """Bias and spread of the mocks' standardized errors z = (posterior mean - truth) / sd, (n, D), when the
    mocks share the emulator's error.

    ``correlation`` (:func:`shared_error_correlation`) is that of z between mocks and parameters under
    calibration.  Per parameter, with the mock weights w (summing to 1) and R its (n, n) block: the mean
    sum w_i z_i has variance w^T R w (1 / that is the effective number of mocks), and sum w_i z_i^2 has
    mean sum w_i R_ii = 1 and variance 2 tr((W R)^2), referred to a scaled chi-squared (Satterthwaite).
    Joint: the vector of the mean errors against its covariance, chi-squared with its rank.  All two-sided.
    ``sds``: the mocks' posterior standard deviations and the linearized ones, (n, D) each, in units of the
    prior's.  The joint test needs them: a combination of the parameters that the data fix much better than
    each of them has a tiny error only if the errors are in one unit for all mocks.  Divided by each mock's own
    sd, which a prior bound can shorten to half the linearized one, the errors no longer cancel, and healthy
    mocks look biased.  Without ``sds`` they are taken to be the same for all mocks.
    A mock whose z or its variance is undefined for a parameter is left out of that parameter's tests
    (``mocks_left_out``); the others' weights are renormalized.
    """
    n, D = z.shape
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
    defined = np.isfinite(z) & np.isfinite(np.einsum("ikik->ik", correlation))
    W = np.where(defined, w[:, None], 0.0)
    total = W.sum(axis=0)
    W = np.divide(W, total, out=np.zeros_like(W), where=total > 0)  # (n, D), columns sum to 1
    z = np.where(defined, z, 0.0)
    correlation = np.where(defined[:, :, None, None] & defined[None, None], correlation, 0.0)

    def fmt(x):
        return None if x is None or not np.isfinite(x) else float(x)

    parameters: dict[str, Any] = {}
    usable = []
    for k, name in enumerate(parameter_names):
        R, w = correlation[:, k, :, k], W[:, k]
        bias = {"mean": None, "standard_error": None, "z": None, "p_value": None, "effective_mocks": None}
        spread = {"mean": None, "expected": 1.0, "p_value": None, "degrees_of_freedom": None}
        if total[k] > 0:
            usable.append(k)
            bias["mean"], spread["mean"] = float(w @ z[:, k]), float(w @ z[:, k] ** 2)
            var = float(w @ R @ w)
            bias.update(standard_error=float(np.sqrt(var)), z=bias["mean"] / np.sqrt(var),
                        p_value=float(2 * stats.norm.sf(abs(bias["mean"]) / np.sqrt(var))),
                        effective_mocks=1.0 / var)
            WR = w[:, None] * R
            expected, variance = float(np.trace(WR)), float(2 * np.trace(WR @ WR))
            c, dof = variance / (2 * expected), 2 * expected**2 / variance
            low = stats.chi2.cdf(spread["mean"] / c, dof)
            spread.update(expected=expected, p_value=float(min(1.0, 2 * min(low, 1 - low))), degrees_of_freedom=dof)
        parameters[name] = {"bias": {k2: fmt(v) for k2, v in bias.items()},
                            "spread": {k2: fmt(v) for k2, v in spread.items()},
                            "mocks_left_out": int(n - defined[:, k].sum())}
        parameters[name]["verdict"] = _shared_verdict(parameters[name]["bias"], parameters[name]["spread"], alpha)
    joint: dict[str, Any] = {"chi2": None, "dof": 0, "p_value": None}
    if usable:
        own, linear = (W, W) if sds is None else (np.where(W > 0, W * sd, 0.0) for sd in sds)
        m = np.einsum("ik,ik->k", own[:, usable], z[:, usable])
        V = np.einsum("ik,ikjl,jl->kl", linear[:, usable], correlation[:, usable][:, :, :, usable], linear[:, usable])
        rank = int(np.linalg.matrix_rank(V, hermitian=True))
        chi2 = float(m @ np.linalg.pinv(V, hermitian=True) @ m)
        joint = {"chi2": chi2, "dof": rank, "p_value": float(stats.chi2.sf(chi2, rank)) if rank else None}
    joint["verdict"] = ("not tested (no parameter with a defined linearized error)" if joint["p_value"] is None
                        else "biased (the mean errors, jointly)" if joint["p_value"] < alpha
                        else "consistent with calibration")
    return {
        "parameters": parameters,
        "joint": joint,
        "significance": alpha,
        "method": "z = (posterior mean - truth) / sd per mock; its correlation between mocks and parameters from "
        "the linearized analyses (prior included) with the emulator's covariance between the validation points (times the applied "
        "factor) and independent measurement and simulation noise. Per parameter: the mean of z (bias) and of z^2 "
        "(spread; Satterthwaite chi-squared) against a calibrated analysis with that correlation; joint: the mean "
        "errors, in units of the prior sds, chi-squared. Two-sided, Bonferroni-corrected",
    }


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


def design_evenness(dataset: Dataset, points: np.ndarray | None = None) -> dict[str, float]:
    """KS p-value, per emulated parameter, that the design values inside the prior are spread evenly
    between their smallest and largest value.  Distinct values are tested, so the repeated levels of
    a grid or factorial design count once.

    The prior weights assume an evenly spread design (Latin hypercube or similar).  A design drawn
    from a non-uniform prior fails this test; then the weights would count the prior twice.
    ``points``: test these (validation points, all inside the prior) instead of the design.
    """
    design = dataset.design[_inside_prior(dataset)] if points is None else np.asarray(points)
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
    mocks: pd.DataFrame, parameter_names: tuple[str, ...], design_evenness_p: dict[str, float] | None = None,
    note: str | None = None, shared_correlation: np.ndarray | None = None, truths: str = "design points",
    shared_sds: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Coverage, uniformity tests and bias over the mocks (prior-weighted if ``prior_weight`` varies).

    ``design_evenness_p`` (from :func:`design_evenness`) is checked when the mocks are weighted.
    ``shared_correlation`` (:func:`shared_error_correlation`): the mocks share one emulator's error, so
    the verdicts come from :func:`shared_error_tests` (``shared_sds``: its ``sds``); the coverages, binomial
    bands and uniformity tests assume independent mocks and are reported without verdicts.
    ``truths``: what the mock truths are, for the texts ("design points" or "validation points").
    """
    n = len(mocks)
    w, n_eff = _weights(mocks)
    n_band = n if w is None else max(1, round(n_eff))
    alpha = UNIFORMITY_ALPHA / (len(parameter_names) + 1)
    shared = None
    if shared_correlation is not None:
        z_all = np.column_stack([((mocks[f"mean_{p}"] - mocks[f"truth_{p}"]) / mocks[f"sd_{p}"]).to_numpy()
                                 for p in parameter_names])
        shared = shared_error_tests(z_all, shared_correlation, w, parameter_names,
                                    UNIFORMITY_ALPHA / (2 * len(parameter_names) + 1), shared_sds)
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
    if shared is None:
        flags = [f"{name}: {info['verdict']} (uniformity p = {info['uniformity_p_value']:.2g})"
                 for name, info in quantities.items() if info["verdict"] != "consistent with calibration"]
    else:
        # The uniformity verdicts assume independent mocks; the shared-error tests replace them.
        flags = []
        for name, info in quantities.items():
            test = shared["joint"] if name == "joint" else shared["parameters"][name]
            info["uniformity_verdict"] = info["verdict"]
            info["verdict"] = test["verdict"]
            if name != "joint":
                info["bias_standard_error_independent_mocks"] = info["bias_standard_error"]
                info["bias_standard_error"] = test["bias"]["standard_error"]
                info["shared_error"] = test
                detail = (f"bias z = {test['bias']['z']:+.2f}, mean z^2 = {test['spread']['mean']:.2f}, "
                          f"{test['bias']['effective_mocks']:.1f} effective mocks"
                          if test["bias"]["z"] is not None else "")
            else:
                info["shared_error"] = test
                detail = (f"chi2 of the mean errors {test['chi2']:.1f} on {test['dof']}"
                          if test["chi2"] is not None else "")
            left_out = test.get("mocks_left_out", 0)
            if test["verdict"].startswith("not tested"):
                flags.append(f"{name}: {test['verdict']}")
            elif left_out:
                flags.append(f"{name}: {left_out} of {n} mocks left out of its shared-error test (their standardized "
                             "error is undefined)")
            if test["verdict"] != "consistent with calibration" and not test["verdict"].startswith("not tested"):
                flags.append(f"{name}: {test['verdict']} (shared-error test; {detail})")
    flagged = int((mocks["n_flags"] > 0).sum())
    if flagged:
        flags.append(f"{flagged} of {n} mock analyses raised sampler flags; their posteriors may be unreliable")
    if w is not None and n_eff < n / 3:
        flags.append(f"the prior weights leave {n_eff:.0f} effective mocks of {n}: the {truths} cover the prior's "
                     "bulk sparsely, so only gross miscalibration is detectable there")
    uneven = []
    if w is not None and design_evenness_p:
        uneven = [name for name, p in design_evenness_p.items() if p < DESIGN_EVENNESS_P_MIN]
        if uneven:
            flags.append(
                f"the {truths} of {', '.join(uneven)} are not spread evenly (KS p < {DESIGN_EVENNESS_P_MIN:g}); "
                "the prior weights assume evenly spread points (Latin hypercube or similar), so the weighted "
                "calibration may be wrong (points drawn from the prior itself would be counted twice)"
            )
    weighting = None if w is None else {
        "method": f"each mock weighted by the prior density of its emulated truth (truths are {truths}, not "
                  "prior draws); coverage, bias and rank tests are weighted, bands and tests use the effective "
                  "number of mocks",
        "assumption": f"the {truths} are spread evenly over the prior's range (Latin hypercube or similar)",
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
        f"levels; Bonferroni-corrected significance {alpha:.3g} (family-wise {UNIFORMITY_ALPHA})"
        + ("; not used for the verdicts here, as it assumes independent mocks" if shared is not None else ""),
        "shared_error_test": None if shared is None else {k: v for k, v in shared.items()
                                                          if k in ("significance", "method")},
        "mocks_with_sampler_flags": flagged,
        "flags": flags,
        "note": note or "mock truths are held-out design points (not prior draws), so this checks calibration "
        "where the design has support; with few mocks only gross miscalibration is detectable",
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
        # Of the analysis's validation, the study repeats at most the folds behind the inflation factor.
        folds = (config.closure.truths == "validation_points"
                 and config.likelihood.emulator_inflation == "cross_validated")
        summary = preflight(config, dataset, fitted=("folds",) if folds else ())
        n_mocks, settings = closure_preflight(config, dataset, mocks)
        if mocks is not None:  # the archived configuration repeats this study
            config = config.model_copy(update={"closure": config.closure.model_copy(update={"mocks": n_mocks})})
        held_out_banks = 0 if config.closure.truths == "validation_points" else resolve_held_out_banks(config, dataset)

    run_dir = create_run_directory(config.output_root / f"{config.run.name}-closure")
    record = ClosureRecord(run_dir=run_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                           preflight=summary, started=started, n_mocks=n_mocks, jobs=jobs,
                           inference_settings=settings)
    if held_out_banks:
        record.bank_holdout = BankHoldout.plan(dataset.bank_values.replicates.shape[2], held_out_banks,
                                               record.seeds["closure"])
    with _study(record, "closure study", "bpk closure", caught):
        logger.info("closure run directory: %s", run_dir)
        _execute(record)
    logger.info("closure study completed: %s", run_dir)
    return record


def _warn_inflation_limit(info: dict[str, Any]) -> None:
    """Warn when cross-validated factors stopped at the largest one searched: more may be needed."""
    limited = sum(inflation_limit(e["estimate"]) == "upper" for e in info["emulators"])
    if limited:
        warnings.warn(
            f"closure: the cross-validated inflation factor of {limited} of {len(info['emulators'])} emulator(s) stopped "
            f"at the largest one searched ({INFLATION_BRACKET[1]:g}); the factor applied may be too small. A few wrong or "
            "badly emulated design runs can cause this", PocketknifeWarning, stacklevel=2)


def _fold_emulators(record: ClosureRecord) -> tuple[dict, dict]:
    """Design-point mocks: plan the folds (and held-out bank groups), fit one emulator per fold x group
    (with its nested inflation factor); returns the emulators and factors by (fold, group)."""
    config, dataset, run_dir = record.config, record.dataset, record.run_dir
    seed = record.seeds["closure"]
    settings = config.emulator.settings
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
        if dataset.source_design is not None:
            left = [data.source.n_design for _, _, data, _, _ in fits]
            record.source_runs = (min(left), max(left))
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
            _warn_inflation_limit(record.inflation)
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

    return emulators, inflations


def _validation_emulator(record: ClosureRecord) -> tuple[dict, dict]:
    """Validation-point mocks: the emulator `bpk run` fits on all design points, with the same
    seeds and factor, and the joint check at the validation points; returns the emulator and factor under
    the key (-1, -1)."""
    config, dataset, run_dir = record.config, record.dataset, record.run_dir
    seed = record.seeds["closure"]
    settings = config.emulator.settings
    points = dataset.validation_points
    with _stage(record, "emulator"):
        record.folds = plan_validation_points(dataset, record.n_mocks, seed)
        output_scale = output_scale_for(settings, dataset.measurement_cov)
        setting = config.likelihood.emulator_inflation
        nested = None
        if setting == "cross_validated":
            nested = {"folds": record.preflight["cross_validation_folds"], "split_seed": config.validation.seed,
                      "fit_seed": record.seeds["cross_validation"], "measurement_cov": dataset.measurement_cov,
                      "scale_powers": dataset.scale_powers}
        [(emulator, estimate)] = _fit_emulators(
            [(settings, record.seeds["emulator_final"], dataset.training_data(), output_scale, nested)], 1)
        applied = applied_emulator_inflation(setting, None if setting != "cross_validated"
                                             else {"emulator_inflation": {"factor": estimate}})
        logger.info("emulator fitted on all %d design points%s", dataset.n_design,
                    "" if dataset.source_design is None else f" and {dataset.n_source} source runs")
        if setting != "none":
            record.inflation = {
                "setting": setting,
                "emulators": [{"fold": -1, "bank_group": -1, "estimate": estimate, "applied": applied}],
                "note": "factor on the full-design emulator's covariance in the mock likelihoods"
                + ("; estimated by cross-validating the design points as `bpk run` does, clipped at 1"
                   if setting == "cross_validated" else ""),
            }
            _write_json(run_dir / "closure" / "emulator_inflation.json", record.inflation)
            _warn_inflation_limit(record.inflation)
        if dataset.simulation_noise_factor is not None and not config.likelihood.emulator_uncertainty:
            rows = record.folds.index[record.folds["mock"] >= 0]
            covs = emulator.noise_covariance(points.design[rows])
            record.ignored_noise = ignored_noise_error(np.asarray(covs), dataset.measurement_cov,
                                                       dataset.observable_ids)
            _write_json(run_dir / "closure" / "ignored_shared_noise_error.json", record.ignored_noise)
            warnings.warn(f"closure: {_ignored_message(record)}", PocketknifeWarning, stacklevel=1)
    with _stage(record, "validation_points"):
        # Without the emulator uncertainty the likelihood gives the emulator covariance factor 0.
        in_likelihood = applied if config.likelihood.emulator_uncertainty else 0.0
        record.point_check = validation_point_check(emulator, dataset, in_likelihood)
        if dataset.source_design is not None:
            record.point_check["points_with_source_run"] = _points_with_source_runs(dataset)
        table = pd.DataFrame(record.point_check["points"])
        table.insert(1, "mock", record.folds["mock"].to_numpy())
        table.to_csv(run_dir / "closure" / "validation_points.csv", index=False)
        _write_json(run_dir / "closure" / "validation_check.json",
                    {k: v for k, v in record.point_check.items() if k != "points"})
        joint = record.point_check["joint"]
        logger.info("validation points: joint chi2 %.1f vs %.1f expected; factor needed %s",
                    joint["chi2_observed"], joint["chi2_expected"], inflation_text(joint["factor"], ".2f"))
    return {(-1, -1): emulator}, {(-1, -1): applied}


def _write_mocks(path: Path, mocks: pd.DataFrame) -> None:
    with replacing(path) as partial:
        mocks.to_csv(partial, index=False)


def _execute(record: ClosureRecord) -> None:
    config, dataset, run_dir = record.config, record.dataset, record.run_dir
    seed = record.seeds["closure"]

    with _stage(record, "archive"):
        _archive_inputs(record)
        (run_dir / "closure").mkdir()

    if config.closure.truths == "validation_points":
        emulators, inflations = _validation_emulator(record)
    else:
        emulators, inflations = _fold_emulators(record)
    holdout = record.bank_holdout
    validation = dataset.validation_points if config.closure.truths == "validation_points" else None

    with _stage(record, "mocks"):
        chosen = record.folds[record.folds["mock"] >= 0].sort_values("mock")
        seeds = _mock_seeds(seed, record.n_mocks)
        tasks = [(int(r.mock), int(i), int(r.fold), int(r.bank_group), seeds[int(r.mock)]) for i, r in chosen.iterrows()]
        shared = (dataset, emulators, inflations, record.inference_settings, config.likelihood.emulator_uncertainty,
                  holdout, validation)
        rows: list[dict[str, Any]] = []
        mocks_csv = run_dir / "closure" / "mocks.csv"

        if record.jobs == 1:
            finished = (_run_mock(*shared, task) for task in tasks)
        else:
            # joblib's loky workers never re-run the caller's __main__ and fail loudly if a worker dies.  Each mock
            # comes back as soon as it is done, and gets only the emulator it uses (fold, held-out bank group).
            finished = Parallel(n_jobs=record.jobs, backend="loky", return_as="generator_unordered")(
                delayed(_run_mock)(dataset, {task[2:4]: emulators[task[2:4]]}, {task[2:4]: inflations[task[2:4]]},
                                   *shared[3:], task) for task in tasks)
        for row in finished:  # written one by one, so that a study that fails or is stopped leaves the mocks it has
            rows.append(row)
            rows.sort(key=lambda row: row["mock"])
            _write_mocks(mocks_csv, pd.DataFrame(rows))
            logger.info("mock %d/%d done", len(rows), len(tasks))
        record.mocks = pd.DataFrame(rows)
        truths = record.mocks[[f"truth_{name}" for name in dataset.parameter_names]].to_numpy()
        record.mocks["prior_weight"] = prior_weights(dataset, truths)
        _write_mocks(mocks_csv, record.mocks)

    with _stage(record, "calibration"):
        if validation is None:
            record.calibration = calibration_summary(record.mocks, dataset.parameter_names, design_evenness(dataset))
        else:
            correlation, linearized_sd = shared_error_correlation(
                dataset, emulators[(-1, -1)], inflations[(-1, -1)], config.likelihood.emulator_uncertainty,
                [(row, mock_seeds) for _, row, _, _, mock_seeds in tasks])
            own_sd = np.column_stack([record.mocks[f"sd_{p.name}"] / p.prior.sd for p in dataset.parameters])
            record.calibration = calibration_summary(
                record.mocks, dataset.parameter_names, design_evenness(dataset, validation.design),
                note="mock truths are validation points, simulated apart from the design; all mocks are emulated by "
                "one emulator and share its error, so the coverages scatter more than the binomial bands and the "
                "uniformity tests assume an independence the mocks lack. The verdicts come from the shared-error "
                "tests, which take the mocks' correlation from the emulator's covariance between the points"
                + ("; the joint check at the validation points tests that covariance (`closure/validation_check.json`)"
                   if emulators[-1, -1].gives_covariance_between_points else
                   ". THIS EMULATOR GIVES NO SUCH COVARIANCE: its errors at different points are taken as independent, "
                   "so a verdict of bias or overconfidence can come from one shared error"),
                shared_correlation=correlation, truths="validation points", shared_sds=(own_sd, linearized_sd))
            record.calibration["flags"] = record.point_check["flags"] + record.calibration["flags"]
        record.calibration["linear"] = linear_summary(record.mocks, dataset.parameter_names)
        _write_json(run_dir / "closure" / "calibration.json", record.calibration)
        for flag in record.calibration["flags"]:
            warnings.warn(f"closure: {flag}", PocketknifeWarning, stacklevel=1)

    with _stage(record, "report"):
        figures = [drawn(plot_coverage, record, run_dir / "figures" / "closure_coverage.png"),
                   drawn(plot_ranks, record, run_dir / "figures" / "closure_ranks.png")]
        record.figures = [name for name in figures if name is not None]
    record.status = "completed"
    record.finished = _now()
    write_closure_summary(record)
    if record.calibration["flags"] and config.closure.on_diagnostic_flags == "fail":
        record.failed_stage = "calibration"  # raised after the report, but this is what failed
        raise CalibrationCheckError(
            "the closure study raised flags and closure.on_diagnostic_flags is 'fail': "
            + "; ".join(record.calibration["flags"]) + f". Results are in {run_dir}"
        )


# --------------------------------------------------------------------------- report


def _linear_lines(linear: dict[str, Any] | None, emulator_uncertainty: bool, weighted: bool = False) -> list[str]:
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
            "understates the error along that parameter's direction ("
            + ("see `likelihood.emulator_inflation`" if emulator_uncertainty else
               "expected here: `likelihood.emulator_uncertainty` is false, so the likelihood leaves it out") + ")."
            + (" 'RMS z sampled' is weighted with the prior, as the calibration above; in the other numbers every mock "
               "counts equally." if weighted else ""), "",
            markdown_table(pd.DataFrame(rows)), "",
            f"Joint coverage {levels} %: linear "
            + " / ".join(f"{v:.2f}" for v in joint["coverage_linear"].values())
            + "; measurement draws averaged out "
            + " / ".join(f"{v:.2f}" for v in joint["coverage_linear_measurement_averaged"].values()) + ".", ""]


def _inflation_text(record: ClosureRecord) -> str:
    info = record.inflation
    if info is None or not record.config.likelihood.emulator_uncertainty:
        return ""
    applied = [e["applied"] for e in info["emulators"]]
    if info["setting"] != "cross_validated":
        return f", its covariance multiplied by {applied[0]:.3g} (likelihood.emulator_inflation)"
    if record.point_check is not None:
        estimate = info["emulators"][0]["estimate"]
        return (f", its covariance multiplied by {applied[0]:.3g}, the factor cross-validated on the design as in "
                f"`bpk run` ({'' if estimate is None else 'estimate '}{inflation_text(estimate)}, applied at least 1)")
    estimates = [e["estimate"] for e in info["emulators"] if e["estimate"] is not None]
    spread = " to ".join(inflation_text(f(estimates), ".2f") for f in (min, max)) if estimates else "none"
    return (f", its covariance multiplied by each mock emulator's own cross-validated factor (estimates {spread}; "
            f"applied {min(applied):.2f}-{max(applied):.2f}, at least 1; `closure/emulator_inflation.json`)")


def plot_coverage(record: ClosureRecord, path: Path) -> str:
    """Observed against nominal coverage, per parameter and joint, with a 95% binomial band."""
    path.parent.mkdir(exist_ok=True)
    mocks, names = record.mocks, record.dataset.parameter_names
    w, n_eff = _weights(mocks)
    n = len(mocks) if w is None else max(1, round(n_eff))
    weights = np.ones(len(mocks)) if w is None else w
    grid = np.linspace(0.02, 0.98, 49)
    band = np.array([binomial_band(n, level) for level in grid])
    fig, ax = subplots(figsize=(5.2, 5))
    label = f"95% band ({n} calibrated mocks)" if w is None else f"95% band ({n} effective mocks, prior-weighted)"
    ax.fill_between(grid, band[:, 0], band[:, 1], color="0.88", label=label)
    ax.plot([0, 1], [0, 1], color="0.4", lw=1)
    styles = line_styles(names)
    for name in names:
        q = mocks[f"quantile_{name}"].to_numpy()
        ax.plot(grid, [np.average(np.abs(q - 0.5) < level / 2, weights=weights) for level in grid], lw=1.3,
                color=styles[name]["color"], label=legend_label(name))
    hpd = mocks["hpd_level"].to_numpy()
    ax.plot(grid, [np.average(hpd <= level, weights=weights) for level in grid], color="k", lw=2, ls="--",
            label="joint (HPD)")
    ax.set_xlabel("nominal credible level")
    ax.set_ylabel("fraction of mocks whose truth is inside")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Closure coverage (below the band: overconfident)", fontsize=9)
    return save(fig, path)


def plot_ranks(record: ClosureRecord, path: Path) -> str:
    """Histograms of the truth's marginal quantiles and joint HPD level (flat if calibrated)."""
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
    fig, axes = subplots(rows, cols, figsize=(3 * cols, 2.5 * rows), squeeze=False)
    for ax, column, title in zip(axes.ravel(), columns, titles):
        ax.axhspan(low, high, color="0.88")
        ax.axhline(expected, color="0.4", lw=1)
        ax.hist(mocks[column], bins=bins, range=(0, 1), histtype="step", lw=1.5, color="C0", weights=w)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 1)
    for ax in axes.ravel()[k:]:
        ax.axis("off")
    fig.suptitle("Quantile of the truth in its posterior (flat within the band if calibrated)", fontsize=9, y=1.04)
    return save(fig, path)


def _validation_intro(record: ClosureRecord) -> list[str]:
    """The opening of a validation-point closure summary: what the mocks are."""
    d, check = record.dataset, record.point_check
    scale = any(p.is_scale for p in d.parameters)
    lines = [
        f"{record.n_mocks} mocks from validation points ({check['n_points']} given), simulated apart from the "
        f"{d.n_design} {'design points' if d.source_design is None else 'target runs'} with random numbers of their "
        "own, all emulated by the emulator fitted on the whole design"
        + ("" if d.source_design is None else f" and the {d.n_source} source runs")
        + " (as `bpk run` fits it). Mock data: each point's simulated values"
        + (" times scale factors drawn from the prior" if scale else "")
        + " plus a draw from the measurement covariance; the likelihood adds the point's own simulation noise "
        "covariance, estimated from its replicates.",
    ]
    if not record.config.validation.refit_on_all_data:
        lines += ["", "**Note:** `validation.refit_on_all_data` is false, so `bpk run` uses the emulator fitted on "
                  "the holdout training points; this study tests the one fitted on all design points."]
    return lines


def _validation_check_lines(record: ClosureRecord) -> list[str]:
    """The joint emulator check at the validation points, for the summary."""
    from .report import _fmt, markdown_table

    check = record.point_check
    joint, independent = check["joint"], check["as_independent_points"]
    interval = joint["factor_interval"]
    factor = ("none (no emulator covariance along the parameter directions)" if interval is None else
              f"**{inflation_text(joint['factor'], '.2f')}** "
              f"(95 % interval {interval_text(interval['lower'], interval['upper'])})"
              + (f": {joint['no_estimate']}" if "no_estimate" in joint else ""))
    at = joint["at_applied_factor"]
    with_covariance = check["covariance_between_points"]
    lines = [
        "", "## Emulator check at the validation points", "",
        f"The residuals (simulated values - emulator prediction) projected on the {check['directions']} directions "
        "the parameters move the predictions in, over all points at once"
        + (", with the emulator's covariance between the points" if with_covariance else "")
        + ". Expected if the emulator's stated covariance is right; scale parameters at 1.", "",
        *([] if with_covariance else [
            "**This emulator gives no covariance between points:** its errors at different points are taken as "
            "independent. Points always share part of the emulator's error, so the numbers below overstate the "
            "evidence, and the interval is too narrow.", ""]),
        f"- Without inflation: chi2 {joint['chi2_observed']:.1f} against {joint['chi2_expected']:.1f} expected "
        f"(sd {joint['chi2_sd']:.1f}, excess z {_fmt(joint['excess_z'], 3)}).",
        f"- Factor on the emulator covariance that the points need: {factor}.",
        f"- At the factor the likelihood applies ({check['applied_factor']:.3g}"
        + ("; it leaves out the emulator uncertainty" if check["applied_factor"] == 0 else "")
        + f"): chi2 {at['chi2_observed']:.1f} "
        f"against {at['chi2_expected']:.1f} (excess z {_fmt(at['excess_z'], 3)}).",
        *([f"- Treated as independent points instead: chi2 {independent['chi2_observed']:.1f} against "
           f"{independent['chi2_expected']:.1f} (excess z {_fmt(independent['excess_z'], 3)}), factor "
           + inflation_text(independent["factor"], ".2f")
           + ". Points that share the emulator's error (always partly, much more with noise shared between design "
           "points) make this overstate the evidence; the joint numbers above are the test."]
          if with_covariance else []),
        f"- The points lie a median {check['nearest_design_distance_median']:.2f} from their nearest design point "
        f"(prior box scaled to the unit cube; design spacing {check['design_spacing_median']:.2f}).",
    ]
    with_source = check.get("points_with_source_run")
    if with_source is not None:
        lines.append(
            f"- {with_source} of the {check['n_points']} points also have a source run at the same parameters"
            + (", which the emulator is trained on: it knows more there than elsewhere, so these points do not "
               "represent the rest of the parameter space." if with_source else "."))
    rows = pd.DataFrame(check["points"])
    rows = rows.assign(ratio=rows["chi2_ratio"]).sort_values("ratio", ascending=False)
    shown = rows.head(10)
    table = pd.DataFrame({
        "point": shown["design_id"],
        "chi2": [f"{o:.1f}" for o in shown["chi2_observed"]],
        "expected": [f"{e:.1f}" for e in shown["chi2_expected"]],
        "ratio": [_fmt(r, 3) for r in shown["ratio"]],
        "nearest design point": [f"{x:.2f}" for x in shown["nearest_design_distance"]],
    })
    lines += ["", f"Points with the largest chi2 / expected ({len(shown)} of {len(rows)}; all in "
              "`closure/validation_points.csv`):", "", markdown_table(table), ""]
    return lines


def write_closure_summary(record: ClosureRecord) -> Path:
    from .report import _fmt, markdown_table

    d, cal, s = record.dataset, record.calibration, record.inference_settings
    lines = [f"# Closure study: {record.config.run.name}", ""]
    source = ""
    if record.source_runs is not None:
        from .multifidelity import nested_fraction

        fewest, most = record.source_runs
        if not nested_fraction(d.design, d.source_design)[0]:
            source = f", with all {d.n_source} source runs, none of them at a target run's parameters"
        elif record.config.validation.source_counterparts == "drop":
            source = (f", with {fewest if fewest == most else f'{fewest} to {most}'} of the {d.n_source} source runs: "
                      "those at held-out target points are dropped")
        else:
            source = f", with all {d.n_source} source runs, those at held-out target points included"
    if record.point_check is not None:
        lines += _validation_intro(record)
    else:
        lines.append(
            f"{cal['n_mocks']} mocks from held-out {'target runs' if source else 'design points'} "
            f"({int(record.folds['inside_prior'].sum())} of "
            f"{d.n_design} lie inside the prior), {record.config.closure.folds}-fold emulators "
            f"(each mock is emulated without its own fold{source}). Mock data: simulated outputs"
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
                  "have none." + (f" Source runs: {info['source_banks']}." if "source_banks" in info else "")]
        lines += [f"- **Caveat:** {caveat}." for caveat in info["caveats"]]
    if cal.get("weighting"):
        lines += ["", f"Prior weighting: the priors of the emulated parameters are not uniform, so each mock is "
                  f"weighted by the prior density at its truth; {cal['effective_mocks']:.1f} effective mocks "
                  f"(largest weight {cal['weighting']['max_weight']:.2f} x the mean). This assumes the "
                  + ("validation" if record.point_check is not None else "design")
                  + " points are spread evenly over the prior's range (Latin hypercube or similar)"
                  + (f"; they are not for {', '.join(cal['weighting']['uneven_parameters'])}, see the flags."
                     if cal["weighting"].get("uneven_parameters") else ".")]
    if record.point_check is not None:
        lines += _validation_check_lines(record)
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
        shared = info.get("shared_error")
        if shared is not None:
            spread = shared.get("spread")
            row["mean z^2"] = "" if spread is None or spread["mean"] is None else f"{spread['mean']:.2f}"
            effective = None if spread is None else shared["bias"]["effective_mocks"]
            row["effective mocks"] = (f"{effective:.1f}" if effective is not None else
                                      f"chi2 {shared['chi2']:.1f} / {shared['dof']}" if shared.get("chi2") is not None
                                      else "")
        row["verdict"] = info["verdict"]
        rows.append(row)
    test = cal.get("shared_error_test")
    lines.append("Coverage = fraction of mocks whose truth is inside the central (marginal) or highest-density "
                 "(joint) credible region; brackets: 95% range for calibrated posteriors"
                 + (" if the mocks were independent." if test else "."))
    lines += ["", markdown_table(pd.DataFrame(rows)), ""]
    if test:
        lines += [
            "The mocks share the emulator's error, so their errors are correlated: the verdicts come from the "
            "shared-error tests, not from the coverages or the uniformity tests. Per parameter, z = (posterior mean - "
            "truth) / sd; 'mean bias / sd' has the standard error with that correlation, 'mean z^2' should be near 1, "
            "and 'effective mocks' is what the mocks are worth for the bias (the joint row: chi2 of the mean errors "
            f"of all parameters, on its rank). Two-sided, significance {test['significance']:.2g} each.", ""]
    lines.append(f"Uniformity test: {cal['uniformity_test']}.")
    lines.append("")
    if cal["flags"]:
        lines += ["**Flags:**", ""] + [f"- {flag}" for flag in cal["flags"]] + [""]
    else:
        lines += ["No calibration flags.", ""]
    lines.append(f"Note: {cal['note']}.")
    lines += _linear_lines(cal.get("linear"), record.config.likelihood.emulator_uncertainty, bool(cal.get("weighting")))
    timing = record.mocks["seconds"]
    lines += ["", "## Mock analyses", "",
              f"Median autocorrelation time (max over parameters) {_fmt(record.mocks['tau_max'].median(), 3)}; "
              f"mean acceptance {_fmt(record.mocks['acceptance_mean'].mean(), 3)}; "
              f"{cal['mocks_with_sampler_flags']} mock(s) with sampler flags; "
              f"{_fmt(timing.median(), 3)} s per mock (median), {record.jobs} job(s).", "",
              "Per-mock results: `closure/mocks.csv`; "
              + ("validation points and their check: `closure/validation_points.csv`, "
                 "`closure/validation_check.json`; " if record.point_check is not None
                 else "folds: `closure/folds.csv`; ")
              + "summary statistics: `closure/calibration.json`.", ""]
    lines += ["## Figures", ""] + [f"![{Path(f).stem}](figures/{Path(f).name})" for f in record.figures] + [""]
    if record.warnings:
        lines += ["## Warnings", ""] + [f"- [{w['stage']}] {w['message']}" for w in record.warnings] + [""]
    path = record.run_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


__all__ = ["BankHoldout", "ClosureRecord", "calibration_summary", "linear_check", "linear_summary", "mock_problem",
           "plan_folds", "plan_validation_points", "run_closure", "shared_error_correlation",
           "shared_error_tests"]
