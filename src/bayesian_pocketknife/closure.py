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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from .config import Config, EmceeSettings, load_config
from .data import Dataset, load_dataset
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

#: Credible levels at which coverage is reported.
LEVELS = (0.5, 0.68, 0.9, 0.95)
#: Family-wise significance of the uniformity tests (Bonferroni over parameters + joint).
UNIFORMITY_ALPHA = 0.01
#: KS p-value below which the design is taken to be unevenly spread (the prior weights assume it is even).
DESIGN_EVENNESS_P_MIN = 1e-3
DEFAULT_MOCKS = 100


@dataclass(eq=False)
class ClosureRecord(RunRecord):
    """Everything produced by one closure study; returned by :func:`run_closure`."""

    n_mocks: int = 0
    ignored_noise: dict[str, Any] | None = None
    jobs: int = 1
    inference_settings: EmceeSettings | None = None
    folds: pd.DataFrame | None = None
    mocks: pd.DataFrame | None = None
    calibration: dict[str, Any] | None = None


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


def closure_preflight(config: Config, dataset: Dataset, mocks: int | None) -> tuple[int, EmceeSettings]:
    """Check that the study is feasible; returns the number of mocks and the mock sampler settings."""
    settings = config.closure_inference_settings()
    folds = config.closure.folds
    if folds > dataset.n_design:
        raise ConfigError(f"closure.folds = {folds} exceeds the {dataset.n_design} design points")
    largest_fold = -(-dataset.n_design // folds)
    check_pca_components(config.emulator.settings.pca_components, dataset.n_design - largest_fold,
                         dataset.n_observable)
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
) -> tuple[Problem, np.ndarray]:
    """The analysis of one mock, and its truth (all parameters, in parameters.yaml order)."""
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
    data = factors * dataset.simulations[row] + np.linalg.cholesky(measurement_cov) @ noise
    if dataset.simulation_noise_factor is None:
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
                      observable_ids=dataset.observable_ids, scale_powers=dataset.scale_powers)
    return problem, truth


def _mock_seeds(seed: int, n_mocks: int) -> list[np.ndarray]:
    """Per mock: (data, walkers, emcee) seeds, independent of how the mocks are scheduled."""
    return [child.generate_state(3) for child in np.random.SeedSequence([seed, 2]).spawn(n_mocks)]


def _run_chunk(dataset, emulators, settings, emulator_uncertainty, tasks) -> list[dict[str, Any]]:
    """Analyse a chunk of mocks (one worker call; the emulators are unpickled once per chunk)."""
    return [_run_mock(dataset, emulators, settings, emulator_uncertainty, task) for task in tasks]


def _run_mock(dataset, emulators, settings, emulator_uncertainty, task) -> dict[str, Any]:
    """Analyse one mock; returns its summary row."""
    index, row, fold, seeds = task
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem, truth = mock_problem(dataset, emulators[fold], row, np.random.default_rng(int(seeds[0])),
                                      emulator_uncertainty)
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
    out: dict[str, Any] = {"mock": index, "design_id": dataset.design_ids[row], "fold": fold}
    for j, name in enumerate(dataset.parameter_names):
        out[f"truth_{name}"] = truth[j]
        out[f"mean_{name}"] = mean[j]
        out[f"sd_{name}"] = sd[j]
        out[f"quantile_{name}"] = float(np.mean(samples[:, j] < truth[j]))
    out["hpd_level"] = hpd
    out["n_flags"] = len(diag["flags"])
    out["flags"] = "; ".join(diag["flags"])
    out["walker_gap_max"] = diag["walker_log_posterior_gap"]["max"]
    out["tau_max"] = diag["autocorrelation_time_max"]
    out["acceptance_mean"] = diag["acceptance_fraction"]["mean"]
    out["seconds"] = round(time.perf_counter() - start, 2)
    return out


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

    run_dir = create_run_directory(config.output_root / f"{config.run.name}-closure")
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    record = ClosureRecord(run_dir=run_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                           preflight=summary, started=started, n_mocks=n_mocks, jobs=jobs,
                           inference_settings=settings)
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
        record.folds.to_csv(run_dir / "closure" / "folds.csv", index=False)
        training = dataset.training_data()
        fold_seeds = np.random.SeedSequence([seed, 1]).generate_state(config.closure.folds)
        output_scale = output_scale_for(settings, dataset.measurement_cov)
        emulators: list[PCAGPEmulator | None] = []
        used = set(record.folds.loc[record.folds["mock"] >= 0, "fold"])
        for k in range(config.closure.folds):
            if k not in used:
                emulators.append(None)
                continue
            ids = record.folds.loc[record.folds["fold"] != k, "design_id"].tolist()
            emulators.append(PCAGPEmulator(settings, seed=int(fold_seeds[k])).fit(training.subset(ids), output_scale))
            logger.info("fold %d: emulator fitted on %d points", k, len(ids))
        if dataset.simulation_noise_factor is not None and not config.likelihood.emulator_uncertainty:
            # The mocks cannot show the error the shared noise leaves in the latent emulator mean:
            # measure it with each fold's emulator at its mocks' design points.
            mocks = record.folds[record.folds["mock"] >= 0]
            covs = [emulators[int(r.fold)].noise_covariance(dataset.design[i:i + 1])[0] for i, r in mocks.iterrows()]
            record.ignored_noise = ignored_noise_error(np.array(covs), dataset.measurement_cov, dataset.observable_ids)
            _write_json(run_dir / "closure" / "ignored_shared_noise_error.json", record.ignored_noise)
            warnings.warn(f"closure: {ignored_noise_message(record.ignored_noise)}", PocketknifeWarning, stacklevel=1)

    with _stage(record, "mocks"):
        chosen = record.folds[record.folds["mock"] >= 0].sort_values("mock")
        seeds = _mock_seeds(seed, record.n_mocks)
        tasks = [(int(r.mock), int(i), int(r.fold), seeds[int(r.mock)]) for i, r in chosen.iterrows()]
        shared = (dataset, emulators, record.inference_settings, config.likelihood.emulator_uncertainty)
        rows: list[dict[str, Any]] = []
        if record.jobs == 1:
            for task in tasks:
                rows.append(_run_mock(*shared, task))
                logger.info("mock %d/%d done", len(rows), len(tasks))
        else:
            # joblib's loky workers never re-run the caller's __main__ and fail loudly if a worker dies.
            size = max(1, -(-len(tasks) // (4 * record.jobs)))
            chunks = [tasks[i:i + size] for i in range(0, len(tasks), size)]
            results = Parallel(n_jobs=record.jobs, backend="loky", return_as="generator")(
                delayed(_run_chunk)(*shared, chunk) for chunk in chunks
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
        + (" times scale factors drawn from the prior" if any(p.is_scale for p in d.parameters) else "")
        + " plus a draw from the measurement covariance"
        + ("; the emulator predicts the target point's noisy values, given the training values its noise "
           "is correlated with (the noise realization taken as fixed across the posterior)."
           if d.simulation_noise_factor is not None
           else "; the likelihood adds the target point's own simulation noise covariance."
           if d.simulation_se is not None else ".")
    )
    lines.append("")
    lines.append(
        f"Mock analyses: {s.nwalkers} walkers x {s.nsteps} steps (discard {s.discard}), initialization "
        f"{s.initialization}, moves {' + '.join(m.type for m in s.moves)}; emulator uncertainty "
        f"{'included' if record.config.likelihood.emulator_uncertainty else 'ignored'}."
    )
    if record.ignored_noise is not None:
        lines += ["", f"**Caveat:** {ignored_noise_message(record.ignored_noise)}."]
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


__all__ = ["ClosureRecord", "calibration_summary", "mock_problem", "plan_folds", "run_closure"]
