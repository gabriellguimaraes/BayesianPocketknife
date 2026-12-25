"""Emulator validation on a reproducible holdout split, a cross-validated check of the emulator
error in the likelihood's metric, the cross-validated emulator-covariance inflation factor along the
parameter directions, and design-coverage diagnostics.

All preprocessing and hyperparameters are fitted on the training subset only.
Warnings raised here rest on explicit heuristic thresholds (module constants)
that are recorded with the metrics.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.linalg import block_diag, solve_triangular, svd
from scipy.spatial import cKDTree

from .config import PCAGPSettings
from .data import Dataset, TrainingData, ValidationPoints, check_covariance, read_saved_table
from .emulator import (
    NO_VARIANCE,
    PCAGPEmulator,
    Prediction,
    check_pca_components,
    ignored_noise_error,
    ignored_noise_message,
    output_scale_for,
)
from .errors import ConfigError, PocketknifeError, PocketknifeWarning
from .jsonio import json_text
from .multifidelity import make_emulator, target_only_settings

#: Heuristic thresholds (recorded in outputs).
THRESHOLDS = {
    "marginal_coverage_95_min": 0.80,
    "truncation_energy_ratio_max": 2.0,
    "prior_uncovered_fraction_max": 0.05,
    "far_from_design_factor": 2.0,
    "far_from_design_fraction_max": 0.05,
    "posterior_outside_training_max": 0.01,
    "cv_likelihood_chi2_excess_max": 0.10,
    "cv_likelihood_chi2_excess_z_min": 3.0,
    "cv_inflation_factor_max": 1.2,
    # Below this many (target) runs per emulated parameter the cross-validated factor is a rough estimate, more
    # often too large than too small.
    "cv_inflation_runs_per_parameter_min": 10,
    # Multifidelity against target-only cross-validated errors: |z| of the paired difference for a verdict.
    "multifidelity_difference_z": 2.0,
    # Two-sided normal quantile of the factor interval at validation points (95 %).
    "validation_factor_interval_z": 1.96,
}

#: Range searched for the emulator-covariance inflation factor; an estimate at an end means "at most"
#: or "at least" that value.
INFLATION_BRACKET = (1e-2, 1e2)
#: Column of the cross-validation table with chi2/m at factor 1, present when the likelihood applies another.
UNINFLATED_CHI2 = "uninflated_likelihood_chi2_per_observable"
#: Relative step of the finite-difference Jacobian, as a fraction of each input's training range.
JACOBIAN_STEP = 1e-4
#: Singular values of the whitened Jacobian below this fraction of the largest are rounding errors and dropped.  A
#: parameter that moves the prediction by more than that adds a direction, however little the data say about it.
DIRECTION_RANK_TOL = 1e-8


def _warn(message: str) -> None:
    warnings.warn(message, PocketknifeWarning, stacklevel=3)


# --------------------------------------------------------------------------- split


def holdout_size(n_design: int, fraction: float) -> int:
    """Number of held-out points: round half up of fraction * n_design."""
    return int(np.floor(fraction * n_design + 0.5))


def holdout_split(design_ids: Sequence[str], fraction: float, seed: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split design IDs into (train, test), independent of the input row order.

    IDs are sorted before a ``numpy.random.default_rng(seed)`` permutation; the
    saved split file, not the generator, is the durable record.
    """
    ids = sorted(design_ids)
    n_test = holdout_size(len(ids), fraction)
    if n_test < 1 or n_test >= len(ids):
        raise ConfigError(
            f"validation.fraction = {fraction} gives {n_test} held-out points out of {len(ids)}; "
            "need at least one held-out and one training point"
        )
    permutation = np.random.default_rng(seed).permutation(len(ids))
    test = sorted(ids[i] for i in permutation[:n_test])
    train = sorted(ids[i] for i in permutation[n_test:])
    return tuple(train), tuple(test)


def check_holdout_feasible(n_design: int, n_observable: int, fraction: float, k: int) -> None:
    n_test = holdout_size(n_design, fraction)
    if n_test < 1 or n_test >= n_design:
        raise ConfigError(
            f"validation.fraction = {fraction} gives {n_test} held-out points out of {n_design}"
        )
    check_pca_components(k, n_design - n_test, n_observable)


def check_cross_validation_feasible(n_design: int, n_observable: int, folds: int | None, k: int,
                                    required: bool = False) -> None:
    """Reject folds that leave too few design points for ``k`` components.  ``required``: the cross-validation
    cannot be switched off (as with ``emulator_inflation: cross_validated``)."""
    if folds is None:
        return
    if folds > n_design:
        raise ConfigError(f"validation.cross_validation_folds = {folds} exceeds the {n_design} design points")
    try:
        check_pca_components(k, n_design - -(-n_design // folds), n_observable)
    except ConfigError as error:
        raise ConfigError(f"{error}; for cross-validation, raise validation.cross_validation_folds"
                          + (" or lower pca_components" if required else " or set it to null")) from None


# --------------------------------------------------------------------------- holdout


def check_training_subset(training: TrainingData, train_ids: Sequence[str], name: str,
                          seed: str = "validation.seed") -> None:
    """Reject a fit on ``train_ids`` that no emulator can be fitted to: a parameter or an observable that does not
    vary over these runs or, with multifidelity, fewer than two source runs left.  ``name``: what chose the runs;
    ``seed``: the setting that would choose others."""
    subset = training.without_noise().subset(train_ids)
    if subset.source is not None and subset.source.n_design < 2:
        raise ConfigError(f"{name} leaves {subset.source.n_design} source run(s) to fit with, and multifidelity "
                          "emulation needs at least 2: those at held-out target points are dropped "
                          "(validation.source_counterparts: drop). Add source runs, or set it to 'keep'")
    constant = subset.constant_columns()
    if constant is not None:
        raise ConfigError(f"{name} leaves runs that no emulator can be fitted to ({constant}). Use another {seed}, hold "
                          "out other numbers of runs, or add runs that vary what is constant")


def check_training_subsets(training: TrainingData, fraction: float, folds: int | None, split_seed: int,
                           within: str = "") -> None:
    """:func:`check_training_subset` for the training runs of the holdout (``folds`` None) or of every fold of the
    cross-validation.  ``within`` names the fit whose training points these are, if it is not the analysis's."""
    ids = np.array(training.design_ids)
    if folds is None:
        kept = [(f"the holdout (validation.fraction = {fraction:g})",
                 list(holdout_split(training.design_ids, fraction, split_seed)[0]))]
    else:
        fold = _fold_assignment(len(ids), folds, split_seed)
        kept = [(f"fold {k + 1} of validation.cross_validation_folds = {folds}", ids[fold != k].tolist())
                for k in range(folds)]
    for name, train_ids in kept:
        check_training_subset(training, train_ids, name + within)


def few_runs_for_inflation(n_runs: int, n_emulated: int) -> bool:
    """Whether the cross-validated inflation factor of a design of ``n_runs`` is only a rough estimate."""
    return n_runs < THRESHOLDS["cv_inflation_runs_per_parameter_min"] * n_emulated


def few_runs_text(n_runs: int, n_emulated: int) -> str:
    return (f"{n_runs} runs for {n_emulated} emulated parameter(s), fewer than "
            f"{THRESHOLDS['cv_inflation_runs_per_parameter_min']} per parameter, a cross-validated factor is a rough "
            "estimate, more often too large than too small")


@dataclass(eq=False)
class ValidationResult:
    emulator: PCAGPEmulator
    train_ids: tuple[str, ...]
    test: TrainingData
    prediction: Prediction
    metrics: dict[str, Any]
    by_observable: pd.DataFrame
    by_point: pd.DataFrame
    component_truth: np.ndarray = field(repr=False)
    cross_validation: pd.DataFrame | None = None
    #: True with training noise correlated between design points: ``prediction`` is then of the noisy
    #: held-out values (their noise is correlated with the training noise) and already includes it.
    prediction_includes_target_noise: bool = False

    @property
    def target_se(self) -> np.ndarray:
        """Standard errors of the held-out simulated values (zeros for deterministic outputs)."""
        if self.test.output_se is None:
            return np.zeros_like(self.test.outputs)
        return np.asarray(self.test.output_se)

    @property
    def comparison_sd(self) -> np.ndarray:
        """Standard deviation of (simulated - predicted mean): emulator sd combined with target noise."""
        if self.prediction_includes_target_noise:
            return self.prediction.sd
        return np.sqrt(self.prediction.sd**2 + self.target_se**2)

    def predictions_table(self) -> pd.DataFrame:
        rows = []
        sd, se, total = self.prediction.sd, self.target_se, self.comparison_sd
        for p, design_id in enumerate(self.test.design_ids):
            for j, obs in enumerate(self.test.observable_ids):
                truth, mean = self.test.outputs[p, j], self.prediction.mean[p, j]
                rows.append(
                    {
                        "design_id": design_id,
                        "observable_id": obs,
                        "simulated": truth,
                        "simulated_se": se[p, j],
                        "predicted_mean": mean,
                        "predicted_sd": sd[p, j],
                        "z": (truth - mean) / total[p, j],
                    }
                )
        return pd.DataFrame(rows)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        split = [{"design_id": d, "subset": "train"} for d in self.train_ids]
        split += [{"design_id": d, "subset": "test"} for d in self.test.design_ids]
        pd.DataFrame(split).sort_values("design_id").to_csv(directory / "split.csv", index=False)
        self.predictions_table().to_csv(directory / "predictions.csv", index=False)
        np.savez(
            directory / "predictions.npz",
            train_ids=np.array(self.train_ids, dtype=str),
            noisy=np.array(self.test.output_se is not None),
            prediction_includes_target_noise=np.array(self.prediction_includes_target_noise),
            design_ids=np.array(self.test.design_ids),
            observable_ids=np.array(self.test.observable_ids),
            parameter_names=np.array(self.test.parameter_names),
            design=self.test.design,
            simulated=self.test.outputs,
            simulated_se=self.target_se,
            mean=self.prediction.mean,
            cov=self.prediction.cov,
            component_mean=self.prediction.component_mean,
            component_var=self.prediction.component_var,
            component_simulated=self.component_truth,
        )
        self.by_observable.to_csv(directory / "metrics_by_observable.csv", index=False)
        self.by_point.to_csv(directory / "metrics_by_point.csv", index=False)
        (directory / "metrics.json").write_text(json_text(self.metrics))
        if self.cross_validation is not None:
            self.cross_validation.to_csv(directory / "cross_validation.csv", index=False)

    @classmethod
    def load(cls, directory: str | Path, emulator: PCAGPEmulator) -> ValidationResult:
        """Read a result written by :meth:`save`; ``emulator`` is the holdout emulator, loaded separately.

        The noise correlations and factors of the held-out points are not stored (they are only used
        while validating), so the loaded ``test.output_corr`` and ``test.output_noise_factor`` are None.
        """
        directory = Path(directory)
        with np.load(directory / "predictions.npz") as saved:
            arrays = {key: saved[key] for key in saved.files}

        def ids(key: str) -> tuple[str, ...]:
            return tuple(str(v) for v in arrays[key])

        test = TrainingData(
            design_ids=ids("design_ids"),
            parameter_names=ids("parameter_names"),
            observable_ids=ids("observable_ids"),
            design=arrays["design"],
            outputs=arrays["simulated"],
            output_se=arrays["simulated_se"] if bool(arrays["noisy"]) else None,
        )
        prediction = Prediction(mean=arrays["mean"], cov=arrays["cov"], observable_ids=test.observable_ids,
                                component_mean=arrays["component_mean"], component_var=arrays["component_var"])

        def table(name: str) -> pd.DataFrame:
            return read_saved_table(directory / name, dtype={"design_id": str, "observable_id": str})

        cross_validation = directory / "cross_validation.csv"
        return cls(
            emulator=emulator,
            train_ids=ids("train_ids"),
            test=test,
            prediction=prediction,
            metrics=json.loads((directory / "metrics.json").read_text()),
            by_observable=table("metrics_by_observable.csv"),
            by_point=table("metrics_by_point.csv"),
            component_truth=arrays["component_simulated"],
            cross_validation=table("cross_validation.csv") if cross_validation.is_file() else None,
            prediction_includes_target_noise=bool(arrays.get("prediction_includes_target_noise", False)),
        )


def validate_holdout(
    training: TrainingData,
    settings: PCAGPSettings,
    fraction: float,
    split_seed: int,
    fit_seed: int | None = None,
    measurement_cov: np.ndarray | None = None,
) -> ValidationResult:
    """Fit on a holdout training subset and evaluate predictions on the held-out points."""
    if measurement_cov is not None:
        measurement_cov, _ = check_covariance(np.asarray(measurement_cov, dtype=float), training.observable_ids,
                                              "measurement_cov")
    training = _with_noise_as_treated(training, settings)
    train_ids, test_ids = holdout_split(training.design_ids, fraction, split_seed)
    train, test = training.subset(train_ids), training.subset(test_ids)
    emulator = make_emulator(settings, seed=fit_seed).fit(train, output_scale_for(settings, measurement_cov))
    # With noise correlated between design points, the held-out values' noise is correlated with the
    # training noise: predict the noisy values themselves, given the noisy training values.
    shared = test.output_noise_factor is not None
    if shared:
        prediction = emulator.predict(test.design, noise_factor=test.output_noise_factor)
    else:
        prediction = emulator.predict(test.design)
    component_truth, residual_truth = emulator.transform_outputs(test.outputs)
    metrics, by_observable, by_point = _holdout_metrics(
        emulator, train, test, prediction, component_truth, residual_truth, measurement_cov
    )
    return ValidationResult(
        emulator=emulator,
        train_ids=train_ids,
        test=test,
        prediction=prediction,
        metrics=metrics,
        by_observable=by_observable,
        by_point=by_point,
        component_truth=component_truth,
        prediction_includes_target_noise=shared,
    )


def _with_noise_as_treated(training: TrainingData, settings: PCAGPSettings) -> TrainingData:
    """``training`` with the noise in the form the emulators treat it in: runs that share no noise under
    design_correlated_standard_errors have their own correlations, and held-out ones add their own noise."""
    if settings.training_noise != "design_correlated_standard_errors":
        return training
    return training.recognize_independent_runs()


def _noise_covariances(data: TrainingData) -> np.ndarray:
    """Covariance of each design point's own simulation noise, (n, m, m); zeros if deterministic."""
    n, m = data.outputs.shape
    if data.output_se is None:
        return np.zeros((n, m, m))
    if data.output_noise_factor is not None:
        F = np.asarray(data.output_noise_factor)
        return np.einsum("ilr,iqr->ilq", F, F)
    se = np.asarray(data.output_se)
    corr = np.broadcast_to(np.eye(m) if data.output_corr is None else data.output_corr, (n, m, m))
    return se[:, :, None] * corr * se[:, None, :]


def _fold_assignment(n: int, folds: int, split_seed: int) -> np.ndarray:
    order = np.random.default_rng([split_seed, 1]).permutation(n)
    fold = np.empty(n, dtype=int)
    fold[order] = np.arange(n) % folds
    return fold


@dataclass(frozen=True)
class DirectionTerms:
    """One cross-validated point's ingredients of the parameter-direction statistic."""

    residual: np.ndarray  # (m,) simulated value - prediction
    emulator_cov: np.ndarray  # (m, m) the covariance an inflation factor multiplies
    other_cov: np.ndarray | None  # (m, m) the point's own noise, not inflated (None: zero, or inside the above)
    #: (m, p) d prediction / d parameter, per training range (d / d log value for scale parameters): columns
    #: free of the parameters' units, which the rank cutoff of direction_chi2 compares.
    jacobian: np.ndarray


def _prediction_jacobian(emulator: PCAGPEmulator, X: np.ndarray, noise_factor: np.ndarray | None,
                         mean: np.ndarray, scale_powers: Mapping[str, np.ndarray]) -> np.ndarray:
    """(n, m, p): central differences of the emulator mean in the emulated parameters scaled to the training
    range (steps of JACOBIAN_STEP, the noise factor held fixed), then one column per scale parameter,
    power * mean (the derivative in its log at 1)."""
    lower, upper = emulator.input_bounds
    h = JACOBIAN_STEP * (upper - lower)
    n, d = X.shape
    shifted = np.concatenate([X + sign * h[j] * np.eye(d)[j] for j in range(d) for sign in (1.0, -1.0)])
    factor = None if noise_factor is None else np.concatenate([noise_factor] * (2 * d))
    u, _ = emulator.predict_components(shifted, factor)
    out = emulator.outputs_from_components(u).reshape(d, 2, n, -1)
    J = np.moveaxis((out[:, 0] - out[:, 1]) / (2 * JACOBIAN_STEP), 0, -1)
    columns = [J] + [(np.asarray(power, dtype=float) * mean)[..., None] for power in scale_powers.values()]
    return np.concatenate(columns, axis=-1)


def whitened_svd(L: np.ndarray, jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD (U, s, V^T) of L^-1 J, the directions with singular values above DIRECTION_RANK_TOL times the
    largest only.  The columns of J must share a scale free of the parameters' units.

    LAPACK's gesvd, not NumPy's faster gesdd: gesdd can fail to converge on rank-deficient matrices with
    more than about 50 columns (fewer PCA components than parameters, all validation points at once)."""
    U, s, Vt = svd(solve_triangular(L, jacobian, lower=True), full_matrices=False, lapack_driver="gesvd")
    keep = s > DIRECTION_RANK_TOL * s.max() if s.size and s.max() > 0 else np.zeros(len(s), dtype=bool)
    return U[:, keep], s[keep], Vt[keep]


def direction_chi2(terms: DirectionTerms, measurement_cov: np.ndarray, factor: float) -> dict[str, float]:
    """The residual's chi2 in the directions the parameters move the prediction in, at inflation ``factor``.

    With Sigma = C_meas + factor S + N, the whitened Jacobian's column space (rank p) and the
    projection Pi = Sigma^-1 J (J^T Sigma^-1 J)^-1 J^T Sigma^-1: observed e^T Pi e, expected
    tr(Pi (factor S + N)), its Gaussian variance, the part of the expectation from S, and p."""
    other = 0.0 if terms.other_cov is None else terms.other_cov
    model = factor * terms.emulator_cov + other
    L = np.linalg.cholesky(measurement_cov + model)
    U, s, _ = whitened_svd(L, terms.jacobian)
    G = solve_triangular(L.T, U, lower=False)  # L^-T U: projections cost O(N^2 rank), not O(N^3)
    r = G.T @ terms.residual

    def projected(cov) -> np.ndarray:
        return G.T @ cov @ G

    M = projected(model)
    return {"observed": float(r @ r), "expected": float(np.trace(M)), "variance": float(2.0 * np.sum(M * M)),
            "expected_emulator": float(np.trace(projected(factor * terms.emulator_cov))), "rank": int(U.shape[1])}


def _first_zero(function: Callable[[float], float], start: float, upwards: bool, xtol: float) -> tuple[float, bool]:
    """The first zero of ``function`` (of the factor) above or below ``start``, found in steps of 2, and whether it is
    an end of INFLATION_BRACKET instead because there is none.

    Not a search between the ends: a larger factor lowers the excess of the errors, but not everywhere. Directions in
    which the emulator covariance is small, such as a scale parameter's, can bend it up again."""
    low, high = np.log(INFLATION_BRACKET)

    def at(log_factor: float) -> float:
        return function(float(np.exp(log_factor)))

    here = float(np.clip(np.log(start), low, high))
    value, end = at(here), high if upwards else low
    while here != end:
        there = min(here + np.log(2.0), high) if upwards else max(here - np.log(2.0), low)
        if at(there) * value <= 0:
            return float(np.exp(optimize.brentq(at, min(here, there), max(here, there), xtol=xtol))), False
        here = there
    return INFLATION_BRACKET[1] if upwards else INFLATION_BRACKET[0], True


def _nearest_zero(function: Callable[[float], float], upwards: bool) -> float:
    """The factor above or below 1 at which ``function``, without a zero there, comes nearest to it."""
    grid = np.linspace(0.0, np.log(INFLATION_BRACKET[1 if upwards else 0]), 14)

    def distance(log_factor: float) -> float:
        return abs(function(float(np.exp(log_factor))))

    values = [distance(t) for t in grid]
    best = int(np.argmin(values))
    around = sorted((grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]))
    found = optimize.minimize_scalar(distance, bounds=around, method="bounded", options={"xatol": 1e-2})
    return float(np.exp(found.x if found.fun < values[best] else grid[best]))


def solve_inflation(terms: Sequence[DirectionTerms], measurement_cov: np.ndarray) -> float | None:
    """The factor a at which sum e^T Pi(a) e = sum tr(Pi(a) (a S + N)) over ``terms`` (the one nearest to 1 on the
    side that the excess at 1 points to); None without terms or without emulator covariance along the parameter
    directions.  Searched in INFLATION_BRACKET; an end of it means that the factor lies there or beyond
    (:func:`inflation_limit`)."""
    if not terms:
        return None
    C = np.asarray(measurement_cov)
    if sum(direction_chi2(t, C, 1.0)["expected_emulator"] for t in terms) <= 0:
        return None

    def excess(factor: float) -> float:
        parts = [direction_chi2(t, C, factor) for t in terms]
        return sum(p["observed"] for p in parts) - sum(p["expected"] for p in parts)

    return _first_zero(excess, 1.0, upwards=excess(1.0) > 0, xtol=1e-4)[0]


def inflation_limit(factor: float | None) -> str | None:
    """'lower' or 'upper' if ``factor`` is that end of INFLATION_BRACKET: the search stopped there, and the
    factor needed lies there or beyond.  None for a solved factor (or none)."""
    return {INFLATION_BRACKET[0]: "lower", INFLATION_BRACKET[1]: "upper"}.get(factor)


def inflation_text(factor: float | None, spec: str = ".3g") -> str:
    """A factor for a report: a search limit of :func:`solve_inflation` is 'at least 100' or 'at most 0.01', and None (in a
    table NaN) 'no estimate'."""
    if factor is None or np.isnan(factor):
        return "no estimate"
    prefix = {"lower": "at most ", "upper": "at least "}.get(inflation_limit(factor))
    return f"{factor:{spec}}" if prefix is None else f"{prefix}{factor:g}"


def short_inflation_text(factor: float, spec: str = ".2f") -> str:
    """As :func:`inflation_text`, for a figure or the end of an interval: a search limit is '>100' or '<0.01'."""
    prefix = {"lower": "<", "upper": ">"}.get(inflation_limit(factor))
    return f"{factor:{spec}}" if prefix is None else f"{prefix}{factor:g}"


def interval_text(lower: float, upper: float) -> str:
    """The interval of :func:`factor_interval` for a report."""
    return f"{short_inflation_text(lower)} to {short_inflation_text(upper)}"


def _no_estimate(factor: float | None, excess_z: float | None) -> str | None:
    """Why a factor of :func:`solve_inflation` is none, given the z of the excess at factor 1; None if it is one."""
    if factor is None:
        return "the emulator covariance is zero along the parameter directions"
    if (inflation_limit(factor) == "upper" and excess_z is not None
            and excess_z < THRESHOLDS["cv_likelihood_chi2_excess_z_min"]):
        return (f"no factor up to {INFLATION_BRACKET[1]:g} makes the errors as large as expected, but at 1 they are not "
                f"significantly larger than expected either (z = {excess_z:.1f}): the rest comes from directions in which "
                "the emulator covariance is small, such as a scale parameter's")
    return None


def inflation_estimate(terms: Sequence[DirectionTerms], term_folds: np.ndarray, measurement_cov: np.ndarray,
                       folds: int, spread: bool = True) -> dict[str, Any]:
    """The cross-validated inflation factor, its chi2 at factor 1, and (``spread``) per-fold values and a
    leave-one-fold-out (jackknife) standard error, left out when any of these factors is a search limit."""
    C = np.asarray(measurement_cov)
    at_one = [direction_chi2(t, C, 1.0) for t in terms]
    observed = sum(p["observed"] for p in at_one)
    expected = sum(p["expected"] for p in at_one)
    variance = sum(p["variance"] for p in at_one)
    z = float((observed - expected) / np.sqrt(variance)) if variance > 0 else None
    factor = solve_inflation(terms, C)
    reason = _no_estimate(factor, z)
    result: dict[str, Any] = {
        "factor": factor if reason is None else None,
        "chi2_observed": float(observed),
        "chi2_expected": float(expected),
        "excess_z": z,
        "directions_per_point": int(np.median([p["rank"] for p in at_one])) if at_one else 0,
        "n_points": len(terms),
    }
    if inflation_limit(result["factor"]):
        result["factor_at_limit"] = inflation_limit(result["factor"])
    if reason is not None:
        result["no_estimate"] = reason
    if spread:
        result["factor_se"] = None
    if spread and result["factor"] is not None:
        term_folds = np.asarray(term_folds)
        result["per_fold"] = [solve_inflation([t for t, k in zip(terms, term_folds) if k == f], C)
                              for f in range(folds)]
        left_out = [solve_inflation([t for t, k in zip(terms, term_folds) if k != f], C) for f in range(folds)]
        limited = any(inflation_limit(v) for v in [result["factor"], *left_out])
        left_out = np.array([np.nan if v is None else v for v in left_out])
        result["factor_se"] = (float(np.sqrt((folds - 1) / folds * np.nansum((left_out - np.nanmean(left_out)) ** 2)))
                               if np.isfinite(left_out).sum() >= 2 and not limited else None)
    return result


def applied_emulator_inflation(setting: str | float, cv_metrics: Mapping[str, Any] | None) -> float:
    """The factor the likelihood multiplies the emulator covariance by: 1 for 'none', the number given, or
    for 'cross_validated' the cross-validated estimate clipped at 1 (1 if there is none, see its note)."""
    if setting == "none":
        return 1.0
    if setting != "cross_validated":
        return float(setting)
    if not cv_metrics or "emulator_inflation" not in cv_metrics:
        raise ConfigError("likelihood.emulator_inflation is 'cross_validated' but the run has no cross-validation")
    estimate = cv_metrics["emulator_inflation"].get("factor")
    return 1.0 if estimate is None else max(1.0, float(estimate))


def _likelihood_chi2(e: np.ndarray, S: np.ndarray, C: np.ndarray) -> dict[str, float]:
    """One point's expected likelihood chi2 per observable at the true parameters, for the error ``e`` of the
    prediction and its assumed covariance ``S``, and the part that tests S: with A = (C + S)^-1,
    e^T A e, its expectation tr(A S) and its Gaussian variance."""
    sd = np.sqrt(np.diag(C + S))
    A = np.linalg.inv((C + S) / np.outer(sd, sd)) / np.outer(sd, sd)
    AS = A @ S
    return {
        "likelihood_chi2_per_observable": float((np.trace(A @ C) + e @ A @ e) / len(e)),
        "emulator_term_observed": float(e @ A @ e),
        "emulator_term_expected": float(np.trace(AS)),
        "emulator_term_variance": float(2 * np.trace(AS @ AS)),
    }


def _likelihood_chi2_excess(table: pd.DataFrame, m: int) -> tuple[float, float | None]:
    """chi2/m over the points (1 + the excess per observable) and the excess's z (None without assumed spread)."""
    excess = float(table["emulator_term_observed"].sum() - table["emulator_term_expected"].sum())
    sd = float(np.sqrt(table["emulator_term_variance"].sum()))
    return 1.0 + excess / (len(table) * m), (excess / sd if sd > 0 else None)


def _remedy(multifidelity: bool, emulator_uncertainty: bool) -> str:
    """What to do about emulator errors larger than the likelihood assumes."""
    options = ["check with `bpk closure`"]
    if multifidelity:
        options.append("add target runs")
    if not emulator_uncertainty:
        options.append("include the emulator uncertainty in the likelihood")
    return ", ".join(options[:-1]) + (", or " if len(options) > 1 else "") + options[-1]


def _cross_validation_pass(training, settings, folds, split_seed, fit_seed, measurement_cov, emulator_uncertainty,
                           scale_powers, noise_split: bool = False):
    """Fit one emulator per fold and predict its points; returns the per-point table rows, the
    parameter-direction terms (only with the emulator uncertainty in the likelihood), their folds, the
    ignored shared-noise covariances (see cross_validate), and with ``noise_split`` and shared noise the
    noise-model split (see _noise_model_split; otherwise None)."""
    n, m = training.outputs.shape
    fold = _fold_assignment(n, folds, split_seed)
    seeds = np.random.SeedSequence(fit_seed).generate_state(folds)
    output_scale = output_scale_for(settings, measurement_cov)
    noise = _noise_covariances(training)
    noisy = training.output_se is not None
    shared = training.output_noise_factor is not None
    C = np.asarray(measurement_cov)
    ids = np.array(training.design_ids)
    spread = training.outputs.std(axis=0, ddof=1)
    spread = np.where(spread > 0, spread, 1.0)
    rows: list[dict[str, Any]] = []
    terms: list[DirectionTerms] = []
    term_folds: list[int] = []
    ignored: list[np.ndarray] = []
    split = {"terms": [], "share_targets": [], "share_latent": []} if (
        noise_split and shared and emulator_uncertainty) else None
    for k in range(folds):
        test = np.flatnonzero(fold == k)
        emulator = make_emulator(settings, seed=int(seeds[k])).fit(training.subset(ids[fold != k].tolist()),
                                                                   output_scale)
        factor = training.output_noise_factor[test] if shared else None
        prediction = emulator.predict(training.design[test], noise_factor=factor)
        if shared and not emulator_uncertainty:
            noise_part = emulator.noise_covariance(training.design[test], factor)
            ignored.append(emulator.noise_covariance(training.design[test]))
        if emulator_uncertainty:
            J = _prediction_jacobian(emulator, training.design[test], factor, prediction.mean, scale_powers)
        if split is not None:
            target_noise = emulator.noise_covariance(training.design[test], factor)
            latent = emulator.predict(training.design[test]).cov
            latent_noise = emulator.noise_covariance(training.design[test])
        for j, i in enumerate(test):
            if shared:
                S = prediction.cov[j] if emulator_uncertainty else noise_part[j]
            else:
                S = noise[i] + (prediction.cov[j] if emulator_uncertainty else 0.0)
            e = training.outputs[i] - prediction.mean[j]
            rows.append({
                "design_id": ids[i],
                "fold": k,
                **_likelihood_chi2(e, S, C),
                "squared_error_over_training_variance": float(np.mean((e / spread) ** 2)),
            })
            if emulator_uncertainty:
                # With shared noise the prediction is of the noisy value and its covariance includes the
                # noise: all of it is inflated.  Otherwise the point's own noise is kept apart.
                terms.append(DirectionTerms(residual=e, emulator_cov=prediction.cov[j],
                                            other_cov=noise[i] if noisy and not shared else None,
                                            jacobian=J[j]))
                term_folds.append(k)
            if split is not None:
                # The noise model taken as exact: only the GP-signal and truncation terms are inflated.
                split["terms"].append(DirectionTerms(residual=e, emulator_cov=prediction.cov[j] - target_noise[j],
                                                     other_cov=target_noise[j], jacobian=J[j]))
                split["share_targets"].append(_noise_share(prediction.cov[j], target_noise[j], J[j], C))
                split["share_latent"].append(_noise_share(latent[j], latent_noise[j], J[j], C))
    return rows, terms, np.array(term_folds, dtype=int), ignored, split


def _target_only_comparison(training, settings, folds, split_seed, fit_seed, measurement_cov, emulator_uncertainty,
                            table: pd.DataFrame) -> dict[str, Any]:
    """Multifidelity emulation against the target runs alone, on the same folds.

    Paired over design points: the log ratio of their squared errors (over the training variance, mean
    over observables), whose mean over points, over its standard error, is the test statistic; the
    log keeps a few large errors from swamping the comparison.  A significant excess is negative
    transfer, and warned about.  Adds the target-only errors to ``table`` (as a column).  chi2/m is without
    inflation on both sides: the factor applied belongs to the multifidelity emulator."""
    with warnings.catch_warnings(record=True) as caught:  # of emulators the run does not use: say so
        warnings.simplefilter("always")
        rows = _cross_validation_pass(training.without_source(), target_only_settings(settings), folds, split_seed,
                                      fit_seed, measurement_cov, emulator_uncertainty, {})[0]
    for message, category in dict.fromkeys((str(w.message), w.category) for w in caught):
        warnings.warn(f"comparison with the target runs alone: {message}", category, stacklevel=3)
    alone = pd.DataFrame(rows).sort_values("design_id").reset_index(drop=True)
    key = "squared_error_over_training_variance"
    table[f"target_only_{key}"] = alone[key].to_numpy()
    with_source, without = table[key].to_numpy(), alone[key].to_numpy()
    tiny = np.finfo(float).tiny
    log_ratio = np.log(np.maximum(with_source, tiny)) - np.log(np.maximum(without, tiny))
    n = len(log_ratio)
    se = float(log_ratio.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    z = float(log_ratio.mean() / se) if se > 0 else None
    bound = THRESHOLDS["multifidelity_difference_z"]
    out: dict[str, Any] = {
        "n_source": training.source.n_design,
        "source_counterparts": "drop" if training.drop_source_counterparts else "keep",
        "mean_squared_error_over_training_variance": float(with_source.mean()),
        "target_only_mean_squared_error_over_training_variance": float(without.mean()),
        "error_ratio": float(np.sqrt(with_source.mean() / without.mean())) if without.mean() > 0 else None,
        "typical_error_ratio": float(np.exp(0.5 * log_ratio.mean())),
        "log_ratio_z": z,
        "points_better_with_source": int(np.sum(log_ratio < 0)),
        "n_points": n,
        "likelihood_chi2_per_observable": float(
            table[UNINFLATED_CHI2 if UNINFLATED_CHI2 in table else "likelihood_chi2_per_observable"].mean()),
        "target_only_likelihood_chi2_per_observable": float(alone["likelihood_chi2_per_observable"].mean()),
        "note": "the same folds, fitted with and without the source runs (held-out target points' source "
        "counterparts " + ("dropped" if training.drop_source_counterparts else "kept") + "). Per point, the "
        "squared error over the training variance (mean over observables). error_ratio: RMS error with over "
        "without the source runs; typical_error_ratio: the same from the geometric mean of the per-point "
        "ratios; log_ratio_z: the mean per-point log ratio over its standard error (negative: the source runs "
        "help). Points share their fold's emulator, so z is approximate. chi2/m: both without inflation",
    }
    if z is not None and z >= bound:
        out["verdict"] = "negative transfer"
        out["warning"] = (
            f"the multifidelity emulator's cross-validated errors are larger than the target runs' alone (typical "
            f"error ratio {out['typical_error_ratio']:.2f}, z = {z:.1f}): the source runs make the emulator worse "
            "here (negative transfer). Check the source model, or emulate the target runs alone"
        )
        _warn(out["warning"])
    elif z is not None and z <= -bound:
        out["verdict"] = "the source runs improve the emulator"
    else:
        out["verdict"] = "no significant difference"
    return out


def _noise_share(cov: np.ndarray, noise_cov: np.ndarray, jacobian: np.ndarray, C: np.ndarray) -> float:
    """The noise-model part's share of an emulator covariance along the parameter directions, tr(Pi N) / tr(Pi S)
    with Pi the projection of direction_chi2 at Sigma = C + S."""
    zero = np.zeros(len(C))
    whole = direction_chi2(DirectionTerms(zero, cov, None, jacobian), C, 1.0)["expected_emulator"]
    rest = direction_chi2(DirectionTerms(zero, cov - noise_cov, noise_cov, jacobian), C, 1.0)["expected_emulator"]
    return float(1 - rest / whole) if whole > 0 else float("nan")


def _noise_model_split(split: dict[str, list], term_folds: np.ndarray, C: np.ndarray, folds: int) -> dict[str, Any]:
    """With noise shared between design points: the factor if the noise model were exact."""
    exact = inflation_estimate(split["terms"], term_folds, C, folds)
    share_targets = float(np.nanmedian(split["share_targets"]))
    share_latent = float(np.nanmedian(split["share_latent"]))
    a = exact["factor"]
    return {
        "factor_if_noise_model_exact": a,
        "factor_se_if_noise_model_exact": exact.get("factor_se"),
        "noise_model_share_targets": share_targets,
        "noise_model_share_latent": share_latent,
        "effective_latent_factor_if_noise_model_exact": None if a is None else 1 + (a - 1) * (1 - share_latent),
        "note": "the factor above multiplies the whole emulator covariance: the cross-validation's noisy-value "
        "prediction and the likelihood's latent one, whose noise-model parts (driven by the supplied noise "
        "factor) differ. It assumes those parts understate the error by the same factor as the GP and "
        "truncation terms. If the noise model were exact, only the GP and truncation terms would be "
        "inflated, by factor_if_noise_model_exact; effective_latent_factor_if_noise_model_exact is its "
        "effect on the latent covariance along the parameter directions, 1 + (a - 1)(1 - latent share), "
        "comparable with the factor. Shares: medians over points of tr(Pi N) / tr(Pi S) at a = 1, for the "
        "held-out (noisy) targets and for the latent output at the same points",
    }


def cross_validate(
    training: TrainingData,
    settings: PCAGPSettings,
    folds: int,
    split_seed: int,
    fit_seed: int,
    measurement_cov: np.ndarray,
    emulator_uncertainty: bool = True,
    scale_powers: Mapping[str, np.ndarray] | None = None,
    inflation: str | float = "none",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """K-fold check of the emulator error in the likelihood's own metric.

    For every design point, predicted by an emulator fitted without its fold, with
    A = (C_meas + S)^-1 and S the covariance the likelihood assigns to (simulation - emulator mean)
    (emulator covariance if included, times the inflation factor applied, plus the point's own simulation
    noise), the expected likelihood chi2 at the true parameters is tr(A C_meas) + e^T A e.  Under a
    calibrated emulator its mean over points is m (chi2/m = 1); an excess means the likelihood is too
    narrow there and the posterior is likely overconfident.  Scale parameters are taken at 1.

    The same predictions also give the emulator-covariance inflation factor
    (``metrics["emulator_inflation"]``): the factor a on the emulator covariance at which the errors,
    projected on the directions the parameters (``scale_powers``: the scale parameters, at 1) move the
    prediction in, match their expected chi2.  chi2/m averages over all m observables and hides an
    excess in those few directions, which is what makes posteriors overconfident.  ``inflation`` is
    likelihood.emulator_inflation: the factor applied is recorded, and with 'none' a large,
    significant estimate raises a warning.  When the factor applied is not 1, chi2/m and its warning use
    it, and ``metrics["without_inflation"]`` holds the values at 1.  A cross-validated factor comes from
    these same points, so chi2/m at it is not an independent check of the factor.

    With training noise correlated between design points, a point's noise is correlated with the
    noise of the other folds, so the emulator predicts the point's noisy value given them, and S is
    that prediction's covariance (with the emulator uncertainty off: only its part driven by the
    noise, ``PCAGPEmulator.noise_covariance``). That combination cannot see the error the shared noise
    leaves in the latent emulator mean, which the likelihood ignores: its size is measured instead
    (``ignored_noise_error``, at each fold's held-out points) and reported in a warning.
    """
    training = _with_noise_as_treated(training, settings)
    n, m = training.outputs.shape
    C = np.asarray(measurement_cov)
    rows, terms, term_folds, ignored, split = _cross_validation_pass(
        training, settings, folds, split_seed, fit_seed, measurement_cov, emulator_uncertainty,
        dict(scale_powers or {}), noise_split=True)
    inflation_metrics = _inflation_metrics(terms, term_folds, C, folds, emulator_uncertainty, inflation,
                                           training.n_design, len(training.parameter_names))
    applied = inflation_metrics["applied"]
    table = pd.DataFrame(rows)
    without_inflation = None
    if applied != 1.0:  # the emulator uncertainty is then in the likelihood: one term per row, in order
        chi2, z = _likelihood_chi2_excess(table, m)
        without_inflation = {"likelihood_chi2_per_observable": chi2, "excess_z": z}
        table[UNINFLATED_CHI2] = table["likelihood_chi2_per_observable"]
        inflated = pd.DataFrame([
            _likelihood_chi2(t.residual, applied * t.emulator_cov + (0.0 if t.other_cov is None else t.other_cov), C)
            for t in terms
        ])
        table[inflated.columns] = inflated
    table = table.sort_values("design_id").reset_index(drop=True)
    # z None: no assumed spread at all (deterministic data, emulator uncertainty off): any excess is significant.
    chi2, z = _likelihood_chi2_excess(table, m)
    significant = z is None or z >= THRESHOLDS["cv_likelihood_chi2_excess_z_min"]
    worst = table.nlargest(min(3, n), "likelihood_chi2_per_observable")
    metrics: dict[str, Any] = {
        "folds": folds,
        "n_points": n,
        "likelihood_chi2_per_observable": chi2,
        "excess_z": None if z is None else float(z),
        "largest_points": dict(zip(worst["design_id"], worst["likelihood_chi2_per_observable"].round(3))),
        "emulator_uncertainty_in_likelihood": emulator_uncertainty,
        "note": "mean over design points (each predicted without its fold) of the likelihood chi2 per "
        "observable expected at the true parameters, in the likelihood's covariance (the emulator's times the "
        "inflation factor applied); 1 if the emulator error is as large as the likelihood assumes. z: "
        "significance of the excess (Gaussian errors). Scale parameters at 1",
    }
    if without_inflation is not None:
        metrics["without_inflation"] = without_inflation
    if chi2 - 1 > THRESHOLDS["cv_likelihood_chi2_excess_max"] and significant:
        z_text = "" if z is None else f" (excess z = {z:.1f})"
        metrics["warning"] = (
            f"cross-validated emulator errors are larger than the likelihood assumes"
            + ("" if applied == 1.0 else f", even with the emulator covariance multiplied by {applied:.3g}")
            + f": expected likelihood "
            f"chi2/m at the true parameters is {chi2:.2f} instead of 1{z_text}; posteriors are "
            "likely overconfident. Common with few "
            + ("design points" if training.source is None else "target runs") + " per parameter; "
            + _remedy(training.source is not None, emulator_uncertainty)
        )
        _warn(metrics["warning"])
    metrics["emulator_inflation"] = inflation_metrics
    if split is not None:
        metrics["emulator_inflation"]["shared_noise"] = _noise_model_split(split, term_folds, C, folds)
    if training.source is not None:
        try:
            metrics["multifidelity"] = _target_only_comparison(training, settings, folds, split_seed, fit_seed,
                                                               measurement_cov, emulator_uncertainty, table)
        except PocketknifeError as error:  # an extra emulator's failure must not end a run that does not use it
            _warn("the comparison of the multifidelity emulator with the target runs alone was skipped: a fold's "
                  f"target-only emulator could not be fitted ({error})")
    if "warning" in metrics["emulator_inflation"]:
        _warn(metrics["emulator_inflation"]["warning"])
    if ignored:
        metrics["ignored_shared_noise_error"] = ignored_noise_error(
            np.concatenate(ignored), C, training.observable_ids
        )
        metrics["caveat"] = ignored_noise_message(metrics["ignored_shared_noise_error"])
        warnings.warn(metrics["caveat"], PocketknifeWarning, stacklevel=2)
    return metrics, table


def _inflation_metrics(terms, term_folds, C, folds, emulator_uncertainty, inflation, n_runs: int,
                       n_emulated: int) -> dict[str, Any]:
    if not emulator_uncertainty:
        return {"factor": None, "factor_se": None, "setting": inflation, "applied": 1.0,
                "note": "not estimated: the likelihood leaves out the emulator covariance"}
    result = inflation_estimate(terms, term_folds, C, folds)
    result["setting"] = inflation
    result["applied"] = applied_emulator_inflation(inflation, {"emulator_inflation": result})
    result["note"] = (
        "factor a on the emulator covariance at which the cross-validated errors, projected on the directions "
        "the parameters move the prediction in (whitened by C_meas + a S + own noise; scale parameters at 1), "
        "match their expected chi2; chi2 observed/expected and excess z at a = 1 (Gaussian errors, "
        "independent points: errors of one fold's emulator are correlated, so z overstates the significance); "
        "per fold and a leave-one-fold-out standard error. Applied: max(1, a) with 'cross_validated'"
    )
    result["runs_per_parameter"] = n_runs / n_emulated
    few = few_runs_for_inflation(n_runs, n_emulated)
    if few:
        result["note"] += f". With {few_runs_text(n_runs, n_emulated)}"
    factor, z = result["factor"], result["excess_z"]
    if (inflation == "none" and factor is not None and factor >= THRESHOLDS["cv_inflation_factor_max"]
            and z is not None and z >= THRESHOLDS["cv_likelihood_chi2_excess_z_min"]):
        se = result.get("factor_se")
        result["warning"] = (
            f"cross-validated emulator errors along the directions the parameters move the prediction in are "
            f"{inflation_text(factor, '.2f')}" + ("" if se is None else f" +- {se:.2f}")
            + f" times the emulator covariance (excess "
            f"z = {z:.1f} at 1); posteriors are likely overconfident"
            + ". likelihood.emulator_inflation: cross_validated multiplies the emulator covariance by this factor"
            + (f"; with {few_runs_text(n_runs, n_emulated)}" if few else "")
        )
    elif inflation == "cross_validated" and inflation_limit(factor) == "upper":
        result["warning"] = (
            f"the cross-validated emulator errors along the directions the parameters move the prediction in need a "
            f"factor of {inflation_text(factor)} on the emulator covariance, the largest searched; the {factor:g} "
            "applied may be too small, and the posteriors overconfident. A few wrong or badly emulated design runs "
            "can cause this: look for large values in validation/cross_validation.csv"
        )
    elif factor is None:
        result["note"] += f". No estimate: {result['no_estimate']}"
    return result


def cross_validated_inflation(training: TrainingData, settings: PCAGPSettings, folds: int, split_seed: int,
                              fit_seed: int, measurement_cov: np.ndarray,
                              scale_powers: Mapping[str, np.ndarray] | None = None) -> float | None:
    """The factor of :func:`cross_validate` alone (no other check, no warnings): closure's nested estimate
    for each mock emulator, from that emulator's own training points."""
    _, terms, term_folds, _, _ = _cross_validation_pass(_with_noise_as_treated(training, settings), settings, folds,
                                                        split_seed, fit_seed, measurement_cov, True,
                                                        dict(scale_powers or {}))
    return inflation_estimate(terms, term_folds, measurement_cov, folds, spread=False)["factor"]


def validation_point_terms(emulator: PCAGPEmulator, points: ValidationPoints, scale_powers: Mapping[str, np.ndarray],
                           jointly: bool = True) -> tuple[DirectionTerms | None, list[DirectionTerms]]:
    """The parameter-direction terms at validation points: jointly, with the emulator's
    covariance between the points (:meth:`PCAGPEmulator.joint_covariance`) and the Jacobians block
    diagonal, and per point.  Residual: simulated values - latent prediction; the points' own noise is
    not inflated.  Scale parameters at 1, as in the cross-validation.  ``jointly=False``: the terms per point
    only (None for the joint one), for an emulator without a covariance between points."""
    X = points.design
    n, m = points.n_point, len(emulator.observable_ids)
    u, _ = emulator.predict_components(X)
    mean = emulator.outputs_from_components(u)
    J = _prediction_jacobian(emulator, X, None, mean, scale_powers)
    residual = np.asarray(points.simulations) - mean
    noise = np.asarray(points.noise_cov)
    if not jointly:
        cov = emulator.predict(X).cov
        return None, [DirectionTerms(residual[i], cov[i], noise[i], J[i]) for i in range(n)]
    S = emulator.joint_covariance(X).reshape(n * m, n * m)
    joint = DirectionTerms(residual.ravel(), S, block_diag(*noise), block_diag(*J))
    single = [DirectionTerms(residual[i], S[i * m:(i + 1) * m, i * m:(i + 1) * m], noise[i], J[i]) for i in range(n)]
    return joint, single


def _excess_z(part: Mapping[str, float]) -> float | None:
    return float((part["observed"] - part["expected"]) / np.sqrt(part["variance"])) if part["variance"] > 0 else None


def factor_interval(terms: DirectionTerms, measurement_cov: np.ndarray,
                    z: float = THRESHOLDS["validation_factor_interval_z"]) -> dict[str, Any]:
    """The factors a whose chi2 excess, (observed(a) - expected(a)) / sd(a), lies within +-z (Gaussian
    approximation), on both sides of the factor of :func:`solve_inflation`: a test-inversion interval, searched in
    INFLATION_BRACKET.  If no factor removes the excess, on both sides of 1, or of the factor that comes nearest to it.
    An end at the bracket's edge means "at most" or "at least" that value.  Both ends are the edge if the errors are
    consistent with no factor."""
    C = np.asarray(measurement_cov)

    def excess(factor: float) -> float:
        return _excess_z(direction_chi2(terms, C, factor)) or 0.0

    def outside(factor: float) -> float:
        return abs(excess(factor)) - z

    upwards = excess(1.0) > 0
    centre, at_edge = _first_zero(excess, 1.0, upwards=upwards, xtol=1e-3)
    if at_edge:
        centre = 1.0 if outside(1.0) < 0 else _nearest_zero(excess, upwards)
    if outside(centre) >= 0:
        lower = upper = INFLATION_BRACKET[1 if upwards else 0]
        lower_edge = upper_edge = True
    else:
        lower, lower_edge = _first_zero(outside, centre, upwards=False, xtol=1e-3)
        upper, upper_edge = _first_zero(outside, centre, upwards=True, xtol=1e-3)
    return {"lower": lower, "upper": upper, "lower_at_bracket_edge": lower_edge,
            "upper_at_bracket_edge": upper_edge, "z": z}


def joint_factor(terms: DirectionTerms, measurement_cov: np.ndarray) -> tuple[float | None, dict[str, Any], str | None]:
    """The factor that the errors at several points need together, its :func:`factor_interval`, and why there is no
    estimate if the first is None.  A search that ended at a limit is one only if the interval reaches it."""
    interval = factor_interval(terms, measurement_cov)
    factor = solve_inflation([terms], measurement_cov)
    reason = _no_estimate(factor, _excess_z(direction_chi2(terms, np.asarray(measurement_cov), 1.0)))
    if reason is None and not interval["lower"] * (1 - 1e-3) <= factor <= interval["upper"] * (1 + 1e-3):
        reason = (f"no factor {'up' if factor > 1 else 'down'} to {factor:g} makes the errors as large as expected; the "
                  "interval is around the one that comes nearest")
    return (factor if reason is None else None), interval, reason


def _factor_flag(factor: float | None, interval: Mapping[str, Any], applied_factor: float, excess_z: float) -> str:
    """The flag for an applied factor at which the errors at the validation points are not as expected."""
    too_small = excess_z > 0
    likely = ("wider than needed" if not too_small else "overconfident (see likelihood.emulator_inflation)"
              if applied_factor > 0 else "overconfident (set likelihood.emulator_uncertainty: true)")
    ends, limit = interval_text(interval["lower"], interval["upper"]), INFLATION_BRACKET[1 if too_small else 0]
    if interval["lower"] == interval["upper"] == limit:
        return (f"validation points: the emulator's errors along the parameter directions are "
                f"{'larger' if too_small else 'smaller'} than expected (excess z {excess_z:.1f} at the factor "
                f"{applied_factor:.3g} that the likelihood applies), and no factor on its covariance "
                f"{'up' if too_small else 'down'} to {limit:g} explains them: posteriors are likely {likely}")
    needed = (f"a factor of {inflation_text(factor, '.2f')} (95 % interval {ends})" if factor is not None else
              f"a factor of {ends} (95 % interval)")
    return (f"validation points: the emulator's errors along the parameter directions need {needed} on its covariance, "
            f"but the likelihood applies {applied_factor:.3g} (excess z {excess_z:.1f} there): posteriors are likely "
            f"{likely}")


def validation_point_check(emulator: PCAGPEmulator, dataset: Dataset, applied_factor: float) -> dict[str, Any]:
    """The emulator at the validation points, jointly: the parameter-direction chi2 at
    factor 1 and at the factor the likelihood applies, the factor the points need with its interval,
    the same treating the points as independent (which overstates the evidence when their errors are
    correlated, as with noise shared between design points), and per point."""
    points = dataset.validation_points
    C = np.asarray(dataset.measurement_cov)
    n = points.n_point
    joint, single = validation_point_terms(emulator, points, dataset.scale_powers)
    C_joint = block_diag(*([C] * n))
    at_one = direction_chi2(joint, C_joint, 1.0)
    at_applied = direction_chi2(joint, C_joint, applied_factor)
    factor, interval, reason = joint_factor(joint, C_joint)
    if at_one["expected_emulator"] <= 0:
        interval = None
    independent = [direction_chi2(t, C, 1.0) for t in single]
    together = inflation_estimate(single, np.zeros(n), C, 1, spread=False)

    lower, upper = dataset.design_prior_lower, dataset.design_prior_upper
    unit_design = (np.asarray(dataset.design) - lower) / (upper - lower)
    tree = cKDTree(unit_design)
    nearest, _ = tree.query((np.asarray(points.design) - lower) / (upper - lower))
    spacing = tree.query(unit_design, k=2)[0][:, 1]
    rows = [{"design_id": point_id, "chi2_observed": p["observed"], "chi2_expected": p["expected"],
             "chi2_ratio": p["observed"] / p["expected"] if p["expected"] > 0 else None,
             "excess_z": _excess_z(p), "directions": p["rank"], "nearest_design_distance": float(d)}
            for point_id, p, d in zip(points.ids, independent, nearest)]
    flags = []
    excess = _excess_z(at_applied)
    if excess is None:  # nothing is expected: no emulator uncertainty in the likelihood, and points without noise
        excess = np.inf if at_applied["observed"] > 0 else 0.0
    if interval is not None and abs(excess) > interval["z"]:
        flags.append(_factor_flag(factor, interval, applied_factor, excess))
    return {
        "n_points": n,
        "observables": len(dataset.observable_ids),
        "directions": at_one["rank"],
        "covariance_between_points": emulator.gives_covariance_between_points,
        "applied_factor": applied_factor,
        "joint": {
            "chi2_observed": at_one["observed"], "chi2_expected": at_one["expected"],
            "chi2_sd": float(np.sqrt(at_one["variance"])), "excess_z": _excess_z(at_one),
            "at_applied_factor": {"chi2_observed": at_applied["observed"], "chi2_expected": at_applied["expected"],
                                  "excess_z": _excess_z(at_applied)},
            "factor": factor,
            **({"factor_at_limit": inflation_limit(factor)} if inflation_limit(factor) else {}),
            "factor_interval": interval,
            **({} if reason is None else {"no_estimate": reason}),
        },
        "as_independent_points": {key: together[key] for key in ("chi2_observed", "chi2_expected", "excess_z", "factor")},
        "design_spacing_median": float(np.median(spacing)),
        "nearest_design_distance_median": float(np.median(nearest)),
        "points": rows,
        "flags": flags,
        "note": ("" if emulator.gives_covariance_between_points else
                 "THIS EMULATOR GIVES NO COVARIANCE BETWEEN POINTS: the joint check takes the points' errors as "
                 "independent, which overstates the evidence if they are correlated. ")
        + "chi2 of the residuals (simulated values - latent emulator prediction) projected on the directions "
        "the parameters move the prediction in, whitened by C_meas + a S + N (scale parameters at 1). Jointly: S "
        "is the emulator's covariance over all points, including between them (GP posterior covariance, and with "
        "noise shared between design points the shared noise coefficients); N the points' own noise, from their "
        "replicates, independent between points. The factor solves observed = expected (null: no factor does, see "
        "no_estimate); its interval holds the factors whose excess z lies within +-1.96 (Gaussian approximation). As "
        "independent points: the same "
        "without the covariance between points, which overstates the evidence when the errors are correlated. "
        "Distances: in the prior box scaled to the unit cube; the design's spacing is the median distance of a "
        "design point to its nearest neighbour",
    }


def _chi2_band(total: float, dof: int) -> dict[str, Any]:
    low, high = stats.chi2.ppf([0.025, 0.975], dof) / dof
    ratio = total / dof
    verdict = "consistent" if low <= ratio <= high else ("too_large" if ratio > high else "too_small")
    return {"ratio": float(ratio), "dof": int(dof), "band_95": [float(low), float(high)], "verdict": verdict}


def _holdout_metrics(emulator, train, test, prediction, component_truth, residual_truth, measurement_cov):
    """Held-out metrics.  With noisy training data the held-out targets are themselves noisy: every
    comparison adds the target's own noise variance (supplied standard errors) to the predicted one.
    With noise correlated between design points, ``prediction`` is already of the noisy held-out
    values (see :meth:`PCAGPEmulator.predict` with ``noise_factor``) and includes their noise."""
    obs_ids = test.observable_ids
    n_test, m = test.outputs.shape
    noisy = test.output_se is not None
    factor = test.output_noise_factor
    included = factor is not None
    target_se = np.asarray(test.output_se) if noisy else np.zeros_like(test.outputs)
    error = test.outputs - prediction.mean
    sd = prediction.sd
    z = error / (sd if included else np.sqrt(sd**2 + target_se**2))
    # NaN for an observable constant over the training points (possible with source runs that vary it).
    train_sd = np.where(np.ptp(train.outputs, axis=0) > 0, train.outputs.std(axis=0, ddof=1), np.nan)
    baseline = test.outputs - train.outputs.mean(axis=0)

    by_observable = pd.DataFrame(
        {
            "observable_id": obs_ids,
            "rmse": np.sqrt((error**2).mean(axis=0)),
            "rmse_over_training_sd": np.sqrt((error**2).mean(axis=0)) / train_sd,
            "rmse_mean_predictor_over_training_sd": np.sqrt((baseline**2).mean(axis=0)) / train_sd,
            "mean_predicted_sd": sd.mean(axis=0),
            "rms_simulated_se": np.sqrt((target_se**2).mean(axis=0)),
            "truncation_sd": np.sqrt(np.clip(np.diag(emulator.truncation_cov), 0, None)),
            "rms_z": np.sqrt((z**2).mean(axis=0)),
            "within_1sd": (np.abs(z) <= 1.0).sum(axis=0),
            "within_2sd": (np.abs(z) <= 1.96).sum(axis=0),
            "n_test": n_test,
        }
    )

    # Retained components: GP calibration in score space.
    u, v = prediction.component_mean, prediction.component_var
    k = u.shape[1]
    target_corr = test.output_corr  # the held-out points' own noise correlation (shared or per point)
    target_component_var = (emulator.component_noise_variance(target_se, target_corr) if noisy and not included
                            else np.zeros_like(v))
    component_z2 = (component_truth - u) ** 2 / (v + target_component_var)
    retained = _chi2_band(float(component_z2.sum()), n_test * k)
    retained["rms_z_by_component"] = np.sqrt(component_z2.mean(axis=0)).tolist()

    # Discarded components: held-out projection residual vs training-residual covariance.
    S = emulator.truncation_cov_standardized
    target_residual_var = (emulator.residual_noise_variance(target_se, target_corr, noise_factor=factor) if noisy
                           else np.zeros_like(residual_truth))
    trace = float(np.trace(S))
    expected_energy = trace + float(target_residual_var.sum(axis=1).mean())
    energy = (residual_truth**2).sum(axis=1)
    eigval, eigvec = np.linalg.eigh(S)
    keep = emulator.truncation_directions(eigval)
    projected = residual_truth @ eigvec[:, keep]
    outside = float(1.0 - (projected**2).sum() / energy.sum()) if energy.sum() > 0 else 0.0
    expected_by_obs = np.diag(S) + target_residual_var.mean(axis=0)
    per_obs_ratio = (residual_truth**2).mean(axis=0) / np.where(expected_by_obs > 0, expected_by_obs, np.nan)
    # Nothing is truncated with every component kept, or as many as there are independent observables: both sides are
    # rounding errors.  With as many as the training runs allow only the training residuals are.
    estimated = not emulator.nothing_truncated
    truncated = k < m and (estimated or float(energy.max()) > NO_VARIANCE * emulator.standardized_variance)
    by_observable["truncation_heldout_over_predicted"] = per_obs_ratio if truncated and estimated else np.nan
    truncation = {
        "predicted_trace_standardized": trace,
        "heldout_mean_energy_standardized": float(energy.mean()),
        "energy_ratio": float(energy.mean() / expected_energy) if truncated and estimated and expected_energy > 0
        else None,
        "heldout_energy_fraction_outside_covariance_range": outside if truncated else None,
        "rank": int(keep.sum()),
    }
    if noisy:
        truncation["expected_target_noise_energy_standardized"] = expected_energy - trace
        truncation["note"] = (
            "energy_ratio compares the held-out residual energy with tr(S) plus the expected energy of "
            "the held-out targets' own noise in the discarded directions; noise also puts energy outside "
            "the range of S"
        )

    lower, upper = emulator.input_bounds
    unit_train = (train.design - lower) / (upper - lower)
    unit_test = (test.design - lower) / (upper - lower)
    lowest, highest = emulator.training_bounds
    nn_distance = cKDTree(unit_train).query(unit_test)[0]
    by_point = pd.DataFrame(
        {
            "design_id": test.design_ids,
            "nearest_training_distance_unit": nn_distance,
            "outside_training_bounds": np.any((test.design < lowest) | (test.design > highest), axis=1),
            "retained_component_chi2": component_z2.sum(axis=1),
            "truncation_energy_standardized": energy,
        }
    )

    metrics: dict[str, Any] = {
        "n_train": train.n_design,
        "n_test": n_test,
        "training_noise": "design_correlated_standard_errors" if included else emulator.training_noise,
        "n_observable": m,
        "pca_components": k,
        "marginal": {
            "rms_z": float(np.sqrt((z**2).mean())),
            "fraction_within_1sd": float((np.abs(z) <= 1.0).mean()),
            "fraction_within_2sd": float((np.abs(z) <= 1.96).mean()),
            "n_values": int(z.size),
            "note": "observables are correlated; the effective number of independent checks is smaller"
            + ("; z includes the held-out targets' own noise" if noisy else "")
            + ("; predictions are of the noisy held-out values, given the training values their noise is "
               "correlated with" if included else ""),
        },
        "retained_components": retained,
        "truncation": truncation,
        "thresholds": dict(THRESHOLDS),
    }

    if measurement_cov is not None:
        meas_sd = np.sqrt(np.diag(measurement_cov))
        by_observable["rmse_over_measurement_sd"] = by_observable["rmse"] / meas_sd
        by_observable["truncation_sd_over_measurement_sd"] = by_observable["truncation_sd"] / meas_sd
        L = np.linalg.cholesky(measurement_cov)
        white = solve_triangular(L, error.T, lower=True)
        metrics["error_vs_measurement"] = {
            "mean_chi2_per_observable": float((white**2).sum(axis=0).mean() / m),
            "note": "emulator mean error in units of the measurement covariance; << 1 means "
            "emulator error is small compared with measurement uncertainty",
        }
        if included:
            metrics["error_vs_measurement"]["note"] += (
                "; the errors are of predictions of the noisy held-out values, whose noise is correlated "
                "with the training noise"
            )
        elif noisy:
            L_inv = solve_triangular(L, np.eye(m), lower=True)
            C_inv = L_inv.T @ L_inv
            R = test.output_corr
            # tr(C^-1 diag(se) R_i diag(se)) = se^T (C^-1 o R_i) se; R = identity for independent noise.
            if R is None:
                per_point = np.einsum("il,l,il->i", target_se, np.diag(C_inv), target_se)
            elif R.ndim == 3:
                per_point = np.einsum("il,lq,ilq,iq->i", target_se, C_inv, R, target_se)
            else:
                per_point = np.einsum("il,lq,iq->i", target_se, C_inv * R, target_se)
            from_noise = float(per_point.mean() / m)
            metrics["error_vs_measurement"]["expected_from_target_noise"] = from_noise
            metrics["error_vs_measurement"]["note"] += (
                "; the held-out targets are noisy, and expected_from_target_noise is the part of "
                "mean_chi2_per_observable their own noise accounts for"
            )

    warnings_list = []
    if metrics["marginal"]["fraction_within_2sd"] < THRESHOLDS["marginal_coverage_95_min"]:
        warnings_list.append(
            f"held-out marginal 95% interval coverage is {metrics['marginal']['fraction_within_2sd']:.2f} "
            f"(< {THRESHOLDS['marginal_coverage_95_min']}); emulator uncertainty may be underestimated"
        )
    if retained["verdict"] == "too_large":
        warnings_list.append(
            f"retained-component GP errors exceed their predicted variance (chi2/dof = {retained['ratio']:.2f}, "
            f"95% band {retained['band_95'][0]:.2f}-{retained['band_95'][1]:.2f}): GP uncertainty underestimated"
        )
    notes = []
    if retained["verdict"] == "too_small":
        notes.append(
            f"retained-component GP errors are smaller than predicted (chi2/dof = {retained['ratio']:.2f}, "
            f"95% band {retained['band_95'][0]:.2f}-{retained['band_95'][1]:.2f}): GP uncertainty is conservative"
        )
    ratio = truncation["energy_ratio"]
    if ratio is not None and ratio > THRESHOLDS["truncation_energy_ratio_max"]:
        warnings_list.append(
            f"held-out PCA truncation error is {ratio:.2f} times the training-residual estimate; "
            "the truncation covariance is underestimated (consider more components)"
        )
    elif truncated and not estimated:
        warnings_list.append(
            f"the {k} PCA components reproduce the {train.n_design} training runs exactly, so that no residual is left to "
            "estimate the truncation error from, but not the held-out ones: the emulator's covariance leaves this error "
            "out. Use fewer components, or more runs"
        )
    metrics["warnings"] = warnings_list
    metrics["notes"] = notes
    for message in warnings_list:
        _warn(message)
    return metrics, by_observable, by_point


# --------------------------------------------------------------------------- coverage


def _unit_by_prior(points: np.ndarray, dataset: Dataset) -> np.ndarray:
    """Emulated-parameter points scaled to the unit cube of their prior."""
    lower, upper = dataset.design_prior_lower, dataset.design_prior_upper
    return (points - lower) / (upper - lower)


def design_coverage(dataset: Dataset, rng: np.random.Generator, n_samples: int = 20000) -> dict[str, Any]:
    """Compare the prior with design coverage (prior-scaled unit cube of the emulated parameters).

    The fractions of the prior below and above the design are prior probabilities (for a uniform
    prior: fractions of its range); the distance check uses prior draws.
    """
    design = _unit_by_prior(dataset.design, dataset)
    per_parameter = {}
    messages = []
    for j, parameter in enumerate(dataset.emulated_parameters):
        below = float(parameter.prior.cdf(dataset.design[:, j].min()))
        above = float(1.0 - parameter.prior.cdf(dataset.design[:, j].max()))
        per_parameter[parameter.name] = {
            "prior": [parameter.lower, parameter.upper],
            "distribution": parameter.prior.describe(),
            "design_range": [float(dataset.design[:, j].min()), float(dataset.design[:, j].max())],
            "prior_fraction_below_design": below,
            "prior_fraction_above_design": above,
        }
        if below + above > THRESHOLDS["prior_uncovered_fraction_max"]:
            messages.append(
                f"{below + above:.1%} of the prior {'range' if parameter.prior.kind == 'uniform' else 'probability'} "
                f"of {parameter.name} lies outside the design range"
            )
    tree = cKDTree(design)
    spacing = float(np.median(tree.query(design, k=2)[0][:, 1]))
    unit = rng.uniform(size=(n_samples, len(dataset.emulated_parameters)))
    if not all(p.prior.kind == "uniform" for p in dataset.emulated_parameters):
        prior = [p.prior for p in dataset.emulated_parameters]
        unit = _unit_by_prior(np.column_stack([d.ppf(unit[:, j]) for j, d in enumerate(prior)]), dataset)
    distance = tree.query(unit)[0]
    far = float(np.mean(distance > THRESHOLDS["far_from_design_factor"] * spacing))
    if far > THRESHOLDS["far_from_design_fraction_max"]:
        messages.append(
            f"{far:.1%} of the prior volume is farther than {THRESHOLDS['far_from_design_factor']}x the median "
            "design spacing from any design point"
        )
    for message in messages:
        _warn(message)
    return {
        "scaling": "unit cube defined by the prior bounds",
        "per_parameter": per_parameter,
        "median_design_spacing": spacing,
        "prior_samples": n_samples,
        "prior_distance_to_design_quantiles": {
            q: float(np.quantile(distance, float(q))) for q in ("0.5", "0.95", "1.0")
        },
        "prior_fraction_far_from_design": far,
        "warnings": messages,
    }


def posterior_coverage(samples: np.ndarray, dataset: Dataset, training_bounds) -> dict[str, Any]:
    """Fraction of posterior samples outside the emulator's training bounds (with multifidelity, the target
    runs'), and distance to design.

    ``samples`` hold all parameters; only the emulated ones are checked (scale parameters are not
    emulator inputs).
    """
    samples = np.asarray(samples)[:, dataset.emulated_index]
    lower, upper = training_bounds
    outside = (samples < lower) | (samples > upper)
    design = _unit_by_prior(dataset.design, dataset)
    tree = cKDTree(design)
    spacing = float(np.median(tree.query(design, k=2)[0][:, 1]))
    distance = tree.query(_unit_by_prior(samples, dataset))[0]
    result = {
        "fraction_outside_training_bounds": float(outside.any(axis=1).mean()),
        "fraction_outside_by_parameter": dict(
            zip(dataset.emulated_names, outside.mean(axis=0).astype(float).tolist())
        ),
        "distance_to_design_over_spacing_quantiles": {
            q: float(np.quantile(distance, float(q)) / spacing) for q in ("0.5", "0.95", "1.0")
        },
        "warnings": [],
    }
    if result["fraction_outside_training_bounds"] > THRESHOLDS["posterior_outside_training_max"]:
        result["warnings"].append(
            f"{result['fraction_outside_training_bounds']:.1%} of posterior samples lie outside the emulator "
            "training bounds (extrapolation)"
        )
    for message in result["warnings"]:
        _warn(message)
    return result
