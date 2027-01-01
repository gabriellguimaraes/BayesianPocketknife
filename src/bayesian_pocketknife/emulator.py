"""PCA + Gaussian-process emulator built on scikit-learn.

Pipeline (all fitted on the training data only):

1. inputs scaled to [0, 1] with the training design's per-parameter bounds;
2. outputs scaled per observable, z = (y - m) / s, with m the training mean and s either
   the training spread (``output_scaling: standard``, ``ddof=0``) or the measurement standard
   error (``output_scaling: measurement_sd``); "standardized" below means these units;
3. ``PCA(n_components=k, svd_solver="full")`` on z: scores t = (z - c) W^T;
4. one independent GP per retained score (constant x ARD Matern-5/2 kernel), with the hyperparameters of the
   best fit or averaged over their posterior (``hyperparameters: averaged``, see :mod:`.averaging`).

With noisy training data each simulated value y_il carries a known standard error e_il;
at one design point the noise covariance in standardized units is
N_i = A_i R_i A_i with A_i = diag(e_i / s) and R_i the noise correlation between observables
(the identity for ``independent_standard_errors``; supplied for ``correlated_standard_errors``,
either one matrix shared by all design points or one per design point).  Its projection onto each score, (W N_i W^T)_jj, enters
that component's GP as fixed per-point observation noise; the expected noise contribution
P mean_i(N_i) P (P = I - W^T W) is subtracted from the training-residual truncation covariance.

With noise correlated between design points (``design_correlated_standard_errors``: common random
numbers, a supplied factor F_i with noise F_i xi) the shared noise is a smooth function of the
parameters that the data cannot tell apart from the simulator.  The PCA and GPs then emulate the
realized output g = h + F xi, each GP with a learned white-noise term for the noise not shared
between runs (capped at its projected supplied noise, left out of predictions), and nothing is
subtracted from the truncation covariance.  The latent prediction adds Phi(x) Phi(x)^T, the realized
noise at x, with Phi the training factor averaged over nearby design points.  Runs that
share no noise (no two in one column of the factor) are treated as in the other noisy modes instead,
with the correlation matrix of each run.

Prediction at a parameter point returns the mean and covariance of the latent
simulator output in original units (see manual/statistical_model.md)::

    mean = m + s * (u W + c)
    cov  = D (W^T diag(v) W + S_trunc) D,      D = diag(s)

where u, v are the GP predictive means and variances of the scores and
``S_trunc`` is the training-residual covariance of the discarded components.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.optimize
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning, InconsistentVersionWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, Sum, WhiteKernel

from .averaging import AveragedGP, sample_hyperparameters
from .averaging import describe as describe_averaged
from .config import AveragingSettings, PCAGPSettings
from .data import TrainingData
from .errors import ConfigError, PocketknifeError, PocketknifeWarning
from .jsonio import write_json

FORMAT_VERSION = 1
#: Smallest accepted ratio of the last retained to the first PCA eigenvalue.
MIN_EIGENVALUE_RATIO = 1e-12
#: A smaller share than this of the outputs' whole variance is a rounding error.
NO_VARIANCE = 1e-12
# Bounds in normalized-target / unit-input units.  For very smooth outputs the marginal likelihood
# rises along an unbounded amplitude/length-scale ridge; the amplitude cap ends that ridge before the
# kernel matrix becomes ill-conditioned (fixed jitter vs. growing amplitude).  Upper-bound hits are
# therefore recorded but not warned about; lower-bound hits are.
CONSTANT_BOUNDS = (1e-3, 1e2)
LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
INITIAL_LENGTH_SCALE = 0.3
#: A converged optimizer run within this many nats of the selected optimum confirms it.
OPTIMUM_CONFIRMATION_TOLERANCE = 1e-3
#: An L-BFGS-B run whose line search failed still counts as converged if no slope inside the bounds is larger (nats per
#: unit of a log-hyperparameter): rounding then hides what is left to gain.
OPTIMUM_GRADIENT_TOLERANCE = 1e-2
#: Optimizer runs whose log marginal likelihoods differ by at most this found equally good hyperparameters
#: (single_best_run).
EQUAL_FIT_TOLERANCE = 0.1

#: A retained component whose training noise exceeds this fraction of its score variance is noted.
NOISE_DOMINATED_FRACTION = 0.5

PLUG_IN_SEMANTICS = "hyperparameters are plug-in point estimates (their uncertainty is not included)."
AVERAGED_SEMANTICS = ("hyperparameters are averaged over draws from their posterior: the mean and covariance are those of "
                      "the mixture, which include their uncertainty.")
#: The noise not shared between runs, with noise correlated between design points: a best fit learns it; with averaged
#: hyperparameters it is set from the noise factor.
LEARNED_NOISE_SEMANTICS = "with a learned noise term independent between design points that is left out of the prediction"
SET_NOISE_SEMANTICS = ("with a noise term independent between design points that is left out of the prediction, set to the "
                       "share of the supplied noise that the other runs' noise does not predict")
_SEMANTICS_COMMON = (
    "given the training simulations, in original observable units. The covariance is across "
    "observables at one point; it combines the independent GP predictive variances of the "
    "retained principal components (propagated through PCA reconstruction and output scaling) "
    "and a constant PCA-truncation covariance estimated from training residuals. GP "
    + PLUG_IN_SEMANTICS + " "
    "Measurement noise is not included. The GP jitter is numerical regularization, not a noise model."
)
UNCERTAINTY_SEMANTICS = (
    "Mean and covariance of the latent (deterministic) simulator output at each parameter point, "
    + _SEMANTICS_COMMON
)
NOISY_UNCERTAINTY_SEMANTICS = (
    "Mean and covariance of the latent simulator mean (the noise-free expectation of the "
    "finite-statistics simulator output) at each parameter point, " + _SEMANTICS_COMMON + " "
    "Training noise (the supplied standard errors, with the supplied correlation between observables "
    "or independent) is treated as known observation noise of the training values; it is excluded from "
    "the prediction and from the truncation covariance (expected noise contribution subtracted, then "
    "clipped to positive semidefinite)."
)


# Points per chunk in _shared_terms: at most this many numbers (32 MB) per (chunk, m, r) array.
SHARED_CHUNK_ELEMENTS = 1 << 22
#: design_correlated_standard_errors: each component's learned independent noise (normalized units)
#: lies between these fractions of its cap, the score's mean projected run noise; below
#: MIN_INDEPENDENT_NOISE_CAP no term is learned (the noise is negligible).
INDEPENDENT_NOISE_RELATIVE_BOUNDS = (1e-6, 1.0)
MIN_INDEPENDENT_NOISE_CAP = 1e-12
#: Bounds and start of the length scales (unit inputs) of the kernel weights that average the training
#: noise factor near a point (design_correlated_standard_errors), chosen by leave-one-out.
FACTOR_LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
FACTOR_LENGTH_SCALE_GRID = np.logspace(-2, 1, 16)

DESIGN_CORRELATED_SEMANTICS = (
    "Mean and covariance of the latent simulator mean (the noise-free expectation of the finite-statistics "
    "simulator output) at each parameter point, " + _SEMANTICS_COMMON + " The training noise is correlated "
    "between design points (common random numbers, supplied factor): the GPs emulate the realized output (the "
    "simulator plus this realization of the shared noise) " + LEARNED_NOISE_SEMANTICS + ", the truncation covariance "
    "is that of the realized training outputs, and the covariance adds the realized noise at the point, Phi(x) Phi(x)^T, with Phi the supplied "
    "factor averaged over nearby design points."
)
UNCERTAINTY_OFF_WITH_SHARED_NOISE = (
    "the training noise is correlated between design points and likelihood.emulator_uncertainty is off: "
    "closure mocks and cross-validation use held-out design points, whose noise the emulator has partly "
    "learned from the training values, so they cannot show the error that the shared noise leaves in the "
    "latent emulator mean (about as large as the shared noise), which the likelihood then ignores. "
    "Their calibration is optimistic; prefer keeping the emulator uncertainty on"
)
UNCERTAINTY_OFF_AT_VALIDATION_POINTS = (
    "the training noise is correlated between design points and likelihood.emulator_uncertainty is off: the "
    "likelihood ignores the error that the shared noise leaves in the latent emulator mean (about as large as the "
    "shared noise). The validation points have random numbers of their own, so their mocks contain this error and "
    "can come out overconfident; prefer keeping the emulator uncertainty on"
)
INDEPENDENT_RUNS_NOTE = (
    "no two of these runs share a column of the noise factor supplied (design_correlated_standard_errors): their "
    "noise is independent between runs, and is treated as each run's known noise (as with "
    "correlated_standard_errors), not as common random numbers"
)
NOISY_VALUE_SEMANTICS = (
    "Mean and covariance of the simulated (noisy) values at each point, for simulations that share the "
    "training simulations' random numbers, with the supplied noise factor F: the mean is the emulated realized "
    "output, and the covariance its GP and truncation terms plus the simulations' noise not shared between "
    "runs, pi F F^T (pi: the share of the noise that the other runs' noise does not predict). Used to "
    "compare emulators with held-out simulations whose noise is correlated with the training noise."
)


SET_NOISE_NOTE = (
    "with averaged hyperparameters the noise independent between design points is not learned: in every component it is "
    "the share private_noise_share of the supplied run noise"
)


def uncertainty_semantics(training_noise: str) -> str:
    if training_noise == "deterministic":
        return UNCERTAINTY_SEMANTICS
    if training_noise == "design_correlated_standard_errors":
        return DESIGN_CORRELATED_SEMANTICS
    return NOISY_UNCERTAINTY_SEMANTICS


def _projected_noise_variance(A: np.ndarray, M: np.ndarray, R: np.ndarray | None) -> np.ndarray:
    """diag(M A_i R_i A_i M^T) for every row A_i = diag(A[i]): shape (n, rows of M).

    ``A`` (n, m) holds standardized standard errors, ``M`` (r, m) a projection and ``R`` the
    noise correlation: (m, m) shared by all rows, (n, m, m) per row, or None (identity, i.e.
    independent noise).
    """
    if R is None:
        return (A**2) @ (M**2).T
    V = A[:, None, :] * M[None, :, :]
    if R.ndim == 3:
        return np.einsum("irl,ilq,irq->ir", V, R, V)
    return np.einsum("irl,lq,irq->ir", V, R, V)


def _mean_noise_covariance(A: np.ndarray, R: np.ndarray | None) -> np.ndarray:
    """mean_i A_i R_i A_i in standardized units, (m, m); R as in _projected_noise_variance."""
    if R is None:
        return np.diag((A**2).mean(axis=0))
    if R.ndim == 3:
        return np.einsum("il,iq,ilq->lq", A, A, R) / A.shape[0]
    return (A.T @ A) / A.shape[0] * R


def output_scale_for(settings: PCAGPSettings, measurement_cov: np.ndarray | None) -> np.ndarray | None:
    """The ``output_scale`` that :meth:`PCAGPEmulator.fit` needs for ``settings``.

    None for ``output_scaling: standard``; the measurement standard errors for ``measurement_sd``.
    Only the measurement covariance is used, never the measured values.
    """
    if settings.output_scaling != "measurement_sd":
        return None
    if measurement_cov is None:
        raise PocketknifeError("output_scaling 'measurement_sd' needs the measurement covariance")
    return np.sqrt(np.diag(np.asarray(measurement_cov, dtype=float)))


def _stopped_by_rounding(result, bounds) -> bool:
    """Whether L-BFGS-B stopped at an optimum although it reports a failed line search ("ABNORMAL").

    Near the optimum the likelihood changes by less than its rounding error, so the line search can find no better
    point. Whether that happens depends on the processor and the library versions.
    """
    if result.status != 2:  # 0: converged, 1: too many iterations or evaluations
        return False
    x, slope = np.asarray(result.x), np.asarray(result.jac)
    lower, upper = np.asarray(bounds, dtype=float).T
    blocked = ((x <= lower) & (slope > 0)) | ((x >= upper) & (slope < 0))
    return bool(np.all(np.abs(slope[~blocked]) <= OPTIMUM_GRADIENT_TOLERANCE))  # False if a slope is NaN


class RecordingLBFGSB:
    """The L-BFGS-B call scikit-learn makes by default, recording each run's outcome.

    scikit-learn keeps the best of the initial and restarted optimizations but does not
    say which one it chose; recording them lets us report whether the selected optimum
    actually converged.
    """

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    def __call__(self, obj_func, initial_theta, bounds):
        result = scipy.optimize.minimize(obj_func, initial_theta, method="L-BFGS-B", jac=True, bounds=bounds)
        self.runs.append(
            {
                "converged": bool(result.success) or _stopped_by_rounding(result, bounds),
                "message": str(result.message),
                "negative_log_marginal_likelihood": float(result.fun),
                "iterations": int(result.nit),
            }
        )
        return result.x, result.fun


@dataclass(frozen=True, eq=False)
class Prediction:
    """Emulator prediction for a batch of parameter points."""

    mean: np.ndarray  # (n_point, n_observable)
    cov: np.ndarray  # (n_point, n_observable, n_observable)
    observable_ids: tuple[str, ...]
    semantics: str = UNCERTAINTY_SEMANTICS
    component_mean: np.ndarray | None = None  # (n_point, k)
    component_var: np.ndarray | None = None  # (n_point, k)

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(np.diagonal(self.cov, axis1=-2, axis2=-1))


def require_shared_noise_support(settings: PCAGPSettings, emulator_class) -> None:
    """Refuse training noise shared between runs (common random numbers) where the emulator does not model it."""
    if not emulator_class.supports_shared_noise:
        raise ConfigError(f"emulator.backend: {settings.backend} does not support training noise shared between design "
                          "points (common random numbers); use backend sklearn")


@contextmanager
def ill_conditioned_as_error(component: int) -> Iterator[None]:
    """A failed factorization while the GP of a principal component (from 1) is fitted, as an error with advice."""
    try:
        yield
    except np.linalg.LinAlgError as error:
        raise PocketknifeError(f"GP for principal component {component} failed ({error}); the kernel matrix is "
                               "ill-conditioned. Increase emulator.settings.jitter (numerical regularization)") from None


def check_pca_components(k: int, n_train: int, n_observable: int) -> None:
    """Reject a component count that the training data cannot support."""
    limit = min(n_train - 1, n_observable)
    if k > limit:
        raise ConfigError(
            f"emulator.settings.pca_components = {k} is too large: with {n_train} training points "
            f"and {n_observable} observables at most {limit} components carry variance "
            "(min(n_train - 1, n_observable))"
        )


class PCAGPEmulator:
    """Scikit-learn PCA + independent-GP emulator with ``fit``/``predict``/``save``/``load``."""

    backend = "sklearn"
    method = "pca_gp"
    settings_class = PCAGPSettings
    #: Whether common random numbers (noise shared between design points) are supported.
    supports_shared_noise = True
    #: Whether joint_covariance holds the covariance between points (otherwise zero there).
    gives_covariance_between_points = True

    def __init__(self, settings: PCAGPSettings, seed: int | None = None) -> None:
        if settings.backend != self.backend:
            raise ConfigError(f"{type(self).__name__} fits with back end {self.backend}, but these are the settings of "
                              f"emulator.backend {settings.backend}: use make_emulator, which chooses the class")
        self.settings = settings
        self.seed = seed
        self._state: dict[str, Any] | None = None

    # ------------------------------------------------------------------ fitting

    def fit(self, training: TrainingData, output_scale: np.ndarray | None = None) -> PCAGPEmulator:
        """Fit to ``training``.

        ``output_scale`` (one positive value per observable) is required with
        ``output_scaling: measurement_sd`` (see :func:`output_scale_for`) and rejected otherwise.
        """
        settings = self.settings
        if training.source is not None:
            raise PocketknifeError(
                "the training data carry source runs but this emulator uses the target runs only; they must not "
                "be ignored: set emulator.settings.multifidelity and build the emulator with make_emulator, or "
                "pass training.without_source()"
            )
        X = np.asarray(training.design, dtype=float)
        Y = np.asarray(training.outputs, dtype=float)
        n, p = X.shape
        m = Y.shape[1]
        check_pca_components(settings.min_components, n, m)
        noisy = settings.training_noise != "deterministic"
        between = settings.training_noise == "design_correlated_standard_errors"
        if between:
            training = training.recognize_independent_runs()
        shared = between and training.output_noise_factor is not None
        # Runs that share no noise: known noise of each run, whatever the format it came in.
        correlated = (settings.training_noise == "correlated_standard_errors"
                      or (between and not shared and training.output_corr is not None))
        if shared:
            require_shared_noise_support(settings, type(self))
        if between and not (shared or correlated):
            raise PocketknifeError(
                "emulator.settings.training_noise = 'design_correlated_standard_errors' requires the "
                "training-noise factor (inputs.simulation_correlation, HDF5, or inputs.simulation_replicates)"
            )
        if not shared and training.output_noise_factor is not None:
            raise PocketknifeError(
                "the training data carry noise correlated between design points but "
                f"emulator.settings.training_noise is {settings.training_noise!r}; it must not be ignored"
            )
        if noisy and training.output_se is None:
            raise PocketknifeError(
                f"emulator.settings.training_noise = {settings.training_noise!r} requires simulation "
                "standard errors (a 'standard_error' column in simulations.csv)"
            )
        if correlated and training.output_corr is None:
            raise PocketknifeError(
                "emulator.settings.training_noise = 'correlated_standard_errors' requires the training-noise "
                "correlation matrix (inputs.simulation_correlation)"
            )
        if not correlated and training.output_corr is not None:
            raise PocketknifeError(
                "the training data carry a noise correlation matrix but emulator.settings.training_noise is "
                f"{settings.training_noise!r}; it must not be ignored"
            )
        if not noisy and training.output_se is not None:
            raise PocketknifeError(
                "the training data carry simulation standard errors but emulator.settings.training_noise "
                "is 'deterministic'; they must not be ignored"
            )

        constant = training.constant_columns()
        if constant is not None:
            raise PocketknifeError(f"no emulator can be fitted: {constant}")
        lower, upper = X.min(axis=0), X.max(axis=0)
        unit_X = (X - lower) / (upper - lower)

        y_mean = Y.mean(axis=0)
        spread = Y.std(axis=0, ddof=0)
        if settings.output_scaling == "measurement_sd":
            if output_scale is None:
                raise PocketknifeError(
                    "emulator.settings.output_scaling = 'measurement_sd' requires the measurement standard "
                    "errors as output_scale (see output_scale_for)"
                )
            y_scale = np.array(output_scale, dtype=float)
            if y_scale.shape != (m,) or not np.all(np.isfinite(y_scale) & (y_scale > 0)):
                raise PocketknifeError(f"output_scale must hold {m} finite positive values")
        else:
            if output_scale is not None:
                raise PocketknifeError(
                    "output_scale was given but emulator.settings.output_scaling is 'standard'; it must not be ignored"
                )
            y_scale = spread
        Z = (Y - y_mean) / y_scale
        output_variance = float(Z.var(axis=0).sum())  # m with 'standard' scaling

        pca = self._fit_basis(Z, unit_X, training)
        k = int(pca.n_components_)
        scores = pca.transform(Z)
        residual = Z - pca.inverse_transform(scores)
        truncation_cov = residual.T @ residual / (n - 1)
        truncation_cov = 0.5 * (truncation_cov + truncation_cov.T)

        W = pca.components_
        noise_info: dict[str, Any] | None = None
        score_noise = np.zeros((n, k))
        varying_noise = score_noise  # the part that varies between design points, for the noise fractions
        noise_corr = np.array(training.output_corr, dtype=float) if correlated else None
        if noisy:
            A = np.asarray(training.output_se, dtype=float) / y_scale  # (n, m) standardized standard errors
            if shared:
                # Realized-output model: noise shared between design points is a smooth
                # function of the parameters that the data cannot tell apart from the simulator, so the
                # emulated function is the realized output, h + F xi.  Nothing is subtracted from the
                # truncation covariance; the projected run noise only caps each component's learned
                # independent-noise term (the part of the noise not shared between runs).
                F = np.asarray(training.output_noise_factor, dtype=float) / y_scale[None, :, None]  # (n, m, r)
                score_noise = (np.einsum("jl,ilr->ijr", W, F) ** 2).sum(axis=2)  # (n, k)
                varying_noise = _varying_noise_variance(F, W)
                noise_info = {"truncation_trace": float(np.trace(truncation_cov)),
                              "truncation_note": "training residual covariance of the realized outputs, "
                              "nothing subtracted (the shared noise is part of the emulated function)"}
            else:
                score_noise = _projected_noise_variance(A, W, noise_corr)  # (n, k): diag(W N_i W^T)
                varying_noise = score_noise
                mean_noise = _mean_noise_covariance(A, noise_corr)  # mean_i N_i
                truncation_cov, noise_info = _remove_truncation_noise(truncation_cov, mean_noise, W)
            noise_info["mean_standardized_noise_variance_by_observable"] = (A**2).mean(axis=0).tolist()
            noise_info["mean_noise_variance_over_output_variance"] = float(
                (A**2).mean(axis=0).sum() / output_variance)
            if correlated:
                off = ~np.eye(m, dtype=bool)
                batch = noise_corr if noise_corr.ndim == 3 else noise_corr[None]
                noise_info["noise_correlation"] = {
                    "shared_by_all_design_points": noise_corr.ndim == 2,
                    "max_abs_offdiagonal": float(np.abs(batch[:, off]).max()) if off.any() else 0.0,
                    "min_eigenvalue": float(np.linalg.eigvalsh(batch)[:, 0].min()),
                }
            if between and not shared:
                noise_info["independent_runs"] = INDEPENDENT_RUNS_NOTE
            if shared:
                noise_info["noise_correlation"] = {
                    "between_design_points": True,
                    "rank": int(F.shape[2]),
                }

        averaged = self.settings.hyperparameters == "averaged"
        if shared:
            interpolation = _factor_length_scales(unit_X, F)
            # Averaged hyperparameters: the noise not shared between runs is set to the share that the other runs'
            # noise does not predict.  Learned from few runs it is uncertain, and mostly wrong: near 0 at the best
            # fit, too large under a flat prior; set, the averaged GPs were calibrated best.
            set_share = _private_share_of(interpolation[1], 0.0)
        seeds = np.random.SeedSequence(self.seed).generate_state(k)
        gps, fit_info, score_sds, independent = [], [], [], []
        for j in range(k):
            kernel = ConstantKernel(1.0, CONSTANT_BOUNDS) * Matern(
                length_scale=np.full(p, INITIAL_LENGTH_SCALE),
                length_scale_bounds=LENGTH_SCALE_BOUNDS,
                nu=2.5,
            )
            # GaussianProcessRegressor(normalize_y=True) adds alpha in normalized-target units, so the
            # projected training-noise variance is divided by the score variance (ddof=0, as scikit-learn).
            score_var = float(np.var(scores[:, j]))
            score_sds.append(float(np.sqrt(score_var)))
            gp_inputs = unit_X
            cap = None
            if shared:
                # The part of the noise independent between runs, removed for the prediction: a learned
                # white-noise term, capped at the score's mean projected run noise (normalized units), or known.
                run_noise = float(score_noise[:, j].mean() / score_var)
                alpha = settings.jitter
                if averaged:
                    level = set_share * run_noise
                    alpha += level
                else:
                    kernel, cap = _with_independent_noise(kernel, run_noise)
            else:
                alpha = settings.jitter + score_noise[:, j] / score_var if noisy else settings.jitter
            gp, info = self._fit_gp(j, gp_inputs, scores[:, j], kernel, alpha, int(seeds[j]), training.parameter_names)
            if shared:
                if not averaged:
                    level = _strip_independent_noise(gp)
                independent.append(level * score_var)  # score units
                _describe_independent_noise(info, j, level, cap)
            if noisy:
                fraction = float(varying_noise[:, j].mean() / score_var)
                info["training_noise_fraction_of_score_variance"] = fraction
                info["training_noise_sd_range_score_units"] = [
                    float(np.sqrt(score_noise[:, j].min())),
                    float(np.sqrt(score_noise[:, j].max())),
                ]
                if shared:
                    # Mean correlation of this score's noise between distinct design points.
                    g = np.einsum("l,ilr->ir", W[j], F)
                    total = float((g.sum(axis=0) ** 2).sum())
                    own = float((g**2).sum())
                    info["training_noise_mean_between_point_correlation"] = (
                        (total - own) / ((n - 1) * own) if own > 0 and n > 1 else None
                    )
                if fraction > NOISE_DOMINATED_FRACTION:
                    info["notes"].append(
                        f"PCA component {j + 1}: training noise is {fraction:.0%} of the score variance "
                        "across the design; this component is noise dominated"
                    )
            for message in info["warnings"]:
                warnings.warn(message, PocketknifeWarning, stacklevel=2)
            gps.append(gp)
            fit_info.append(info)

        self._state = {
            "parameter_names": tuple(training.parameter_names),
            "observable_ids": tuple(training.observable_ids),
            "training_design_ids": tuple(training.design_ids),
            "input_lower": lower,
            "input_upper": upper,
            "output_mean": y_mean,
            "output_scale": y_scale,
            "standardized_variance": output_variance,
            "pca": pca,
            "components": pca.components_.copy(),
            "pca_mean": pca.mean_.copy(),
            "truncation_cov": truncation_cov,
            # The treatment used: design_correlated_standard_errors only if runs do share noise.
            "training_noise": "correlated_standard_errors" if between and not shared else settings.training_noise,
            "training_noise_info": noise_info,
            "noise_correlation": noise_corr,
            "noise_rank": int(F.shape[2]) if shared else None,
            "score_sd": np.array(score_sds),
            "gps": gps,
            "gp_info": fit_info,
        }
        if shared:
            self._state.update(_realized_noise_state(unit_X, F, W, score_noise, np.array(independent), interpolation))
            noise_info.update(_realized_noise_info(self._state, score_noise))
            if averaged:
                noise_info.update(independent_noise_set=True, independent_noise_note=SET_NOISE_NOTE)
        return self

    def _fit_basis(self, Z: np.ndarray, unit_X: np.ndarray, training: TrainingData) -> PCA:
        """The principal components of the scaled outputs ``Z``."""
        k = self.settings.pca_components
        pca = PCA(n_components=k, svd_solver="full").fit(Z)
        eigenvalues = pca.explained_variance_
        if eigenvalues[-1] <= MIN_EIGENVALUE_RATIO * eigenvalues[0]:
            raise ConfigError(
                f"emulator.settings.pca_components = {k}: component {k} carries no variance "
                f"(eigenvalue ratio {eigenvalues[-1] / eigenvalues[0]:.2e}); use fewer components"
            )
        return pca

    def _fit_gp(self, j: int, unit_X: np.ndarray, y: np.ndarray, kernel, alpha, seed: int, parameter_names):
        """One retained score's GP and its metadata entry.  ``alpha``: the known noise (jitter included) over
        the variance of ``y``."""
        if self.settings.hyperparameters == "averaged":
            y_mean, y_sd = float(y.mean()), float(y.std())
            target = (y - y_mean) / y_sd
            noise = np.broadcast_to(np.asarray(alpha, dtype=float), len(y))
            draws, chain = sample_hyperparameters(unit_X, target, noise, self.settings.averaging or AveragingSettings(),
                                                  seed)
            with ill_conditioned_as_error(j + 1):
                gp = AveragedGP(unit_X, target, noise, draws, y_mean, y_sd)
            return gp, describe_averaged(gp, chain, j, seed, parameter_names)
        optimizer = RecordingLBFGSB()
        gp = GaussianProcessRegressor(
            kernel=kernel,
            optimizer=optimizer,
            alpha=alpha,
            normalize_y=True,
            n_restarts_optimizer=self.settings.optimizer_restarts,
            random_state=seed,
        )
        # scikit-learn's own "close to the bound" ConvergenceWarnings are replaced by the explicit
        # bound checks and per-run optimizer records in _describe_gp.
        with warnings.catch_warnings(), ill_conditioned_as_error(j + 1):
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(unit_X, y)
        return gp, _describe_gp(gp, j, seed, parameter_names, optimizer.runs)

    # ------------------------------------------------------------------ properties

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    def _require_fitted(self) -> dict[str, Any]:
        if self._state is None:
            raise PocketknifeError("the emulator has not been fitted")
        return self._state

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return self._require_fitted()["parameter_names"]

    @property
    def observable_ids(self) -> tuple[str, ...]:
        return self._require_fitted()["observable_ids"]

    @property
    def input_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The bounds that scale the inputs to the unit box."""
        state = self._require_fitted()
        return state["input_lower"].copy(), state["input_upper"].copy()

    @property
    def training_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The range of the design points it was fitted on: outside it, the emulator extrapolates."""
        return self.input_bounds

    @property
    def pca(self) -> PCA:
        return self._require_fitted()["pca"]

    @property
    def output_scaling(self) -> tuple[np.ndarray, np.ndarray]:
        state = self._require_fitted()
        return state["output_mean"].copy(), state["output_scale"].copy()

    @property
    def training_noise(self) -> str:
        """How the (target) runs' noise was treated: the configured mode, except that runs which share no
        noise under ``design_correlated_standard_errors`` are treated as ``correlated_standard_errors``."""
        return self._require_fitted().get("training_noise", "deterministic")

    @property
    def semantics(self) -> str:
        text = uncertainty_semantics(self.training_noise)
        if self.settings.hyperparameters == "optimized":
            return text
        return text.replace(PLUG_IN_SEMANTICS, AVERAGED_SEMANTICS).replace(LEARNED_NOISE_SEMANTICS, SET_NOISE_SEMANTICS)

    @property
    def noise_correlation(self) -> np.ndarray | None:
        """Training-noise correlation between observables: (m, m) if shared by all design points,
        (n_train, m, m) if given per training point, None for independent or no noise."""
        corr = self._require_fitted().get("noise_correlation")
        return None if corr is None else corr.copy()

    def _target_correlation(self, n: int, noise_corr: np.ndarray | None) -> np.ndarray | None:
        """Noise correlation of ``n`` target points: given, or the shared training one."""
        if noise_corr is not None:
            noise_corr = np.asarray(noise_corr, dtype=float)
            if self.training_noise != "correlated_standard_errors":
                raise PocketknifeError("a noise correlation was given, but the emulator models independent noise")
            return noise_corr
        stored = self._require_fitted().get("noise_correlation")
        if stored is not None and stored.ndim == 3:
            raise PocketknifeError(
                "the training-noise correlation was given per design point: pass the targets' own "
                f"correlation matrices ({n}, m, m) as noise_corr"
            )
        return stored

    def _standardized_factor(self, noise_factor) -> np.ndarray:
        """A noise factor (n, m, r) in standardized output units, checked against the training one (of any
        rank if the training runs share no noise: the targets' noise is then independent of theirs)."""
        state = self._require_fitted()
        rank = state.get("noise_rank")
        if rank is None and self.settings.training_noise != "design_correlated_standard_errors":
            raise PocketknifeError("a noise factor was given, but the emulator's training noise is not "
                                   "correlated between design points")
        F = np.asarray(noise_factor, dtype=float)
        if F.ndim == 2:
            F = F[None]
        m = len(state["observable_ids"])
        if F.ndim != 3 or F.shape[1] != m or (rank is not None and F.shape[2] != rank):
            raise PocketknifeError(f"noise factor must have shape (n_point, {m}, {'r' if rank is None else rank}); "
                                   f"got {F.shape}")
        return F / state["output_scale"][None, :, None]

    def _local_factor(self, unit_X: np.ndarray) -> np.ndarray:
        """Phi(x), (n, m, r) in standardized units: the training noise factor averaged over the design
        points near each point (Gaussian kernel weights, length scales chosen by leave-one-out, see
        :func:`_factor_length_scales`), an estimate of the shared noise at x."""
        state = self._require_fitted()
        weights = _kernel_weights(state["noise_train_inputs"], unit_X, state["factor_length_scales"])
        return np.einsum("pi,ilr->plr", weights, state["noise_factor_train"])

    def _simulation_noise(self, noise_factor, n: int, output: str = "cov") -> np.ndarray:
        """The noise that ``n`` simulations with this factor F add to the emulated function, standardized: its
        covariance (n, m, m), or with ``output`` "var" its diagonal (n, m).  Simulations that share the
        training random numbers add pi F F^T (see :meth:`_shared_terms`); beside training runs that share
        no noise, all of F F^T."""
        F = self._standardized_factor(noise_factor)
        if len(F) != n:
            raise PocketknifeError(f"noise factor has {len(F)} points, but {n} prediction points were given")
        return self._private_share * (np.einsum("plr,pqr->plq", F, F) if output == "cov" else (F**2).sum(axis=2))

    @property
    def _private_share(self) -> float:
        """The share pi of a simulation's noise that the training runs do not share: all of it if none do."""
        return self._require_fitted().get("private_noise_share", 1.0)

    def _component_predictions(self, unit_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """GP predictive means and variances of the retained scores at scaled points, each (n, k)."""
        state = self._require_fitted()
        n, k = len(unit_X), len(state["gps"])
        mean, var = np.empty((n, k)), np.empty((n, k))
        for j, gp in enumerate(state["gps"]):
            mu, sd = gp.predict(self._gp_inputs(j, unit_X), return_std=True)
            mean[:, j], var[:, j] = mu, sd**2
        return mean, var

    def _shared_terms(self, unit_X: np.ndarray, noise_factor, output: str = "cov"):
        """Per-component predictions and the noise term, with noise correlated between design points
        (the realized-output model).

        The GPs emulate the realized output g = h + F xi: the simulator plus this realization of the
        noise shared between runs, a smooth function of the parameters.  Each GP's learned
        independent-noise term (the noise not shared between runs) is left out of its prediction.

        * Latent output (``noise_factor`` None): h(x) = g(x) - F(x) xi, so its error adds the realized
          noise at x, taken as Phi(x) xi with Phi the locally averaged training factor
          (:meth:`_local_factor`): the noise term is Phi Phi^T.
        * A simulation that shares the training random numbers, with factor F: its value is g(x) plus
          its noise not shared between runs, taken as pi F F^T, with pi the share of the noise that the
          neighbours' noise does not predict (``private_noise_share``, the factor's leave-one-out error).

        Returns the score means u and variances v (n, k); then, unless ``output`` is "components", the
        GP variances again (the "signal" part, all of v) and the noise term: (n, m, m) for "cov", its
        diagonal (n, m) for "var", or (latent only) the scores' xi coefficients W_j Phi (n, k, r) for
        "coefficients".  Phi (n m r numbers) is never held for all points: they are processed in
        chunks, so many points with a high-rank factor fit in memory.
        """
        state = self._require_fitted()
        u, v = self._component_predictions(unit_X)
        if output == "components":
            return u, v, None, None
        W = state["components"]
        n, (k, m) = len(unit_X), W.shape
        if noise_factor is not None:
            if output == "coefficients":
                raise PocketknifeError("noise coefficients are defined for the latent output only")
            return u, v, v, self._simulation_noise(noise_factor, n, output)
        r = state["noise_rank"]
        shapes = {"cov": (n, m, m), "var": (n, m), "coefficients": (n, k, r)}
        noise = np.empty(shapes[output])
        # Per point: Phi (m x r) and the distances to the training points (n_train x n_parameter).
        chunk = max(1, SHARED_CHUNK_ELEMENTS // max(m * r, state["noise_train_inputs"].size))
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            Phi = self._local_factor(unit_X[rows])
            if output == "cov":
                noise[rows] = np.einsum("plr,pqr->plq", Phi, Phi)
            elif output == "var":
                noise[rows] = (Phi**2).sum(axis=2)
            else:
                noise[rows] = np.einsum("jl,plr->pjr", W, Phi)
        return u, v, v, noise

    def _require_factor_if_shared(self, noise_factor) -> None:
        if noise_factor is None and self._require_fitted().get("noise_rank") is not None:
            raise PocketknifeError("the training noise is correlated between design points: pass the targets' "
                                   "noise factor (n, m, r) as noise_factor")

    def component_noise_variance(self, output_se: np.ndarray, noise_corr: np.ndarray | None = None,
                                 noise_factor: np.ndarray | None = None) -> np.ndarray:
        """Variance that output noise with standard errors ``output_se`` (n, m) adds to each retained
        score, (n, k): the diagonal of W N_i W^T.  ``noise_corr`` is the targets' noise correlation,
        (m, m) or (n, m, m); by default the shared training correlation (identity if independent).
        With noise correlated between design points, give the targets' ``noise_factor`` instead: a
        simulation sharing the training random numbers differs from the emulated realized output by its
        noise not shared between runs, pi W F F^T W^T (see :meth:`_shared_terms`)."""
        state = self._require_fitted()
        self._require_factor_if_shared(noise_factor)
        if noise_factor is not None:
            F = self._standardized_factor(noise_factor)
            return self._private_share * (np.einsum("jl,ilr->ijr", state["components"], F) ** 2).sum(-1)
        A = np.atleast_2d(output_se) / state["output_scale"]
        R = self._target_correlation(len(A), noise_corr)
        return _projected_noise_variance(A, state["components"], R)

    def residual_noise_variance(self, output_se: np.ndarray, noise_corr: np.ndarray | None = None,
                                noise_factor: np.ndarray | None = None) -> np.ndarray:
        """Variance that output noise adds to each standardized PCA-reconstruction residual, (n, m):
        the diagonal of P N_i P with P = I - W^T W.  ``noise_corr`` and ``noise_factor`` as in
        component_noise_variance."""
        state = self._require_fitted()
        self._require_factor_if_shared(noise_factor)
        W = state["components"]
        P = np.eye(W.shape[1]) - W.T @ W
        if noise_factor is not None:
            F = self._standardized_factor(noise_factor)
            return self._private_share * (np.einsum("al,ilr->iar", P, F) ** 2).sum(-1)
        A = np.atleast_2d(output_se) / state["output_scale"]
        return _projected_noise_variance(A, P, self._target_correlation(len(A), noise_corr))

    @property
    def truncation_cov_standardized(self) -> np.ndarray:
        """Truncation covariance in standardized output units."""
        return self._require_fitted()["truncation_cov"].copy()

    @property
    def truncated_fraction(self) -> float:
        """The truncation covariance's share of the outputs' whole variance (NaN if these runs' outputs do not vary,
        as the target's may not with source runs)."""
        truncation = self._require_fitted()["truncation_cov"]
        whole = self.standardized_variance
        # Not whole > 0: the computed variance of outputs that do not vary is a rounding error.
        return float(np.trace(truncation) / whole) if whole > NO_VARIANCE * len(truncation) else float("nan")

    @property
    def standardized_variance(self) -> float:
        """The variance of the (target) training outputs in standardized units, summed over the observables."""
        # Emulators saved before this was stored: the number of observables (right for one fidelity, scaled by its spread).
        state = self._require_fitted()
        return float(state.get("standardized_variance", len(state["truncation_cov"])))

    def truncation_directions(self, eigenvalues: np.ndarray) -> np.ndarray:
        """Which eigenvalues of the standardized truncation covariance are variance, and not rounding errors of the
        largest one or of the outputs' whole variance (as when the components reproduce every observable)."""
        return eigenvalues > max(1e-10 * float(np.max(eigenvalues)), NO_VARIANCE * self.standardized_variance)

    @property
    def nothing_truncated(self) -> bool:
        """Whether the components reproduce the training outputs up to rounding errors."""
        return bool(np.trace(self._require_fitted()["truncation_cov"]) <= NO_VARIANCE * self.standardized_variance)

    @property
    def truncation_cov(self) -> np.ndarray:
        """Truncation covariance in original output units (theta-independent)."""
        state = self._require_fitted()
        s = state["output_scale"]
        return state["truncation_cov"] * np.outer(s, s)

    def check_compatible(self, parameter_names, observable_ids) -> None:
        """Raise if the emulator's parameter or observable order differs."""
        if tuple(parameter_names) != self.parameter_names:
            raise PocketknifeError(
                f"emulator parameters {list(self.parameter_names)} differ from {list(parameter_names)}"
            )
        if tuple(observable_ids) != self.observable_ids:
            raise PocketknifeError("emulator observables differ from the dataset's observables or order")

    # ------------------------------------------------------------------ prediction

    def _as_points(self, points) -> np.ndarray:
        names = self.parameter_names
        if isinstance(points, pd.DataFrame):
            missing = [n for n in names if n not in points.columns]
            if missing:
                raise PocketknifeError(f"prediction points lack parameter column(s) {missing}")
            points = points[list(names)].to_numpy(dtype=float)
        X = np.asarray(points, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != len(names):
            raise PocketknifeError(
                f"prediction points must have shape (n_point, {len(names)}) in order {list(names)}; "
                f"got {X.shape}"
            )
        if not np.all(np.isfinite(X)):
            raise PocketknifeError("prediction points contain non-finite values")
        return X

    def _gp_inputs(self, j: int, unit_X: np.ndarray) -> np.ndarray:
        """GP inputs of component ``j`` at scaled points (the same for every component here)."""
        return self._gp_location(unit_X)

    def _gp_location(self, unit_X: np.ndarray) -> np.ndarray:
        """The GP inputs that locate a prediction point (the multifidelity emulator adds its fidelity)."""
        return unit_X

    def predict_components(self, points, noise_factor: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """GP predictive means and variances of the retained scores, each (n_point, k).

        With ``noise_factor`` (n_point, m, r), only for training noise correlated between design points: of
        the scores of simulations that share the training random numbers, with that factor.  Their means
        are the latent output's; their variances add the simulations' noise not shared between runs,
        pi (W F F^T W^T)_jj (see :meth:`_shared_terms`).
        """
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        u, v = self._component_predictions(unit_X)
        if noise_factor is None:
            return u, v
        given = len(self._standardized_factor(noise_factor))
        if given != len(X):
            raise PocketknifeError(f"noise factor has {given} points, but {len(X)} prediction points were given")
        return u, v + self.component_noise_variance(None, noise_factor=noise_factor)

    def predict(self, points, noise_factor: np.ndarray | None = None) -> Prediction:
        """Mean ``(n_point, n_obs)`` and covariance ``(n_point, n_obs, n_obs)`` in original units.

        By default, of the latent simulator output (noise-free).  With ``noise_factor`` (n_point, m, r),
        only for training noise correlated between design points, of the *simulated* values of
        simulations that share the training random numbers and whose noise has that factor.

        With noise correlated between design points the GPs emulate the realized output (the simulator
        plus this realization of the shared noise); the mean is theirs for both, and the covariance adds
        the latent output's or the simulations' noise term (see :meth:`_shared_terms`).  If the training
        runs turned out to share no noise, they are emulated as in the other noisy modes, and simulations
        with a ``noise_factor`` add all of their noise.
        """
        state = self._require_fitted()
        W, c = state["components"], state["pca_mean"]
        y_mean, y_scale = state["output_mean"], state["output_scale"]
        if state.get("noise_rank") is not None:
            X = self._as_points(points)
            unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
            u, v, _, noise = self._shared_terms(unit_X, noise_factor, output="cov")
            cov_z = np.einsum("ki,pk,kj->pij", W, v, W) + noise + state["truncation_cov"]
        else:
            u, v = self.predict_components(points)
            cov_z = np.einsum("ki,pk,kj->pij", W, v, W) + state["truncation_cov"]
            if noise_factor is not None:
                cov_z = cov_z + self._simulation_noise(noise_factor, len(u))
        mean = y_mean + y_scale * (u @ W + c)
        if noise_factor is not None:  # the scores of the simulated values: their noise in the retained components
            v = v + self.component_noise_variance(None, noise_factor=noise_factor)
        semantics = self.semantics if noise_factor is None else NOISY_VALUE_SEMANTICS
        cov = cov_z * np.outer(y_scale, y_scale)
        cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
        return Prediction(
            mean=mean,
            cov=cov,
            observable_ids=state["observable_ids"],
            semantics=semantics,
            component_mean=u,
            component_var=v,
        )

    def joint_covariance(self, points) -> np.ndarray:
        """Covariance of the latent prediction errors at ``points`` jointly, (n, m, n, m) in original units:
        block (p, q) is the covariance between the errors at points p and q; the diagonal blocks are
        :meth:`predict`'s covariances.

        Each retained score's GP error is correlated between points (its posterior covariance).  With
        noise correlated between design points, the realized noise that separates the latent output
        from the emulated one is too, Phi_p Phi_q^T (see :meth:`_shared_terms`): the errors at nearby
        points share much of their size.  The truncation error is taken as independent between points,
        as in the likelihood.  Memory grows as (n m)^2.
        """
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        W = state["components"]
        n, m = len(X), W.shape[1]
        cov = np.zeros((n, m, n, m))
        if state.get("noise_rank") is not None:
            Phi = self._local_factor(unit_X)
            cov += np.einsum("plr,qar->plqa", Phi, Phi)
        for j, gp in enumerate(state["gps"]):
            _, c = gp.predict(self._gp_inputs(j, unit_X), return_cov=True)
            cov += c[:, None, :, None] * np.outer(W[j], W[j])[None, :, None, :]
        index = np.arange(n)
        cov[index, :, index, :] += state["truncation_cov"]
        scale = state["output_scale"]
        flat = (cov * scale[None, :, None, None] * scale[None, None, None, :]).reshape(n * m, n * m)
        return (0.5 * (flat + flat.T)).reshape(n, m, n, m)

    def outputs_from_components(self, u: np.ndarray) -> np.ndarray:
        """Observables (original units) from retained scores ``u`` (..., k), without truncation error."""
        state = self._require_fitted()
        return state["output_mean"] + state["output_scale"] * (u @ state["components"] + state["pca_mean"])

    def predict_marginal(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and variance per observable, each (n_point, n_obs): the diagonal of
        :meth:`predict` without forming the covariance matrices (fast for many points)."""
        state = self._require_fitted()
        W, scale = state["components"], state["output_scale"]
        if state.get("noise_rank") is not None:
            X = self._as_points(points)
            unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
            u, v, _, noise = self._shared_terms(unit_X, None, output="var")
            var = v @ W**2 + noise + np.diag(state["truncation_cov"])
            return self.outputs_from_components(u), var * scale**2
        u, v = self.predict_components(points)
        var = v @ W**2 + np.diag(state["truncation_cov"])
        return self.outputs_from_components(u), var * scale**2

    def noise_covariance(self, points, noise_factor: np.ndarray | None = None) -> np.ndarray:
        """The noise term of :meth:`predict`'s covariance, (n_point, m, m) in original units, without the GP
        and truncation terms: the latent output's Phi Phi^T, or with ``noise_factor`` the simulations'
        pi F F^T (see :meth:`_shared_terms`).  Only with noise correlated between design points; used
        when the likelihood leaves out the emulator uncertainty but the noise is still in play.  If the
        training runs share no noise, the latent output has no such term (zeros)."""
        state = self._require_fitted()
        X = self._as_points(points)
        if state.get("noise_rank") is None:
            if self.settings.training_noise != "design_correlated_standard_errors":
                raise PocketknifeError("noise_covariance needs training noise correlated between design points")
            m, s = len(state["observable_ids"]), state["output_scale"]
            if noise_factor is None:
                return np.zeros((len(X), m, m))
            return self._simulation_noise(noise_factor, len(X)) * np.outer(s, s)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        s = state["output_scale"]
        cov = self._shared_terms(unit_X, noise_factor, output="cov")[3] * np.outer(s, s)
        return 0.5 * (cov + np.swapaxes(cov, -1, -2))

    def sample_component_functions(self, points, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Joint draws of the retained-score GP functions at ``points``: (n_draws, n_point, k).

        Each draw is one plausible emulator (latent function, no training noise, no truncation
        error), correlated across the points; the components are independent.  With training noise
        correlated between design points, the latent output also differs from the emulated realized
        output by the realized noise, Phi(x) xi (see :meth:`_shared_terms`): it is drawn with one xi
        per draw, common to every component and point, so the draws have the cross-component structure
        of :meth:`predict` within the retained components.
        """
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        n, k = X.shape[0], len(state["gps"])
        draws = np.empty((n_draws, n, k))
        shared = state.get("noise_rank") is not None
        if shared:
            coefficients = self._shared_terms(unit_X, None, output="coefficients")[3]  # (n, k, r)
            xi = rng.standard_normal((n_draws, coefficients.shape[2]))
        for j, gp in enumerate(state["gps"]):
            if isinstance(gp, AveragedGP):
                draws[:, :, j] = gp.sample(self._gp_inputs(j, unit_X), n_draws, rng,
                                           _covariance_root)
                if shared:
                    draws[:, :, j] += xi @ coefficients[:, j, :].T
                continue
            mean, cov = gp.predict(self._gp_inputs(j, unit_X), return_cov=True)
            if shared:
                mean = mean + xi @ coefficients[:, j, :].T
            draws[:, :, j] = mean + rng.standard_normal((n_draws, n)) @ _covariance_root(cov).T
        return draws

    def transform_outputs(self, outputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project outputs onto retained components: (scores, standardized residual)."""
        state = self._require_fitted()
        Z = (np.atleast_2d(outputs) - state["output_mean"]) / state["output_scale"]
        scores = state["pca"].transform(Z)
        return scores, Z - state["pca"].inverse_transform(scores)

    # ------------------------------------------------------------------ persistence

    def metadata(self) -> dict[str, Any]:
        state = self._require_fitted()
        pca = state["pca"]
        trunc = state["truncation_cov"]
        trunc_eigen = np.linalg.eigvalsh(trunc)
        rank = int(np.sum(self.truncation_directions(trunc_eigen)))
        return {
            "format_version": FORMAT_VERSION,
            "backend": self.backend,
            "method": self.method,
            "settings": self.settings.model_dump(mode="json"),
            "seed": self.seed,
            "parameter_names": list(state["parameter_names"]),
            "observable_ids": list(state["observable_ids"]),
            "training_design_ids": list(state["training_design_ids"]),
            "n_train": len(state["training_design_ids"]),
            "input_scaling": {
                "method": "training_bounds",
                "lower": state["input_lower"].tolist(),
                "upper": state["input_upper"].tolist(),
                "note": "fixed at fit time; prior changes do not alter it",
            },
            "output_scaling": {
                "method": self.settings.output_scaling,
                "mean": state["output_mean"].tolist(),
                "scale": state["output_scale"].tolist(),
                **({"ddof": 0} if self.settings.output_scaling == "standard" else
                   {"note": "scale = measurement standard errors (sqrt of the measurement covariance diagonal); "
                            "measured values are not used"}),
            },
            "pca": {
                "n_components": int(pca.n_components_),
                "svd_solver": "full",
                "explained_variance": pca.explained_variance_.tolist(),
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                "retained_variance_fraction": float(pca.explained_variance_ratio_.sum()),
                "components": pca.components_.tolist(),
                "mean": pca.mean_.tolist(),
            },
            "training_noise": {
                "mode": self.training_noise,
                **(
                    {"model": "outputs are exact simulator evaluations"}
                    if self.training_noise == "deterministic"
                    else {
                        "model": "simulated value = latent simulator mean + Gaussian noise with the supplied "
                        "standard error, "
                        + (
                            "correlated between observables and between design points by the supplied factor "
                            "(common random numbers). The emulated function is the realized output, the simulator "
                            "plus this realization of the noise shared between design points; each retained "
                            "component's GP "
                            + ("learns a noise term independent between design points (capped at its projected supplied "
                               "noise, left out of predictions)" if self.settings.hyperparameters == "optimized" else
                               "has a noise term independent between design points (pi times its projected supplied "
                               "noise, left out of predictions)")
                            + ". The latent prediction adds the "
                            "realized noise at the point, Phi(x) Phi(x)^T (Phi: the factor averaged over nearby "
                            "design points); a simulation sharing the training random numbers, with factor F, "
                            "adds pi F F^T (pi: the factor's leave-one-out error, the share its neighbours do not predict)"
                            if self.training_noise == "design_correlated_standard_errors"
                            else (
                                "correlated between observables by the supplied "
                                + ("matrix (shared by all design points)"
                                   if state["noise_correlation"].ndim == 2 else "per-design-point matrices")
                                if self.training_noise == "correlated_standard_errors"
                                else "independent between observables"
                            )
                            + "; independent between design points; the per-point projected noise variance is the "
                            "GP observation noise of each retained component (cross-component noise correlation "
                            "is neglected)"
                        ),
                        **state["training_noise_info"],
                    }
                ),
            },
            "truncation": {
                "method": "training_residual",
                "definition": "S = R^T R / (n_train - 1), R = standardized training outputs minus "
                "their reconstruction from the retained components; constant in theta; in-sample"
                + (
                    "; the expected training-noise contribution P mean(N_i) P is subtracted and the result "
                    "clipped to positive semidefinite"
                    if self.training_noise in ("independent_standard_errors", "correlated_standard_errors")
                    else "; nothing subtracted: the noise shared between design points is part of the emulated "
                    "realized output"
                    if self.training_noise == "design_correlated_standard_errors"
                    else ""
                ),
                "trace_standardized": float(np.trace(trunc)),
                "fraction_of_standardized_variance": self.truncated_fraction,
                "rank": rank,
                "sd_original_units": np.sqrt(np.clip(np.diag(self.truncation_cov), 0, None)).tolist(),
            },
            "jitter": {
                "value": self.settings.jitter,
                "applied_to": "diagonal of each component GP kernel matrix (normalized target units)",
                "meaning": "numerical regularization; not a training-noise model",
            },
            "gaussian_processes": state["gp_info"],
            "uncertainty_semantics": self.semantics,
            "versions": self._versions(),
        }

    def save(self, directory: str | Path) -> Path:
        """Write ``model.joblib`` (fitted objects) and ``metadata.json`` into ``directory``."""
        state = self._require_fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / "model.joblib"
        if model_path.exists():
            raise PocketknifeError(f"refusing to overwrite an existing emulator at {model_path}")
        payload = {
            "format_version": FORMAT_VERSION,
            "method": self.method,
            "backend": self.backend,
            "settings": self.settings.model_dump(mode="json"),
            "seed": self.seed,
            "state": state,
            "versions": self._versions(),
            "reference": self._reference_prediction(),
        }
        joblib.dump(payload, model_path)
        write_json(directory / "metadata.json", self.metadata())  # last and whole: it marks a complete copy
        return directory

    @classmethod
    def _versions(cls) -> dict[str, str]:
        """Versions the fitted objects and their predictions depend on (saved, and named if loading fails)."""
        from . import __version__

        return {"bayesian-pocketknife": __version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__}

    def _reference_prediction(self) -> dict[str, np.ndarray]:
        """The prediction at the centre of the training runs: saved, and compared on load."""
        prediction = self.predict(np.mean(self.training_bounds, axis=0)[None])
        return {"mean": prediction.mean[0], "sd": prediction.sd[0]}

    @classmethod
    def _unusable(cls, directory: Path, problem: str) -> PocketknifeError:
        """The error for a saved emulator that does not work here, with the versions it was saved with."""
        try:
            saved = json.loads((directory / "metadata.json").read_text()).get("versions", {})
        except (OSError, ValueError):
            saved = {}

        def text(versions: dict[str, str]) -> str:
            return ", ".join(f"{name} {version}" for name, version in versions.items()) or "unknown versions"

        return PocketknifeError(f"{directory}: the saved emulator {problem}. It was saved with {text(saved)}; installed "
                                f"are {text(cls._versions())}. Fit it again, or install the versions it was saved with")

    @classmethod
    def load(cls, directory: str | Path) -> PCAGPEmulator:
        """Load an emulator saved by :meth:`save`.

        The model file is a pickle: load only files from trusted sources.  It is refused if this installation cannot
        read it, or if it no longer predicts what it predicted when it was saved.
        """
        directory = Path(directory)
        model_path = directory / "model.joblib"
        if not model_path.is_file():
            raise PocketknifeError(f"no saved emulator at {model_path}")
        refused = PocketknifeError(
            f"{model_path}: fitted by BayesianPocketknife before 0.9 with training noise correlated between "
            "design points, whose treatment has changed; fit it again"
        )
        try:
            with warnings.catch_warnings():  # scikit-learn's, for every object: the prediction is compared below
                warnings.simplefilter("ignore", InconsistentVersionWarning)
                payload = joblib.load(model_path)
        except Exception as error:  # objects of another version can fail in any way
            if "SharedNoiseKernel" in str(error):  # in its GPs, removed in 0.9
                raise refused from None
            raise cls._unusable(directory, f"cannot be read ({type(error).__name__}: {error})") from error
        if payload.get("format_version") != FORMAT_VERSION or payload.get("method") != cls.method:
            raise PocketknifeError(f"{model_path}: unsupported emulator format")
        if payload.get("backend", cls.backend) != cls.backend:
            raise PocketknifeError(f"{model_path}: saved by the emulator of back end {payload['backend']}, not "
                                   f"{cls.backend}; load it with load_emulator, which chooses the class")
        if "noise_KinvG" in payload["state"]:
            raise refused
        reference = payload.get("reference")
        try:
            emulator = cls(cls.settings_class.model_validate(payload["settings"]), seed=payload["seed"])
            emulator._state = payload["state"]
            now = None if reference is None else emulator._reference_prediction()
        except Exception as error:
            raise cls._unusable(directory, f"cannot be used ({type(error).__name__}: {error})") from error
        if reference is None:  # saved before 1.0
            saved, current = payload["versions"], cls._versions()
            if any(current.get(name) != version for name, version in saved.items()):
                warnings.warn(f"emulator saved with {saved}, loaded with {current}; predictions may differ",
                              PocketknifeWarning, stacklevel=2)
            return emulator
        # Rounding is far below 1 % of the error bar, or 1e-5 of the outputs' scale where that is smaller.
        tolerance = 0.01 * reference["sd"] + 1e-5 * emulator._state["output_scale"]
        if not all(np.all(np.abs(now[key] - reference[key]) <= tolerance) for key in reference):
            raise cls._unusable(directory, "gives other predictions than when it was saved")
        return emulator


def ignored_noise_error(noise_covs: np.ndarray, measurement_cov: np.ndarray, observable_ids) -> dict[str, Any]:
    """Size of the error the shared training noise leaves in the latent emulator mean, which a likelihood
    without emulator uncertainty ignores.

    ``noise_covs`` (n_point, m, m): the latent ``noise_covariance`` at the points, in original units.
    Returns its variance per observable relative to the measurement variance (median over the points
    and largest), and the mean extra likelihood chi2 per observable at the true parameters,
    tr(C_meas^-1 N) / m (scale parameters at 1).  Under the emulator's own error model, real data
    would show this extra chi2; closure mocks and cross-validation cannot.
    """
    N = np.asarray(noise_covs, dtype=float)
    C = np.asarray(measurement_cov, dtype=float)
    m = C.shape[0]
    ratio = np.diagonal(N, axis1=1, axis2=2) / np.diag(C)  # (n, m)
    extra = np.einsum("lq,pql->p", np.linalg.inv(C), N) / m
    worst = int(np.argmax(ratio.max(axis=0)))
    return {
        "n_points": int(len(N)),
        "expected_extra_chi2_per_observable": float(extra.mean()),
        "variance_over_measurement_median": float(np.median(ratio)),
        "variance_over_measurement_max": float(ratio.max()),
        "largest_observable": str(observable_ids[worst]),
        "by_observable": {
            str(o): {"median": float(np.median(ratio[:, l])), "max": float(ratio[:, l].max())}
            for l, o in enumerate(observable_ids)
        },
        "note": "error the shared training noise leaves in the latent emulator mean (noise_covariance of the "
        "latent prediction), relative to the measurement variance, at the held-out points; ignored by a likelihood "
        "without emulator uncertainty, and invisible to cross-validation and to closure at design points",
    }


UNCERTAINTY_OFF_WITH_HELD_OUT_BANKS = (
    "the training noise is correlated between design points and likelihood.emulator_uncertainty is off: the "
    "likelihood ignores the error that the shared noise leaves in the latent emulator mean (about as large "
    "as the shared noise). The held-out-bank mocks contain this error, but their own simulation noise "
    "({mock_noise:.2g}x the measurement variance, median) dilutes it, so the study is less sensitive to it than "
    "the real analysis is affected; prefer keeping the emulator uncertainty on"
)


def ignored_noise_message(summary: dict[str, Any], mock_noise: float | None = None,
                          validation_points: bool = False) -> str:
    """The shared-noise caveat, with the measured size of the ignored error.  ``mock_noise``: the
    held-out-bank mocks' simulation noise over the measurement variance (median), if they are used;
    ``validation_points``: the mocks are validation points."""
    lead = (UNCERTAINTY_OFF_AT_VALIDATION_POINTS if validation_points
            else UNCERTAINTY_OFF_WITH_SHARED_NOISE if mock_noise is None
            else UNCERTAINTY_OFF_WITH_HELD_OUT_BANKS.format(mock_noise=mock_noise))
    where = "validation" if validation_points else "held-out design"
    return (
        f"{lead}. Measured at {summary['n_points']} {where} points: the "
        f"ignored error has a variance of {summary['variance_over_measurement_median']:.2g}x the measurement "
        f"variance (median; up to {summary['variance_over_measurement_max']:.2g}x, "
        f"{summary['largest_observable']}), which would add about "
        f"{summary['expected_extra_chi2_per_observable']:.2g} to the likelihood chi2 per observable at the "
        "true parameters"
    )


def _covariance_root(cov: np.ndarray) -> np.ndarray:
    """R with R R^T = ``cov``, a posterior covariance: its Cholesky factor, with the smallest jitter that makes it work.

    The variance left by many runs of a nearly linear output can be smaller than the rounding error of its own
    computation, and the covariance then indefinite beyond any jitter: the root is then taken from its eigenvalues,
    the negative ones as zero."""
    n = len(cov)
    jitter = 1e-10 * max(float(np.mean(np.diag(cov))), 1e-300)
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(n))
        except np.linalg.LinAlgError:
            jitter *= 10
    eigenvalues, vectors = np.linalg.eigh(cov)
    return vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))


def _remove_truncation_noise(raw: np.ndarray, mean_noise: np.ndarray, W: np.ndarray):
    """Subtract the expected training-noise contribution from the training-residual covariance.

    ``mean_noise`` (m, m) is sum_i Cov(e_i - mean e) / (n - 1) in standardized units: mean_i N_i for
    noise independent between design points.  The residuals R = Z P (P = I - W^T W) contribute
    E[R^T R]/(n-1) = P mean_noise P.  The difference is
    projected back to the positive semidefinite cone (negative eigenvalues clipped to zero).
    Because W is chosen from the same noisy data, this slightly over-corrects; held-out
    validation checks the result.
    """
    P = np.eye(W.shape[1]) - W.T @ W
    noise = P @ mean_noise @ P
    eigval, eigvec = np.linalg.eigh(raw - noise)
    clipped = np.clip(eigval, 0.0, None)
    corrected = (eigvec * clipped) @ eigvec.T
    corrected = 0.5 * (corrected + corrected.T)
    info = {
        "truncation_trace_uncorrected": float(np.trace(raw)),
        "truncation_noise_trace_removed": float(np.trace(noise)),
        "truncation_negative_eigenvalue_mass_clipped": float(-eigval[eigval < 0].sum()),
        "truncation_trace_corrected": float(np.trace(corrected)),
    }
    return corrected, info


def _varying_noise_variance(F: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(n, k): variance of each retained score's noise after removing its mean over the runs, for a standardized
    noise factor F (n, m, r).  The part common to all runs shifts every output together: the output means absorb
    it, and it is no part of the scores' variance."""
    return (np.einsum("jl,ilr->ijr", W, F - F.mean(axis=0)) ** 2).sum(axis=2)


def _with_independent_noise(kernel, cap: float):
    """``kernel`` plus a learned white-noise term capped at ``cap`` (normalized units), and the cap; the
    kernel alone, and None, when the cap is negligible."""
    if cap < MIN_INDEPENDENT_NOISE_CAP:
        return kernel, None
    low, high = INDEPENDENT_NOISE_RELATIVE_BOUNDS
    return kernel + WhiteKernel(0.1 * cap, (low * cap, high * cap)), cap


def _strip_independent_noise(gp) -> float:
    """Remove a fitted GP's white-noise term from the kernel it predicts with, and return its level
    (normalized units; 0 without one).  The GP's factorized training matrix keeps it, so the
    predictions are of the function without that noise."""
    kernel = gp.kernel_
    if isinstance(kernel, Sum) and isinstance(kernel.k2, WhiteKernel):
        gp.kernel_ = kernel.k1
        return float(kernel.k2.noise_level)
    return 0.0


def _describe_independent_noise(info: dict[str, Any], component: int, level: float, cap: float | None) -> None:
    info["independent_noise_normalized"] = level
    info["independent_noise_cap_normalized"] = cap
    if cap is not None and level >= INDEPENDENT_NOISE_RELATIVE_BOUNDS[1] * cap * (1 - 1e-3):
        info["bound_hits"].append("independent noise at its cap (the supplied run noise)")
        info["warnings"].append(
            f"PCA component {component + 1}: the learned noise independent between design points reached the "
            "supplied noise (its cap): the training values scatter about a smooth function at least as much "
            "as all of their noise would. Check that the noise is shared between runs as the factor says "
            "(common random numbers), or the emulator lacks fit"
        )


def _kernel_weights(train: np.ndarray, points: np.ndarray, length_scales: np.ndarray,
                    leave_one_out: bool = False) -> np.ndarray:
    """Normalized Gaussian kernel weights of the training points at ``points``, (n_point, n_train);
    with ``leave_one_out`` (``points`` the training points) each point's own weight is zero."""
    d2 = ((((points[:, None, :] - train[None, :, :]) / length_scales) ** 2)).sum(axis=-1)
    log_w = -0.5 * d2
    if leave_one_out:
        np.fill_diagonal(log_w, -np.inf)
    log_w -= log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    return w / w.sum(axis=1, keepdims=True)


def _factor_length_scales(unit_X: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Length scales (unit inputs) of the kernel weights that average the training noise factor, and the
    leave-one-out error they reach (a fraction of the factor's energy; None for a zero factor).

    Chosen to predict each design point's factor from the others': the error
    sum_i |F_i - sum_j w_ij F_j|^2 needs only the factors' Gram matrix.  An isotropic grid search, then
    per-parameter refinement (L-BFGS-B on the logs).
    """
    n, p = unit_X.shape
    flat = F.reshape(n, -1)
    G = flat @ flat.T
    total = float(np.trace(G))
    start = np.full(p, 0.3)
    if total <= 0 or n < 2:
        return start, None

    def error(log_ell):
        W = _kernel_weights(unit_X, unit_X, np.exp(log_ell), leave_one_out=True)
        return float(total - 2 * np.sum(W * G) + np.sum((W @ G) * W)) / total

    if n == 2:  # each run has one neighbour, whose weight is 1 at any length scale
        return start, error(np.log(start))
    grid = [error(np.full(p, np.log(ell))) for ell in FACTOR_LENGTH_SCALE_GRID]
    x0 = np.full(p, np.log(FACTOR_LENGTH_SCALE_GRID[int(np.argmin(grid))]))
    bounds = [tuple(np.log(FACTOR_LENGTH_SCALE_BOUNDS))] * p
    result = scipy.optimize.minimize(error, x0, method="L-BFGS-B", bounds=bounds)
    best = result.x if result.fun <= min(grid) else x0
    return np.exp(best), float(error(best))


def _private_share_of(leave_one_out_error: float | None, otherwise: float) -> float:
    """The share of a run's noise not shared with the other runs, from the factor's leave-one-out error."""
    return float(np.clip(leave_one_out_error, 0.0, 1.0)) if leave_one_out_error is not None else otherwise


def _realized_noise_state(unit_X: np.ndarray, F: np.ndarray, W: np.ndarray, score_noise: np.ndarray,
                          independent: np.ndarray, interpolation: tuple[np.ndarray, float | None] | None = None
                          ) -> dict[str, Any]:
    """State of the realized-output model (design_correlated_standard_errors): the
    standardized training factor F (n, m, r) and its interpolation, and two estimates of the share of the
    noise not shared between runs:

    * ``private_noise_share``, pi, used for simulations that share the training random numbers: the
      factor's leave-one-out error, the part of each run's noise that its neighbours' noise does not
      predict.  On the CRN example (32 training points) it was 0.067 for 5% private noise and 0.34 for 30%,
      and held-out runs gave full chi2/m 0.96-1.12.
    * ``learned_independent_share``: the GPs' learned independent noise over the projected run noise
      (retained scores, score units), reported only: maximum-likelihood levels on few points ran low
      (0.034 and 0.13 there), and held-out runs gave full chi2/m 1.22-1.68.  With averaged hyperparameters
      nothing is learned: it equals pi.

    ``interpolation``: the result of :func:`_factor_length_scales`, if already known.
    """
    length_scales, loo = interpolation or _factor_length_scales(unit_X, F)
    run_noise = float(score_noise.mean(axis=0).sum())
    learned = float(np.clip(independent.sum() / run_noise, 0.0, 1.0)) if run_noise > 0 else 0.0
    return {
        "noise_factor_train": F,
        "noise_train_inputs": unit_X,
        "factor_length_scales": length_scales,
        "factor_leave_one_out_error": loo,
        "independent_noise": independent,
        "learned_independent_share": learned,
        "private_noise_share": _private_share_of(loo, learned),
    }


def _realized_noise_info(state: dict[str, Any], score_noise: np.ndarray) -> dict[str, Any]:
    run_noise = score_noise.mean(axis=0)
    by_component = np.where(run_noise > 0, state["independent_noise"] / np.where(run_noise > 0, run_noise, 1), 0)
    return {
        "private_noise_share": state["private_noise_share"],
        "private_noise_note": "the share of a run's supplied noise not shared with the other runs, taken as the "
        "noise factor's leave-one-out error: used for simulations that share the training random numbers "
        "(held-out design points), whose covariance adds this share of their noise",
        "independent_noise_share": state["learned_independent_share"],
        "independent_noise_share_by_component": by_component.tolist(),
        "independent_noise_note": "the GPs' learned noise independent between design points over the supplied "
        "run noise (retained components, score units): the part of the noise not shared between runs, plus any "
        "lack of fit. Each component's is capped at 1. Reported only: maximum-likelihood levels run low on few "
        "points",
        "factor_interpolation": {
            "method": "training noise factor averaged with Gaussian kernel weights over the design points",
            "length_scales_unit_inputs": state["factor_length_scales"].tolist(),
            "leave_one_out_error_fraction": state["factor_leave_one_out_error"],
            "note": "length scales chosen to predict each design point's factor from the others'; the error is "
            "the fraction of the factor's energy that prediction misses (noise not shared between runs, or a "
            "factor that varies faster than the design resolves)",
        },
    }


def single_best_run(runs: Sequence[dict[str, Any]] | None) -> bool:
    """Whether only one of a component's optimizer runs reached the best hyperparameters found (Emukit's nonlinear
    model: at either level).  The report notes it.  It is no warning: in 16 fits of real and test problems, each
    component refitted with 40 runs, one of the usual 4 was alone in 34 % of the components without and 59 % with
    source runs, but a fit better by more than 1 nat was missed in 2 % and 7 % only."""
    levels: dict[Any, list[float]] = {}
    for run in runs or ():
        levels.setdefault(run.get("level"), []).append(run["negative_log_marginal_likelihood"])
    return any(len(values) > 1 and sorted(values)[1] > min(values) + EQUAL_FIT_TOLERANCE for values in levels.values())


def _describe_gp(gp, component: int, seed: int, parameter_names, runs) -> dict[str, Any]:
    kernel = gp.kernel_
    base = kernel.k1 if isinstance(kernel, Sum) and isinstance(kernel.k2, WhiteKernel) else kernel
    constant = float(base.k1.constant_value)
    length_scales = np.atleast_1d(base.k2.length_scale).astype(float)
    hits, messages = [], []
    if np.isclose(constant, CONSTANT_BOUNDS[0], rtol=1e-3):
        hits.append(f"signal variance at lower bound {CONSTANT_BOUNDS[0]}")
        messages.append(
            f"PCA component {component + 1}: GP signal variance is at its lower bound "
            f"({CONSTANT_BOUNDS[0]}); the component carries almost no learnable signal"
        )
    elif np.isclose(constant, CONSTANT_BOUNDS[1], rtol=1e-3):
        hits.append(f"signal variance at upper bound {CONSTANT_BOUNDS[1]} (very smooth output)")
    for name, ell in zip(parameter_names, length_scales):
        if np.isclose(ell, LENGTH_SCALE_BOUNDS[0], rtol=1e-3):
            hits.append(f"length scale of {name} at lower bound {LENGTH_SCALE_BOUNDS[0]}")
            messages.append(
                f"PCA component {component + 1}: GP length scale for {name} is at its lower bound "
                f"({LENGTH_SCALE_BOUNDS[0]}); outputs may be rough or noisy in this direction"
            )
        elif np.isclose(ell, LENGTH_SCALE_BOUNDS[1], rtol=1e-3):
            hits.append(f"length scale of {name} at upper bound {LENGTH_SCALE_BOUNDS[1]} (insensitive)")
    confirmed = None
    if runs:
        best = min(run["negative_log_marginal_likelihood"] for run in runs)
        confirmed = any(
            run["converged"] and run["negative_log_marginal_likelihood"] <= best + OPTIMUM_CONFIRMATION_TOLERANCE
            for run in runs
        )
        if not confirmed:
            failures = sorted({run["message"] for run in runs if not run["converged"]})
            messages.append(
                f"PCA component {component + 1}: no converged L-BFGS-B run reached the selected hyperparameter "
                f"optimum ({'; '.join(failures)}); the fitted hyperparameters may be imprecise "
                "(try more emulator.settings.optimizer_restarts)"
            )
    return {
        "component": component + 1,
        "kernel": str(kernel),
        "signal_variance_normalized": constant,
        "length_scales_unit_inputs": dict(zip(parameter_names, length_scales.tolist())),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "random_state": seed,
        "bound_hits": hits,
        "optimizer_runs": runs,
        "optimum_confirmed_by_converged_run": confirmed,
        "warnings": messages,
        "notes": [],
    }
