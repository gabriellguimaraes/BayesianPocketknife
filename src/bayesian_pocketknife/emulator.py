"""PCA + Gaussian-process emulator built on scikit-learn.

Pipeline (all fitted on the training data only):

1. inputs scaled to [0, 1] with the training design's per-parameter bounds;
2. outputs scaled per observable, z = (y - m) / s, with m the training mean and s either
   the training spread (``output_scaling: standard``, ``ddof=0``) or the measurement standard
   error (``output_scaling: measurement_sd``); "standardized" below means these units;
3. ``PCA(n_components=k, svd_solver="full")`` on z: scores t = (z - c) W^T;
4. one independent GP per retained score (constant x ARD Matern-5/2 kernel).

With noisy training data each simulated value y_il carries a known standard error e_il;
at one design point the noise covariance in standardized units is
N_i = A_i R_i A_i with A_i = diag(e_i / s) and R_i the noise correlation between observables
(the identity for ``independent_standard_errors``; supplied for ``correlated_standard_errors``,
either one matrix shared by all design points or one per design point).  Its projection onto each score, (W N_i W^T)_jj, enters
that component's GP as fixed per-point observation noise; the expected noise contribution
P mean_i(N_i) P (P = I - W^T W) is subtracted from the training-residual truncation covariance.

Prediction at a parameter point returns the mean and covariance of the latent
simulator output in original units (see "Statistical model" in the README)::

    mean = m + s * (u W + c)
    cov  = D (W^T diag(v) W + S_trunc) D,      D = diag(s)

where u, v are the GP predictive means and variances of the scores and
``S_trunc`` is the training-residual covariance of the discarded components.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Hyperparameter, Kernel, Matern

from .config import PCAGPSettings
from .data import TrainingData
from .errors import ConfigError, PocketknifeError, PocketknifeWarning

FORMAT_VERSION = 1
#: Smallest accepted ratio of the last retained to the first PCA eigenvalue.
MIN_EIGENVALUE_RATIO = 1e-12
# Bounds in normalized-target / unit-input units.  For very smooth outputs the marginal likelihood
# rises along an unbounded amplitude/length-scale ridge; the amplitude cap ends that ridge before the
# kernel matrix becomes ill-conditioned (fixed jitter vs. growing amplitude).  Upper-bound hits are
# therefore recorded but not warned about; lower-bound hits are.
CONSTANT_BOUNDS = (1e-3, 1e2)
LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
INITIAL_LENGTH_SCALE = 0.3
#: A converged optimizer run within this many nats of the selected optimum confirms it.
OPTIMUM_CONFIRMATION_TOLERANCE = 1e-3

#: A retained component whose training noise exceeds this fraction of its score variance is noted.
NOISE_DOMINATED_FRACTION = 0.5

_SEMANTICS_COMMON = (
    "given the training simulations, in original observable units. The covariance is across "
    "observables at one point; it combines the independent GP predictive variances of the "
    "retained principal components (propagated through PCA reconstruction and output scaling) "
    "and a constant PCA-truncation covariance estimated from training residuals. GP "
    "hyperparameters are plug-in point estimates (their uncertainty is not included). "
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

DESIGN_CORRELATED_NOTE = (
    " The training noise is also correlated between design points (supplied factor); the GP of each "
    "retained component uses the projected noise covariance between design points as its observation noise, "
    "and the covariance is the error covariance of these predictions, including the noise correlations "
    "between components."
)
UNCERTAINTY_OFF_WITH_SHARED_NOISE = (
    "the training noise is correlated between design points and likelihood.emulator_uncertainty is off: "
    "closure mocks and cross-validation use held-out design points, whose noise the emulator has partly "
    "learned from the training values, so they cannot show the error that the shared noise leaves in the "
    "latent emulator mean (about as large as the shared noise), which the likelihood then ignores. "
    "Their calibration is optimistic; prefer keeping the emulator uncertainty on"
)
NOISY_VALUE_SEMANTICS = (
    "Mean and covariance of the simulated (noisy) values at each point, for simulations that share the "
    "random numbers described by the supplied noise factor, given the noisy training simulations: the "
    "retained components are predicted with the noise covariance between these values and the training "
    "values, and the covariance is the error covariance of that prediction, including the noise "
    "correlations between components and with the noise outside them. Used to compare emulators with held-out simulations whose noise "
    "is correlated with the training noise."
)


def uncertainty_semantics(training_noise: str) -> str:
    if training_noise == "deterministic":
        return UNCERTAINTY_SEMANTICS
    if training_noise == "design_correlated_standard_errors":
        return NOISY_UNCERTAINTY_SEMANTICS + DESIGN_CORRELATED_NOTE
    return NOISY_UNCERTAINTY_SEMANTICS


class SharedNoiseKernel(Kernel):
    """``kernel`` on the first ``n_inputs`` columns plus a fixed linear kernel on the others.

    Each row is (x, g): x the scaled parameters, g a row of the training-noise factor of one GP
    target in normalized units, so that k((x, g), (x', g')) = kernel(x, x') + g . g'.  The linear
    term is the covariance of noise that is correlated between design points; it has no
    hyperparameters.  Rows with g = 0 describe the noise-free function.
    """

    def __init__(self, kernel, n_inputs):
        self.kernel = kernel
        self.n_inputs = n_inputs

    def get_params(self, deep=True):
        params = dict(kernel=self.kernel, n_inputs=self.n_inputs)
        if deep:
            params.update(("kernel__" + k, v) for k, v in self.kernel.get_params().items())
        return params

    @property
    def hyperparameters(self):
        return [
            Hyperparameter("kernel__" + h.name, h.value_type, h.bounds, h.n_elements)
            for h in self.kernel.hyperparameters
        ]

    @property
    def theta(self):
        return self.kernel.theta

    @theta.setter
    def theta(self, theta):
        self.kernel.theta = theta

    @property
    def bounds(self):
        return self.kernel.bounds

    def __eq__(self, other):
        return type(self) is type(other) and self.kernel == other.kernel and self.n_inputs == other.n_inputs

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.asarray(X, dtype=float)
        p = self.n_inputs
        if Y is None:
            noise = X[:, p:] @ X[:, p:].T
            if eval_gradient:
                K, gradient = self.kernel(X[:, :p], eval_gradient=True)
                return K + noise, gradient
            return self.kernel(X[:, :p]) + noise
        if eval_gradient:
            raise ValueError("Gradient can only be evaluated when Y is None.")
        Y = np.asarray(Y, dtype=float)
        return self.kernel(X[:, :p], Y[:, :p]) + X[:, p:] @ Y[:, p:].T

    def diag(self, X):
        X = np.asarray(X, dtype=float)
        return self.kernel.diag(X[:, : self.n_inputs]) + (X[:, self.n_inputs :] ** 2).sum(axis=1)

    def is_stationary(self):
        return False

    @property
    def requires_vector_input(self):
        return True

    def __repr__(self):
        return f"{self.kernel} + shared training noise"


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
                "converged": bool(result.success),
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

    def __init__(self, settings: PCAGPSettings, seed: int | None = None) -> None:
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
        k = settings.pca_components
        check_pca_components(k, n, m)
        noisy = settings.training_noise != "deterministic"
        correlated = settings.training_noise == "correlated_standard_errors"
        shared = settings.training_noise == "design_correlated_standard_errors"
        if shared and training.output_noise_factor is None:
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

        lower, upper = X.min(axis=0), X.max(axis=0)
        if np.any(upper <= lower):
            raise PocketknifeError("a training parameter column is constant; cannot scale inputs")
        unit_X = (X - lower) / (upper - lower)

        y_mean = Y.mean(axis=0)
        spread = Y.std(axis=0, ddof=0)
        if np.any(spread == 0.0):
            constant = [training.observable_ids[j] for j in np.flatnonzero(spread == 0.0)]
            raise PocketknifeError(f"observable(s) constant over the training points: {constant}")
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

        pca = PCA(n_components=k, svd_solver="full").fit(Z)
        eigenvalues = pca.explained_variance_
        if eigenvalues[-1] <= MIN_EIGENVALUE_RATIO * eigenvalues[0]:
            raise ConfigError(
                f"emulator.settings.pca_components = {k}: component {k} carries no variance "
                f"(eigenvalue ratio {eigenvalues[-1] / eigenvalues[0]:.2e}); use fewer components"
            )
        scores = pca.transform(Z)
        residual = Z - pca.inverse_transform(scores)
        truncation_cov = residual.T @ residual / (n - 1)
        truncation_cov = 0.5 * (truncation_cov + truncation_cov.T)

        W = pca.components_
        noise_info: dict[str, Any] | None = None
        score_noise = np.zeros((n, k))
        noise_corr = np.array(training.output_corr, dtype=float) if correlated else None
        score_factor = None
        if noisy:
            A = np.asarray(training.output_se, dtype=float) / y_scale  # (n, m) standardized standard errors
            if shared:
                F = np.asarray(training.output_noise_factor, dtype=float) / y_scale[None, :, None]  # (n, m, r)
                # The outputs are centred on their training mean, which carries the mean noise
                # mean(F) xi: the standardized training values hold the centred noise (F_i - mean F) xi.
                factor_mean = F.mean(axis=0)
                D = F - factor_mean
                score_factor = np.einsum("jl,ilr->jir", W, D)  # (k, n, r): noise of score j at point i
                score_noise = (score_factor**2).sum(axis=2).T  # (n, k)
                # sum_i Cov(e_i - mean e) / (n - 1), which is mean_i N_i for noise independent between
                # design points.
                mean_noise = np.einsum("ilr,iqr->lq", D, D) / (n - 1)
            else:
                score_noise = _projected_noise_variance(A, W, noise_corr)  # (n, k): diag(W N_i W^T)
                mean_noise = _mean_noise_covariance(A, noise_corr)  # mean_i N_i
            truncation_cov, noise_info = _remove_truncation_noise(truncation_cov, mean_noise, W)
            noise_info["mean_standardized_noise_variance_by_observable"] = (A**2).mean(axis=0).tolist()
            noise_info["mean_noise_variance_over_output_variance"] = float((A**2).mean())
            if correlated:
                off = ~np.eye(m, dtype=bool)
                batch = noise_corr if noise_corr.ndim == 3 else noise_corr[None]
                noise_info["noise_correlation"] = {
                    "shared_by_all_design_points": noise_corr.ndim == 2,
                    "max_abs_offdiagonal": float(np.abs(batch[:, off]).max()) if off.any() else 0.0,
                    "min_eigenvalue": float(np.linalg.eigvalsh(batch)[:, 0].min()),
                }

            if shared:
                noise_info["noise_correlation"] = {
                    "between_design_points": True,
                    "rank": int(F.shape[2]),
                }

        seeds = np.random.SeedSequence(self.seed).generate_state(k)
        gps, fit_info, score_sds = [], [], []
        for j in range(k):
            kernel = ConstantKernel(1.0, CONSTANT_BOUNDS) * Matern(
                length_scale=np.full(p, INITIAL_LENGTH_SCALE),
                length_scale_bounds=LENGTH_SCALE_BOUNDS,
                nu=2.5,
            )
            optimizer = RecordingLBFGSB()
            # GaussianProcessRegressor(normalize_y=True) adds alpha in normalized-target units, so the
            # projected training-noise variance is divided by the score variance (ddof=0, as scikit-learn).
            score_var = float(np.var(scores[:, j]))
            score_sds.append(float(np.sqrt(score_var)))
            gp_inputs = unit_X
            if shared:
                # Noise correlated between design points: a fixed linear kernel on the score's noise
                # factor (normalized units), so that the GP observation noise is G_j G_j^T.
                kernel = SharedNoiseKernel(kernel, p)
                gp_inputs = np.hstack([unit_X, score_factor[j] / score_sds[j]])
                alpha = settings.jitter
            else:
                alpha = settings.jitter + score_noise[:, j] / score_var if noisy else settings.jitter
            gp = GaussianProcessRegressor(
                kernel=kernel,
                optimizer=optimizer,
                alpha=alpha,
                normalize_y=True,
                n_restarts_optimizer=settings.optimizer_restarts,
                random_state=int(seeds[j]),
            )
            # scikit-learn's own "close to the bound" ConvergenceWarnings are replaced by the explicit
            # bound checks and per-run optimizer records in _describe_gp.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                try:
                    gp.fit(gp_inputs, scores[:, j])
                except np.linalg.LinAlgError as error:
                    raise PocketknifeError(
                        f"GP for principal component {j + 1} failed ({error}); the kernel matrix is "
                        "ill-conditioned. Increase emulator.settings.jitter (numerical regularization)"
                    ) from None
            info = _describe_gp(gp, j, int(seeds[j]), training.parameter_names, optimizer.runs)
            if noisy:
                fraction = float(score_noise[:, j].mean() / score_var)
                info["training_noise_fraction_of_score_variance"] = fraction
                info["training_noise_sd_range_score_units"] = [
                    float(np.sqrt(score_noise[:, j].min())),
                    float(np.sqrt(score_noise[:, j].max())),
                ]
                if shared:
                    # Mean correlation of this score's noise between distinct design points (before the
                    # outputs are centred on their mean, which removes the common part).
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
            "pca": pca,
            "components": pca.components_.copy(),
            "pca_mean": pca.mean_.copy(),
            "truncation_cov": truncation_cov,
            "training_noise": settings.training_noise,
            "training_noise_info": noise_info,
            "noise_correlation": noise_corr,
            "noise_rank": None if score_factor is None else int(score_factor.shape[2]),
            "score_sd": np.array(score_sds),
            "gps": gps,
            "gp_info": fit_info,
        }
        if shared:
            self._state["noise_factor_mean"] = factor_mean
            # K^-1 G_j for each component (K the GP's training kernel matrix with its noise term),
            # for the xi coefficients of the prediction errors (see _shared_terms).
            self._state["noise_KinvG"] = [
                scipy.linalg.cho_solve((gp.L_, True), score_factor[j] / score_sds[j]) for j, gp in enumerate(gps)
            ]
        return self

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
    def training_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        state = self._require_fitted()
        return state["input_lower"].copy(), state["input_upper"].copy()

    @property
    def pca(self) -> PCA:
        return self._require_fitted()["pca"]

    @property
    def output_scaling(self) -> tuple[np.ndarray, np.ndarray]:
        state = self._require_fitted()
        return state["output_mean"].copy(), state["output_scale"].copy()

    @property
    def training_noise(self) -> str:
        return self._require_fitted().get("training_noise", "deterministic")

    @property
    def semantics(self) -> str:
        return uncertainty_semantics(self.training_noise)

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
        """A noise factor (n, m, r) in standardized output units, checked against the training one."""
        state = self._require_fitted()
        if state.get("noise_rank") is None:
            raise PocketknifeError("a noise factor was given, but the emulator's training noise is not "
                                   "correlated between design points")
        F = np.asarray(noise_factor, dtype=float)
        if F.ndim == 2:
            F = F[None]
        m = len(state["observable_ids"])
        if F.ndim != 3 or F.shape[1:] != (m, state["noise_rank"]):
            raise PocketknifeError(f"noise factor must have shape (n_point, {m}, {state['noise_rank']}); got {F.shape}")
        return F / state["output_scale"][None, :, None]

    def _shared_terms(self, unit_X: np.ndarray, noise_factor, output: str = "cov"):
        """Per-component predictions and their error structure with noise correlated between design
        points.

        Score j of a target with centred noise factor D = F - Fbar (D = -Fbar for the latent output)
        is predicted by its own GP from the training scores y_j = h_j(X) + G_j xi.  In normalized
        units, with c = W_j D / sd_j and K = k(X, X) + G_j G_j^T + jitter, the prediction error is

            e_j = [h_j(x) - k~^T K^-1 h_j(X)] + b_j . xi,   b_j = c - G_j^T K^-1 k~,  k~ = k(X, x) + G_j c,

        a GP-signal part independent between components plus a part linear in the shared xi ~ N(0, I).
        The GP's predictive variance v_j is their total, so the signal part has variance v_j - |b_j|^2.
        The noise outside the retained components, P D xi, is linear in xi too.

        With Q (n, m, r) the xi coefficients of the standardized output error, Q = W^T diag(sd) B + P D,
        the output covariance is W^T diag(signal) W + Q Q^T (+ truncation): every noise correlation
        between components and with the discarded directions is kept, and it is positive semidefinite.

        Returns the score means u (n, k) and variances v (n, k); then, unless ``output`` is
        "components", the signal variances (n, k) in score units and the noise term: Q Q^T (n, m, m)
        for "cov", its diagonal (n, m) for "var", or the scores' xi coefficients sd_j b_j (n, k, r)
        for "coefficients".  Q itself (n m r numbers) is never held for all
        points: they are processed in chunks, so many points with a high-rank factor fit in memory.
        """
        state = self._require_fitted()
        W, sd = state["components"], state["score_sd"]
        n, k = len(unit_X), len(sd)
        D = self._centred_target_factor(noise_factor, n)  # a broadcast view for the latent output
        m, r = D.shape[1:]
        P = np.eye(m) - W.T @ W
        u, v = np.empty((n, k)), np.empty((n, k))
        full = output != "components"
        signal = np.empty((n, k)) if full else None
        shapes = {"cov": (n, m, m), "var": (n, m), "coefficients": (n, k, r)}
        noise = np.empty(shapes[output]) if full else None
        chunk = max(1, SHARED_CHUNK_ELEMENTS // (m * r))
        for start in range(0, n, chunk):
            rows = slice(start, start + chunk)
            score_factor = np.einsum("jl,ilr->jir", W, D[rows])  # (k, chunk, r)
            B = np.empty((len(score_factor[0]), k, r)) if full else None
            for j, gp in enumerate(state["gps"]):
                inputs = self._gp_inputs(j, unit_X[rows], score_factor)
                mu, s = gp.predict(inputs, return_std=True)
                u[rows, j], v[rows, j] = mu, s**2
                if full:
                    # b_j = c - (K^-1 G_j)^T k~ in normalized units, then in score units.
                    B[:, j, :] = sd[j] * (score_factor[j] / sd[j]
                                          - gp.kernel_(inputs, gp.X_train_) @ state["noise_KinvG"][j])
            if full:
                signal[rows] = np.clip(v[rows] - (B**2).sum(axis=2), 0.0, None)
                if output == "coefficients":
                    noise[rows] = B
                    continue
                Q = np.einsum("jl,pjr->plr", W, B) + np.einsum("al,ilr->iar", P, D[rows])
                noise[rows] = np.einsum("plr,pqr->plq", Q, Q) if output == "cov" else (Q**2).sum(axis=2)
        return u, v, signal, noise

    def _centred_target_factor(self, noise_factor, n: int) -> np.ndarray:
        """Standardized noise factor of ``n`` targets relative to the noisy training mean, (n, m, r):
        F - Fbar, or -Fbar for the latent output (``noise_factor`` None)."""
        mean = self._require_fitted()["noise_factor_mean"]
        if noise_factor is None:
            return np.broadcast_to(-mean, (n,) + mean.shape)
        F = self._standardized_factor(noise_factor)
        if len(F) != n:
            raise PocketknifeError(f"noise factor has {len(F)} points, but {n} prediction points were given")
        return F - mean[None]

    def _require_factor_if_shared(self, noise_factor) -> None:
        if noise_factor is None and self._require_fitted().get("noise_rank") is not None:
            raise PocketknifeError("the training noise is correlated between design points: pass the targets' "
                                   "noise factor (n, m, r) as noise_factor")

    def component_noise_variance(self, output_se: np.ndarray, noise_corr: np.ndarray | None = None,
                                 noise_factor: np.ndarray | None = None) -> np.ndarray:
        """Variance that output noise with standard errors ``output_se`` (n, m) adds to each retained
        score, (n, k): the diagonal of W N_i W^T.  ``noise_corr`` is the targets' noise correlation,
        (m, m) or (n, m, m); by default the shared training correlation (identity if independent).
        With noise correlated between design points, give the targets' ``noise_factor`` instead: the
        scores are centred on the noisy training mean, so their noise has the centred factor
        F - Fbar."""
        state = self._require_fitted()
        self._require_factor_if_shared(noise_factor)
        if noise_factor is not None:
            D = self._centred_target_factor(noise_factor, len(self._standardized_factor(noise_factor)))
            return (np.einsum("jl,ilr->ijr", state["components"], D) ** 2).sum(-1)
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
            D = self._centred_target_factor(noise_factor, len(self._standardized_factor(noise_factor)))
            return (np.einsum("al,ilr->iar", P, D) ** 2).sum(-1)
        A = np.atleast_2d(output_se) / state["output_scale"]
        return _projected_noise_variance(A, P, self._target_correlation(len(A), noise_corr))

    @property
    def truncation_cov_standardized(self) -> np.ndarray:
        """Truncation covariance in standardized output units."""
        return self._require_fitted()["truncation_cov"].copy()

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

    def _gp_inputs(self, j: int, unit_X: np.ndarray, score_factor: np.ndarray | None = None) -> np.ndarray:
        """GP inputs of component ``j``: the scaled parameters, plus with noise correlated between design
        points the target score's centred noise factor in normalized units (by default the latent
        output's, see :meth:`_centred_target_factor`)."""
        state = self._require_fitted()
        if state.get("noise_rank") is None:
            return unit_X
        if score_factor is None:
            score_factor = np.einsum("jl,ilr->jir", state["components"], self._centred_target_factor(None, len(unit_X)))
        return np.hstack([unit_X, score_factor[j] / state["score_sd"][j]])

    def predict_components(self, points, noise_factor: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """GP predictive means and variances of the retained scores, each (n_point, k).

        With ``noise_factor`` (n_point, m, r), only for training noise correlated between design
        points: of the noisy scores of simulations whose noise has that factor (see :meth:`predict`).
        """
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        n, k = X.shape[0], len(state["gps"])
        if state.get("noise_rank") is not None:
            u, v, _, _ = self._shared_terms(unit_X, noise_factor, output="components")
            return u, v
        if noise_factor is not None:
            self._standardized_factor(noise_factor)  # raises: no noise correlated between design points
        score_factor = None
        mean = np.empty((n, k))
        var = np.empty((n, k))
        for j, gp in enumerate(state["gps"]):
            mu, sd = gp.predict(self._gp_inputs(j, unit_X, score_factor), return_std=True)
            mean[:, j] = mu
            var[:, j] = sd**2
        return mean, var

    def predict(self, points, noise_factor: np.ndarray | None = None) -> Prediction:
        """Mean ``(n_point, n_obs)`` and covariance ``(n_point, n_obs, n_obs)`` in original units.

        By default, of the latent simulator output (noise-free).  With ``noise_factor`` (n_point, m, r),
        only for training noise correlated between design points, of the *simulated* values of
        simulations whose noise has that factor, given the training values their noise is correlated
        with.

        With noise correlated between design points the outputs are centred on the training mean,
        which carries the mean training noise Fbar xi: a target with noise factor F has noise
        (F - Fbar) xi relative to it, and the latent output (F = 0) the offset -Fbar xi.  Each
        retained score is predicted by its own GP with that centred noise as a target-noise input.
        The covariance is that of this predictor's error under the noise model (see
        :meth:`_shared_terms`): it includes the noise correlations between components and with the
        noise outside the retained components.
        """
        state = self._require_fitted()
        W, c = state["components"], state["pca_mean"]
        y_mean, y_scale = state["output_mean"], state["output_scale"]
        if state.get("noise_rank") is not None:
            X = self._as_points(points)
            unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
            u, v, signal, noise = self._shared_terms(unit_X, noise_factor, output="cov")
            cov_z = np.einsum("ki,pk,kj->pij", W, signal, W) + noise + state["truncation_cov"]
        else:
            u, v = self.predict_components(points, noise_factor)
            cov_z = np.einsum("ki,pk,kj->pij", W, v, W) + state["truncation_cov"]
        mean = y_mean + y_scale * (u @ W + c)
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
        noise correlated between design points, the part driven by the shared noise coefficients xi is
        too, Q_p Q_q^T (see :meth:`_shared_terms`), and it holds the latent output's common offset
        -Fbar xi: the errors at different points then share much of their size.  The truncation error is
        taken as independent between points, as in the likelihood.  Memory grows as (n m)^2.
        """
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        W = state["components"]
        n, m = len(X), W.shape[1]
        cov = np.zeros((n, m, n, m))
        shared = state.get("noise_rank") is not None
        if shared:
            B = self._shared_terms(unit_X, None, output="coefficients")[3]  # (n, k, r), score units
            D = self._centred_target_factor(None, n)
            Q = np.einsum("jl,pjr->plr", W, B) + np.einsum("al,ilr->iar", np.eye(m) - W.T @ W, D)
            cov += np.einsum("plr,qar->plqa", Q, Q)
        for j, gp in enumerate(state["gps"]):
            _, c = gp.predict(self._gp_inputs(j, unit_X), return_cov=True)
            if shared:
                c = c - B[:, j, :] @ B[:, j, :].T  # the GP-signal part; the xi part is in Q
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
            u, _, signal, noise = self._shared_terms(unit_X, None, output="var")
            var = signal @ W**2 + noise + np.diag(state["truncation_cov"])
            return self.outputs_from_components(u), var * scale**2
        u, v = self.predict_components(points)
        var = v @ W**2 + np.diag(state["truncation_cov"])
        return self.outputs_from_components(u), var * scale**2

    def noise_covariance(self, points, noise_factor: np.ndarray | None = None) -> np.ndarray:
        """The part of :meth:`predict`'s covariance driven by the training-noise coefficients xi,
        (n_point, m, m) in original units: Q Q^T of :meth:`_shared_terms`, without the GP signal and
        truncation terms.  Only with noise correlated between design points; used when the
        likelihood leaves out the emulator uncertainty but the target's noise is still in play."""
        state = self._require_fitted()
        if state.get("noise_rank") is None:
            raise PocketknifeError("noise_covariance needs training noise correlated between design points")
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        s = state["output_scale"]
        cov = self._shared_terms(unit_X, noise_factor, output="cov")[3] * np.outer(s, s)
        return 0.5 * (cov + np.swapaxes(cov, -1, -2))

    def sample_component_functions(self, points, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Joint draws of the retained-score GP functions at ``points``: (n_draws, n_point, k).

        Each draw is one plausible emulator (latent function, no training noise, no truncation
        error), correlated across the points; the components are independent.  With training noise
        correlated between design points, each score's error also has a part driven by the shared
        noise coefficients xi (see :meth:`_shared_terms`), which includes the latent output's offset
        from the noisy training mean.  That part is drawn with one xi per draw, common to every
        component and point, so the draws have the cross-component structure of :meth:`predict`
        within the retained components; only the signal part is independent between components.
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
            mean, cov = gp.predict(self._gp_inputs(j, unit_X), return_cov=True)
            if shared:
                Bj = coefficients[:, j, :]
                cov = cov - Bj @ Bj.T  # the signal part
                mean = mean + xi @ Bj.T
            draws[:, :, j] = mean + rng.standard_normal((n_draws, n)) @ _psd_cholesky(cov, j).T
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
        rank = int(np.sum(trunc_eigen > 1e-10 * max(trunc_eigen.max(), 1e-300)))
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
                            "correlated between observables by the supplied "
                            + ("matrix (shared by all design points)"
                               if state["noise_correlation"].ndim == 2 else "per-design-point matrices")
                            if self.training_noise == "correlated_standard_errors"
                            else "correlated between observables and between design points by the supplied "
                            "factor"
                            if self.training_noise == "design_correlated_standard_errors"
                            else "independent between observables"
                        )
                        + (
                            "; the projected noise covariance between design points is the GP observation "
                            "noise of each retained component"
                            if self.training_noise == "design_correlated_standard_errors"
                            else "; independent between design points; the per-point projected noise variance "
                            "is the GP observation noise of each retained component"
                        )
                        + (
                            "; the emulator covariance includes the resulting noise correlations between "
                            "components"
                            if self.training_noise == "design_correlated_standard_errors"
                            else " (cross-component noise correlation is neglected)"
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
                    "; the expected training-noise contribution P [sum_i Cov(e_i - mean e) / (n_train - 1)] P "
                    "(P mean(N_i) P for noise independent between design points) is subtracted and "
                    "the result clipped to positive semidefinite"
                    if self.training_noise != "deterministic"
                    else ""
                ),
                "trace_standardized": float(np.trace(trunc)),
                "fraction_of_standardized_variance": float(np.trace(trunc) / trunc.shape[0]),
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
            "settings": self.settings.model_dump(mode="json"),
            "seed": self.seed,
            "state": state,
            "versions": self._versions(),
        }
        joblib.dump(payload, model_path)
        (directory / "metadata.json").write_text(json.dumps(self.metadata(), indent=2) + "\n")
        return directory

    @classmethod
    def _versions(cls) -> dict[str, str]:
        """Library versions the fitted objects depend on (saved, and compared on load)."""
        return {"scikit-learn": sklearn.__version__, "numpy": np.__version__}

    @classmethod
    def load(cls, directory: str | Path) -> PCAGPEmulator:
        """Load an emulator saved by :meth:`save`.

        The model file is a pickle: load only files from trusted sources.
        """
        model_path = Path(directory) / "model.joblib"
        if not model_path.is_file():
            raise PocketknifeError(f"no saved emulator at {model_path}")
        payload = joblib.load(model_path)
        if payload.get("format_version") != FORMAT_VERSION or payload.get("method") != cls.method:
            raise PocketknifeError(f"{model_path}: unsupported emulator format")
        saved = payload["versions"]
        current = cls._versions()
        if saved != current:
            warnings.warn(
                f"emulator saved with {saved}, loaded with {current}; predictions may differ",
                PocketknifeWarning,
                stacklevel=2,
            )
        emulator = cls(PCAGPSettings.model_validate(payload["settings"]), seed=payload["seed"])
        emulator._state = payload["state"]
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
        "latent prediction), relative to the measurement variance, at held-out design points; ignored by "
        "a likelihood without emulator uncertainty, and invisible to closure and cross-validation",
    }


UNCERTAINTY_OFF_WITH_HELD_OUT_BANKS = (
    "the training noise is correlated between design points and likelihood.emulator_uncertainty is off: the "
    "likelihood ignores the error that the shared noise leaves in the latent emulator mean (about as large "
    "as the shared noise). The held-out-bank mocks contain this error, but their own simulation noise "
    "({mock_noise:.2g}x the measurement variance, median) dilutes it, so the study is less sensitive to it than "
    "the real analysis is affected; prefer keeping the emulator uncertainty on"
)


def ignored_noise_message(summary: dict[str, Any], mock_noise: float | None = None) -> str:
    """The shared-noise caveat, with the measured size of the ignored error.  ``mock_noise``: the
    held-out-bank mocks' simulation noise over the measurement variance (median), if they are used."""
    lead = (UNCERTAINTY_OFF_WITH_SHARED_NOISE if mock_noise is None
            else UNCERTAINTY_OFF_WITH_HELD_OUT_BANKS.format(mock_noise=mock_noise))
    return (
        f"{lead}. Measured at {summary['n_points']} held-out design points: the "
        f"ignored error has a variance of {summary['variance_over_measurement_median']:.2g}x the measurement "
        f"variance (median; up to {summary['variance_over_measurement_max']:.2g}x, "
        f"{summary['largest_observable']}), which would add about "
        f"{summary['expected_extra_chi2_per_observable']:.2g} to the likelihood chi2 per observable at the "
        "true parameters"
    )


def _psd_cholesky(cov: np.ndarray, component: int) -> np.ndarray:
    """Cholesky factor of a posterior covariance, with the smallest jitter that makes it work."""
    n = len(cov)
    jitter = 1e-10 * max(float(np.mean(np.diag(cov))), 1e-300)
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(n))
        except np.linalg.LinAlgError:
            jitter *= 10
    raise np.linalg.LinAlgError(f"posterior covariance of component {component + 1} is not positive definite")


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


def _describe_gp(gp, component: int, seed: int, parameter_names, runs) -> dict[str, Any]:
    kernel = gp.kernel_
    base = kernel.kernel if isinstance(kernel, SharedNoiseKernel) else kernel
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
