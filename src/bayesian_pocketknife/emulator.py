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
import scipy.optimize
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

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


def uncertainty_semantics(training_noise: str) -> str:
    return UNCERTAINTY_SEMANTICS if training_noise == "deterministic" else NOISY_UNCERTAINTY_SEMANTICS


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
        X = np.asarray(training.design, dtype=float)
        Y = np.asarray(training.outputs, dtype=float)
        n, p = X.shape
        m = Y.shape[1]
        k = settings.pca_components
        check_pca_components(k, n, m)
        noisy = settings.training_noise != "deterministic"
        correlated = settings.training_noise == "correlated_standard_errors"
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
        if noisy:
            A = np.asarray(training.output_se, dtype=float) / y_scale  # (n, m) standardized standard errors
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

        seeds = np.random.SeedSequence(self.seed).generate_state(k)
        gps, fit_info = [], []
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
                    gp.fit(unit_X, scores[:, j])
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
            "gps": gps,
            "gp_info": fit_info,
        }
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

    def component_noise_variance(self, output_se: np.ndarray, noise_corr: np.ndarray | None = None) -> np.ndarray:
        """Variance that output noise with standard errors ``output_se`` (n, m) adds to each retained
        score, (n, k): the diagonal of W N_i W^T.  ``noise_corr`` is the targets' noise correlation,
        (m, m) or (n, m, m); by default the shared training correlation (identity if independent)."""
        state = self._require_fitted()
        A = np.atleast_2d(output_se) / state["output_scale"]
        R = self._target_correlation(len(A), noise_corr)
        return _projected_noise_variance(A, state["components"], R)

    def residual_noise_variance(self, output_se: np.ndarray, noise_corr: np.ndarray | None = None) -> np.ndarray:
        """Variance that output noise adds to each standardized PCA-reconstruction residual, (n, m):
        the diagonal of P N_i P with P = I - W^T W.  ``noise_corr`` as in component_noise_variance."""
        state = self._require_fitted()
        A = np.atleast_2d(output_se) / state["output_scale"]
        W = state["components"]
        P = np.eye(W.shape[1]) - W.T @ W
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

    def predict_components(self, points) -> tuple[np.ndarray, np.ndarray]:
        """GP predictive means and variances of the retained scores, each (n_point, k)."""
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        n, k = X.shape[0], len(state["gps"])
        mean = np.empty((n, k))
        var = np.empty((n, k))
        for j, gp in enumerate(state["gps"]):
            mu, sd = gp.predict(unit_X, return_std=True)
            mean[:, j] = mu
            var[:, j] = sd**2
        return mean, var

    def predict(self, points) -> Prediction:
        """Mean ``(n_point, n_obs)`` and covariance ``(n_point, n_obs, n_obs)`` in original units."""
        state = self._require_fitted()
        u, v = self.predict_components(points)
        W, c = state["components"], state["pca_mean"]
        y_mean, y_scale = state["output_mean"], state["output_scale"]
        mean = y_mean + y_scale * (u @ W + c)
        cov_z = np.einsum("ki,pk,kj->pij", W, v, W) + state["truncation_cov"]
        cov = cov_z * np.outer(y_scale, y_scale)
        cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
        return Prediction(
            mean=mean,
            cov=cov,
            observable_ids=state["observable_ids"],
            semantics=self.semantics,
            component_mean=u,
            component_var=v,
        )

    def outputs_from_components(self, u: np.ndarray) -> np.ndarray:
        """Observables (original units) from retained scores ``u`` (..., k), without truncation error."""
        state = self._require_fitted()
        return state["output_mean"] + state["output_scale"] * (u @ state["components"] + state["pca_mean"])

    def predict_marginal(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and variance per observable, each (n_point, n_obs): the diagonal of
        :meth:`predict` without forming the covariance matrices (fast for many points)."""
        state = self._require_fitted()
        u, v = self.predict_components(points)
        W, scale = state["components"], state["output_scale"]
        var = (v @ W**2 + np.diag(state["truncation_cov"])) * scale**2
        return self.outputs_from_components(u), var

    def sample_component_functions(self, points, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Joint draws of the retained-score GP functions at ``points``: (n_draws, n_point, k).

        Each draw is one plausible emulator (latent function, no training noise, no truncation
        error), correlated across the points; the components are independent.
        """
        state = self._require_fitted()
        X = self._as_points(points)
        unit_X = (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
        n, k = X.shape[0], len(state["gps"])
        draws = np.empty((n_draws, n, k))
        for j, gp in enumerate(state["gps"]):
            mean, cov = gp.predict(unit_X, return_cov=True)
            jitter = 1e-10 * max(float(np.mean(np.diag(cov))), 1e-300)
            for attempt in range(8):
                try:
                    L = np.linalg.cholesky(cov + jitter * np.eye(n))
                    break
                except np.linalg.LinAlgError:
                    jitter *= 10
            else:
                raise np.linalg.LinAlgError(f"posterior covariance of component {j + 1} is not positive definite")
            draws[:, :, j] = mean + rng.standard_normal((n_draws, n)) @ L.T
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
                            else "independent between observables"
                        )
                        + "; independent between design points; the per-point projected noise variance is "
                        "the GP observation noise of each retained component (cross-component noise "
                        "correlation is neglected)",
                        **state["training_noise_info"],
                    }
                ),
            },
            "truncation": {
                "method": "training_residual",
                "definition": "S = R^T R / (n_train - 1), R = standardized training outputs minus "
                "their reconstruction from the retained components; constant in theta; in-sample"
                + (
                    "; the expected training-noise contribution P mean(N_i) P is subtracted and "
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
            "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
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
            "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        }
        joblib.dump(payload, model_path)
        (directory / "metadata.json").write_text(json.dumps(self.metadata(), indent=2) + "\n")
        return directory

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
        current = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
        if saved != current:
            warnings.warn(
                f"emulator saved with {saved}, loaded with {current}; predictions may differ",
                PocketknifeWarning,
                stacklevel=2,
            )
        emulator = cls(PCAGPSettings.model_validate(payload["settings"]), seed=payload["seed"])
        emulator._state = payload["state"]
        return emulator


def _remove_truncation_noise(raw: np.ndarray, mean_noise: np.ndarray, W: np.ndarray):
    """Subtract the expected training-noise contribution from the training-residual covariance.

    For noise with mean standardized covariance ``mean_noise`` (m, m) = mean_i N_i, the residuals
    R = Z P (P = I - W^T W) contribute E[R^T R]/(n-1) = P mean_noise P.  The difference is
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
    constant = float(kernel.k1.constant_value)
    length_scales = np.atleast_1d(kernel.k2.length_scale).astype(float)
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
