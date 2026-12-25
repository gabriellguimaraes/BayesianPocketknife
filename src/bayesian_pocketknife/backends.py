"""Emulators of other libraries behind BPK's interface: GPy and surmise (``emulator.backend``).

Both keep BPK's inputs, output scaling, truncation covariance, validation and saved format, so that what
differs between two back ends is the fit itself:

* ``gpy``: BPK's PCA and GP model, fitted and predicted by GPy: a cross-check of scikit-learn's fit.
* ``surmise``: the PCA basis, the GPs and their fit are surmise's (methods ``PCSK`` and ``PCGP``).  Its bases are
  orthonormal in the outputs scaled to unit spread, BPK's own scaling, so its component predictions are carried
  through BPK's prediction code: the mean and covariance are surmise's own, except for the components it leaves
  out, whose covariance BPK adds by default (``truncation_error``).

Neither supports noise shared between runs (common random numbers) or multifidelity.
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from .config import GPySettings, PCAGPSettings, SurmiseSettings
from .data import TrainingData
from .emulator import (
    CONSTANT_BOUNDS,
    INITIAL_LENGTH_SCALE,
    LENGTH_SCALE_BOUNDS,
    PCAGPEmulator,
    _describe_gp,
    require_shared_noise_support,
)
from .errors import PocketknifeError, PocketknifeWarning

#: Points per call of surmise's prediction (its arrays hold points x observables x components).
SURMISE_CHUNK = 2000


# --------------------------------------------------------------------------- GPy


def _require_gpy() -> None:
    try:
        import GPy  # noqa: F401
    except ImportError:
        raise PocketknifeError("emulator.backend 'gpy' needs GPy: pip install GPy") from None


class GPyComponent:
    """One retained score's GPy model, on the normalized score, with the ``predict`` of scikit-learn's regressor."""

    def __init__(self, model, y_mean: float, y_sd: float) -> None:
        self.model, self.y_mean, self.y_sd = model, y_mean, y_sd

    def predict(self, X: np.ndarray, return_std: bool = False, return_cov: bool = False):
        mean, var = self.model.predict_noiseless(np.asarray(X, dtype=float), full_cov=return_cov)
        mean = self.y_mean + self.y_sd * mean[:, 0]
        if return_cov:
            return mean, var * self.y_sd**2
        return (mean, self.y_sd * np.sqrt(np.clip(var[:, 0], 0.0, None))) if return_std else mean


def _optimize_gpy(model, kernel, restarts: int, rng: np.random.Generator) -> None:
    """Fit from the initial values and from ``restarts`` starts log-uniform within the bounds, as scikit-learn does,
    and keep the best.  GPy's own optimize_restarts starts all runs close together, and misses optima."""
    for i in range(restarts + 1):
        if i:
            kernel.variance[:] = np.exp(rng.uniform(*np.log(CONSTANT_BOUNDS)))
            kernel.lengthscale[:] = np.exp(rng.uniform(*np.log(LENGTH_SCALE_BOUNDS), size=len(kernel.lengthscale)))
        try:
            model.optimize()
        except (np.linalg.LinAlgError, ZeroDivisionError, ValueError):
            continue  # a start whose kernel matrix is singular; _emukit_runs reports it if all are
    if model.optimization_runs:
        model.optimizer_array = min(model.optimization_runs, key=lambda run: run.f_opt).x_opt


class GPyEmulator(PCAGPEmulator):
    """:class:`PCAGPEmulator` with each retained score's GP fitted and predicted by GPy: the same model (known
    noise per run, the same bounds) through another implementation and optimizer."""

    backend = "gpy"
    settings_class = GPySettings
    supports_shared_noise = False

    def fit(self, training: TrainingData, output_scale: np.ndarray | None = None) -> GPyEmulator:
        _require_gpy()
        return super().fit(training, output_scale)

    def _fit_gp(self, j, unit_X, y, kernel, alpha, seed, parameter_names):
        import GPy

        from .multifidelity import _bound_gpy, _emukit_runs, _seeded_global_numpy

        n, p = unit_X.shape
        y_mean, y_sd = float(y.mean()), float(y.std())
        index = {"output_index": np.arange(n)[:, None]}
        with _seeded_global_numpy(seed), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gpy_kernel = GPy.kern.Matern52(p, ARD=True, lengthscale=np.full(p, INITIAL_LENGTH_SCALE))
            _bound_gpy(gpy_kernel)
            likelihood = GPy.likelihoods.HeteroscedasticGaussian(index, variance=1.0)
            model = GPy.core.GP(unit_X, ((y - y_mean) / y_sd)[:, None], gpy_kernel, likelihood, Y_metadata=index)
            model.likelihood.variance[:] = np.broadcast_to(alpha, n)[:, None]
            model.likelihood.variance.fix()
            _optimize_gpy(model, gpy_kernel, self.settings.optimizer_restarts, np.random.default_rng(seed))
        fitted = ConstantKernel(float(gpy_kernel.variance[0])) * Matern(np.array(gpy_kernel.lengthscale), nu=2.5)
        info = _describe_gp(
            SimpleNamespace(kernel_=fitted, log_marginal_likelihood_value_=float(model.log_likelihood())), j, seed,
            parameter_names, _emukit_runs(model, j + 1, library="GPy"))
        return GPyComponent(model, y_mean, y_sd), info

    @classmethod
    def load(cls, directory: str | Path) -> PCAGPEmulator:
        _require_gpy()  # before the pickle, which would fail on a missing module
        return super().load(directory)

    @classmethod
    def _versions(cls) -> dict[str, str]:
        import GPy

        return {**super()._versions(), "GPy": GPy.__version__}


# --------------------------------------------------------------------------- surmise


def _require_surmise() -> None:
    try:
        with warnings.catch_warnings():
            import surmise  # noqa: F401
    except ImportError:
        raise PocketknifeError("emulator.backend 'surmise' needs surmise (Python 3.11 or newer): "
                               "pip install surmise") from None


CORRELATIONS_DROPPED = (
    "surmise's PCSK takes the size of each run's noise only: the noise correlations between observables are given but "
    "left out of its fit (they are used for the held-out runs' own noise in the validation, and in the truncation "
    "covariance)")
_SURMISE_NOISE = {
    "PCSK": "each run's standard errors enter each component's GP, times a factor fitted with it (surmise's stochastic "
            "kriging); noise correlations between observables are left out of the fit",
    "PCGP": "the runs' standard errors are left out of the fit (ignore_training_noise): each component's GP fits one "
            "noise level of its own, the same for all runs, which is not part of the stated covariance",
}


class SurmiseEmulator(PCAGPEmulator):
    """surmise's PCSK or PCGP.  The components' errors at different points are treated as independent: surmise
    gives no covariance between points."""

    backend = "surmise"
    settings_class = SurmiseSettings
    supports_shared_noise = False
    gives_covariance_between_points = False

    def fit(self, training: TrainingData, output_scale: np.ndarray | None = None) -> SurmiseEmulator:
        _require_surmise()
        if self.settings.method == "PCSK" and self.settings.training_noise != "deterministic" and drops_correlations(
                training.recognize_independent_runs()):
            warnings.warn(CORRELATIONS_DROPPED, PocketknifeWarning, stacklevel=2)
        self._library: dict[str, Any] = {}
        super().fit(training, output_scale)
        state, info = self._state, self._library
        state["library"] = info
        if self.settings.truncation_error == "library":
            extra = np.asarray((info["standardpcinfo"] if "standardpcinfo" in info else info)["extravar"], dtype=float)
            state["truncation_cov"] = np.diag(extra / state["output_scale"] ** 2)
            if state["training_noise_info"] is not None:
                trace = float(np.trace(state["truncation_cov"]))
                state["training_noise_info"].update(truncation_trace_uncorrected=trace, truncation_trace_corrected=trace,
                                                    truncation_noise_trace_removed=0.0)
        return self

    def _fit_basis(self, Z, unit_X, training):
        import surmise

        method, k = self.settings.method, self.settings.pca_components
        args: dict[str, Any] = {}
        if method == "PCSK":
            args = {"simsd": np.asarray(training.output_se, dtype=float).T, "numpcs": -1 if k == "auto" else k}
        # surmise resets the warning filters and keeps one global generator, which it must be given.
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            surmise.set_RNG(np.random.default_rng(self.seed))
            model = surmise.emulator(x=np.arange(Z.shape[1], dtype=float)[:, None], theta=unit_X,
                                     f=np.asarray(training.outputs, dtype=float).T, method=method,
                                     args={**args, "warnings": False})
        info = model._info  # plain arrays: saved, and given back to the method's own predict
        basis = np.asarray(info["pcto"]).T  # (k, m), orthonormal, in outputs scaled to unit spread
        if not len(basis):
            raise PocketknifeError("surmise kept no principal component: the runs' noise exceeds the variation of the "
                                   "outputs over the design; set pca_components to keep a fixed number")
        self._library.update(info)
        full = PCA(svd_solver="full").fit(Z)
        variances = ((Z @ basis.T) ** 2).sum(axis=0) / (len(Z) - 1)
        full.explained_variance_ratio_ = variances / full.explained_variance_.sum()
        full.components_, full.explained_variance_, full.n_components_ = basis, variances, len(basis)
        return full

    def _fit_gp(self, j, unit_X, y, kernel, alpha, seed, parameter_names):
        """Nothing left to fit: the entry of surmise's component ``j``."""
        gp, p = self._library["emulist"][j], unit_X.shape[1]
        variance = float(y.var())
        info = {
            "component": j + 1,
            "kernel": f"surmise {self.settings.method}: product of Matern-3/2 kernels, one per parameter",
            "length_scales_unit_inputs": dict(zip(parameter_names, np.exp(gp["hypcov"][:p]).tolist())),
            "log_marginal_likelihood": None,
            "random_state": None,
            "bound_hits": [],
            "warnings": [],
            "notes": [],
        }
        if self.settings.method == "PCSK":
            info["signal_variance_normalized"] = float(gp["sig2"]) / variance
            info["training_noise_factor_fitted"] = float(gp["sig2"] * np.exp(gp["hypvarconst"])) / variance
        else:
            info["signal_variance_normalized"] = float(gp["sigma2hat"] * self._library["pcw"][j] ** 2
                                                       / len(self._library["scale"])) / variance
        return None, info

    def _component_predictions(self, unit_X):
        state = self._require_fitted()
        info, W, scale = state["library"], state["components"], state["output_scale"]
        method = importlib.import_module(f"surmise.emulationmethods.{self.settings.method}")
        # PCGP's variance is that of a new noisy run: with noisy runs, the noise it fitted is not the emulator's error.
        noise = 0.0
        if self.settings.method == "PCGP" and self.training_noise != "deterministic":
            basis = info["pct"] * (np.ravel(info["scale"]) / scale)[:, None]
            noise = np.array([gp["sigma2hat"] * np.exp(gp["hypnug"]) for gp in info["emulist"]]) * (basis**2).sum(axis=0)
        means, variances = [], []
        for i in range(0, len(unit_X), SURMISE_CHUNK):
            out: dict[str, Any] = {}
            with np.errstate(all="ignore"):
                method.predict(out, info, info["x"], unit_X[i:i + SURMISE_CHUNK])
            means.append(((out["mean"].T - state["output_mean"]) / scale) @ W.T)
            # covxhalf[l, i, j] = sd of component j at point i times its basis vector at observable l.
            total = ((out["covxhalf"] / scale[:, None, None]) ** 2).sum(axis=0)
            variances.append(np.where(np.isnan(total), np.nan, np.clip(total - noise, 0.0, None)))
        mean, var = np.concatenate(means), np.concatenate(variances)
        if not (np.isfinite(mean).all() and np.isfinite(var).all()):
            raise PocketknifeError(f"surmise's {self.settings.method} predicted non-finite values: its fit failed")
        return mean, var

    def joint_covariance(self, points) -> np.ndarray:
        """The points' own covariances (:meth:`predict`), zero between points: surmise gives none."""
        cov = self.predict(points).cov
        n, m = cov.shape[:2]
        joint = np.zeros((n, m, n, m))
        index = np.arange(n)
        joint[index, :, index, :] = cov
        return joint

    def sample_component_functions(self, points, n_draws, rng):
        raise PocketknifeError("surmise gives no joint draws of the emulator")

    @property
    def semantics(self) -> str:
        noisy = self.training_noise != "deterministic"
        return (
            f"Covariance of the latent simulator output from surmise's {self.settings.method}: its GPs' plug-in predictive "
            "variances of the retained principal components, propagated to the observables"
            + (", plus a constant PCA-truncation covariance estimated from training residuals"
               if self.settings.truncation_error == "training_residual" else
               ", plus surmise's residual variance per observable (PCGP)" if self.settings.method == "PCGP" else
               "; the components left out are not included, as in surmise")
            + (". Training noise: " + _SURMISE_NOISE[self.settings.method] if noisy else "")
            + ". Prediction errors at different points are treated as independent.")

    def metadata(self) -> dict[str, Any]:
        meta = super().metadata()
        meta["pca"]["svd_solver"] = "surmise"
        meta["jitter"] = {"value": None, "meaning": "surmise's own (a small nugget)"}
        if self.training_noise != "deterministic":
            meta["training_noise"]["model"] = _SURMISE_NOISE[self.settings.method]
        if self.settings.truncation_error == "library":
            meta["truncation"].update(method="library", definition=(
                "surmise's mean squared residual per observable, no covariance between observables"
                if self.settings.method == "PCGP" else "none: surmise's PCSK leaves the truncation error out"))
        return meta

    @classmethod
    def load(cls, directory: str | Path) -> PCAGPEmulator:
        _require_surmise()
        return super().load(directory)

    @classmethod
    def _versions(cls) -> dict[str, str]:
        from importlib.metadata import version

        return {**super()._versions(), "surmise": version("surmise")}


# --------------------------------------------------------------------------- dispatch and checks

BACKENDS = {cls.backend: cls for cls in (PCAGPEmulator, GPyEmulator, SurmiseEmulator)}
#: Distribution names, for the versions a run records.
BACKEND_PACKAGES = {"sklearn": [], "gpy": ["GPy"], "surmise": ["surmise"]}


def drops_correlations(training: TrainingData) -> bool:
    """Whether the runs' noise is correlated between observables."""
    corr = training.output_corr
    return corr is not None and bool(np.abs(np.asarray(corr) - np.eye(np.shape(corr)[-1])).max() > 1e-12)


def check_backend(settings: PCAGPSettings, training: TrainingData) -> None:
    """Refuse, before any fit, a library that is not installed and data the emulator does not support."""
    if settings.backend == "gpy":
        _require_gpy()
    elif settings.backend == "surmise":
        _require_surmise()
    if settings.training_noise == "design_correlated_standard_errors":
        training = training.recognize_independent_runs()
        if training.output_noise_factor is not None:
            require_shared_noise_support(settings, BACKENDS[settings.backend])
    if getattr(settings, "method", None) == "PCSK" and drops_correlations(training):
        warnings.warn(CORRELATIONS_DROPPED, PocketknifeWarning, stacklevel=2)


__all__ = ["BACKENDS", "GPyEmulator", "SurmiseEmulator", "check_backend"]
