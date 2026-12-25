"""Multifidelity emulation: runs of a cheaper, possibly biased source model help emulate
the target model, at which the analysis is made.

Both fidelities share one PCA basis.  Outputs are scaled with the target's mean and a common scale (the
square root of the mean of the two fidelities' variances, or the measurement standard errors); each
fidelity is centred on its own mean, and the basis is the leading eigenvectors of the average of the two
fidelities' covariances, so both weigh equally however many runs each has.  Source outputs whose spread
is very different from the target's (other units, another normalization) are first rescaled to it
(:func:`source_output_rescale`).  The truncation error is the target runs' residual covariance outside
the basis.

Each retained score follows the autoregressive model of Kennedy and O'Hagan (2000),

    target(x) = rho source(x) + delta(x),

with source and delta independent GPs and rho > 0 one number per component.  It is fitted as one GP over
all source and target runs, whose kernel (:class:`AutoregressiveKernel`) on (x, fidelity) is

    k_SS = k_S,   k_ST = rho k_S,   k_TT = rho^2 k_S + k_delta,

so the designs need not be nested, and per-point training noise enters as fixed observation noise.
With noise correlated between runs (common random numbers, ``design_correlated_standard_errors``), each
fidelity's realized output (its simulator plus that realization of its shared noise) is emulated instead, as
in the single-fidelity emulator: a noise term independent between runs is learned per fidelity
(:class:`FidelityWhiteKernel`, capped at each fidelity's projected supplied noise, left out of predictions),
and the target's latent prediction adds its realized noise from the target runs' factor.  With averaged
hyperparameters (:mod:`.averaging`) that term is not learned but set, per fidelity, to the share
of the noise that the factor of its runs says is not shared.  A fidelity whose runs share no noise (no common
column in their factor) keeps fixed observation noise, whatever the other's.  Whether the fidelities share
random numbers needs no declaration: shared noise is part of both realized outputs, which the autoregressive
model then links.
Each of k_S and k_delta is a constant plus an ARD Matern-5/2 kernel; the constant is the prior variance of that
level's mean (fixed, in normalized units), so predictions carry the uncertainty of the target's mean,
which few target runs estimate poorly.  The emulator predicts the target fidelity, with the interface of
:class:`~bayesian_pocketknife.emulator.PCAGPEmulator`.

:class:`EmukitMultiFidelityEmulator` uses Emukit's models instead (optional dependency): its linear model
(the same autoregressive model) and its nonlinear one, target(x) = g(x, source(x)) (NARGP, Perdikaris et
al. 2017), whose prediction is by Monte Carlo through the levels.
"""

from __future__ import annotations

import contextlib
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Hyperparameter, Kernel, Matern, Sum

from .averaging import INSENSITIVE_LENGTH_SCALE, AveragedGP, describe, sample_hyperparameters
from .config import AveragingSettings, PCAGPSettings
from .data import TrainingData, absent_from_source, source_runs_at
from .emulator import (
    CONSTANT_BOUNDS,
    FORMAT_VERSION,
    INDEPENDENT_NOISE_RELATIVE_BOUNDS,
    INDEPENDENT_RUNS_NOTE,
    INITIAL_LENGTH_SCALE,
    LENGTH_SCALE_BOUNDS,
    MIN_EIGENVALUE_RATIO,
    MIN_INDEPENDENT_NOISE_CAP,
    NOISE_DOMINATED_FRACTION,
    NO_VARIANCE,
    OPTIMUM_CONFIRMATION_TOLERANCE,
    PCAGPEmulator,
    RecordingLBFGSB,
    _factor_length_scales,
    _mean_noise_covariance,
    _private_share_of,
    _projected_noise_variance,
    _realized_noise_info,
    _realized_noise_state,
    _remove_truncation_noise,
    _varying_noise_variance,
    ill_conditioned_as_error,
    uncertainty_semantics,
)
from .errors import ConfigError, PocketknifeError, PocketknifeWarning

#: Bounds of rho, in normalized score units.  At the lower bound the source does not inform the component.
RHO_BOUNDS = (1e-2, 1e2)
#: Spreads (standard deviations over the runs) of an observable that differ by more than this factor between the
#: fidelities make every source output be rescaled to the target's spread (source_output_rescale).  On biased toy
#: sources (12-24 target runs), rescaling lowers the cross-validated error from a ratio of 3 on, and costs up to 10 %
#: at equal spreads and few target runs.
SOURCE_SPREAD_RATIO_MAX = 3.0
INITIAL_RHO = 1.0
#: Smallest diagonal term given to Emukit's GPy models (normalized units).
EMUKIT_MIN_JITTER = 1e-6
#: Prior variance of each level's mean (normalized score units, where the scores have variance 1): the
#: scores are centred on each fidelity's sample mean, so this carries the uncertainty of that estimate.
LEVEL_MEAN_VARIANCE = 1.0
SET_FIDELITY_NOISE_NOTE = (
    "with averaged hyperparameters the noise independent between runs is not learned: in every component it is a share of "
    "the supplied run noise, set for each fidelity whose runs share noise by the leave-one-out error of its noise factor: "
    "private_noise_share (target), source_independent_noise_share (source)"
)

MULTIFIDELITY_NOTES = {model: (
    " Multifidelity: the retained components are predicted at the target fidelity from the target and source "
    f"runs together ({text}, one PCA basis for both); "
    "the truncation covariance is the target runs' residual covariance."
) for model, text in (
    ("linear", "autoregressive model target = rho source + delta per component"),
    ("nonlinear", "nonlinear autoregressive model target(x) = g(x, source(x)) per component, with the uncertainty of "
     "source(x) propagated by Monte Carlo"),
)}


class AutoregressiveKernel(Kernel):
    """The autoregressive two-fidelity kernel on rows (x, l), l = 0 (source) or 1 (target) in the last column:

        k((x, l), (x', l')) = rho^(l + l') k_source(x, x') + l l' k_delta(x, x').

    So k_SS = k_source, k_ST = rho k_source and k_TT = rho^2 k_source + k_delta: the target is rho times the
    source plus an independent discrepancy delta.  rho is a hyperparameter (log scale, positive).
    """

    def __init__(self, source_kernel, delta_kernel, rho=INITIAL_RHO, rho_bounds=RHO_BOUNDS):
        self.source_kernel = source_kernel
        self.delta_kernel = delta_kernel
        self.rho = rho
        self.rho_bounds = rho_bounds

    def get_params(self, deep=True):
        params = dict(source_kernel=self.source_kernel, delta_kernel=self.delta_kernel, rho=self.rho,
                      rho_bounds=self.rho_bounds)
        if deep:
            params.update(("source_kernel__" + k, v) for k, v in self.source_kernel.get_params().items())
            params.update(("delta_kernel__" + k, v) for k, v in self.delta_kernel.get_params().items())
        return params

    @property
    def hyperparameter_rho(self):
        return Hyperparameter("rho", "numeric", self.rho_bounds)

    @property
    def hyperparameters(self):
        out = [Hyperparameter("source_kernel__" + h.name, h.value_type, h.bounds, h.n_elements)
               for h in self.source_kernel.hyperparameters]
        out += [Hyperparameter("delta_kernel__" + h.name, h.value_type, h.bounds, h.n_elements)
                for h in self.delta_kernel.hyperparameters]
        out.append(self.hyperparameter_rho)
        return out

    @property
    def theta(self):
        parts = [self.source_kernel.theta, self.delta_kernel.theta]
        if not self.hyperparameter_rho.fixed:
            parts.append(np.log([self.rho]))
        return np.concatenate(parts)

    @theta.setter
    def theta(self, theta):
        theta = np.asarray(theta, dtype=float)
        a, b = len(self.source_kernel.theta), len(self.delta_kernel.theta)
        self.source_kernel.theta = theta[:a]
        self.delta_kernel.theta = theta[a:a + b]
        if not self.hyperparameter_rho.fixed:
            self.rho = float(np.exp(theta[a + b]))

    @property
    def bounds(self):
        parts = [self.source_kernel.bounds, self.delta_kernel.bounds]
        if not self.hyperparameter_rho.fixed:
            parts.append(np.log(np.atleast_2d(np.asarray(self.rho_bounds, dtype=float))))
        parts = [np.atleast_2d(part) for part in parts if np.size(part)]
        return np.vstack(parts) if parts else np.empty((0, 2))

    def __eq__(self, other):
        return (type(self) is type(other) and self.source_kernel == other.source_kernel
                and self.delta_kernel == other.delta_kernel and self.rho == other.rho
                and self.rho_bounds == other.rho_bounds)

    @staticmethod
    def _levels(X: np.ndarray) -> np.ndarray:
        level = X[:, -1]
        if not np.all((level == 0.0) | (level == 1.0)):
            raise ValueError("the last input column must be the fidelity: 0 (source) or 1 (target)")
        return level

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.asarray(X, dtype=float)
        lx = self._levels(X)
        if Y is None:
            ly, Yx = lx, None
        else:
            if eval_gradient:
                raise ValueError("Gradient can only be evaluated when Y is None.")
            Y = np.asarray(Y, dtype=float)
            ly, Yx = self._levels(Y), Y[:, :-1]
        power = lx[:, None] + ly[None, :]
        F = self.rho ** power
        M = lx[:, None] * ly[None, :]
        if not eval_gradient:
            return F * self.source_kernel(X[:, :-1], Yx) + M * self.delta_kernel(X[:, :-1], Yx)
        Ks, dKs = self.source_kernel(X[:, :-1], eval_gradient=True)
        Kd, dKd = self.delta_kernel(X[:, :-1], eval_gradient=True)
        gradients = [F[:, :, None] * dKs, M[:, :, None] * dKd]
        if not self.hyperparameter_rho.fixed:
            gradients.append((power * F * Ks)[:, :, None])  # d/dlog(rho) of rho^power = power rho^power
        return F * Ks + M * Kd, np.concatenate(gradients, axis=2)

    def diag(self, X):
        X = np.asarray(X, dtype=float)
        level = self._levels(X)
        return self.rho ** (2 * level) * self.source_kernel.diag(X[:, :-1]) + level * self.delta_kernel.diag(X[:, :-1])

    def is_stationary(self):
        return False

    @property
    def requires_vector_input(self):
        return True

    def __repr__(self):
        return f"rho^(l+l') [{self.source_kernel}] + l l' [{self.delta_kernel}], rho={self.rho:.3g}"


def level_kernel(n_inputs: int, ignored: Sequence[int] = ()) -> Kernel:
    """One level's kernel: the fixed prior variance of its mean plus an amplitude times an ARD Matern-5/2, which
    does not depend on the inputs ``ignored`` (columns)."""
    scales, bounds, ignored = np.full(n_inputs, INITIAL_LENGTH_SCALE), LENGTH_SCALE_BOUNDS, list(ignored)
    if ignored:
        bounds = np.tile(LENGTH_SCALE_BOUNDS, (n_inputs, 1))
        scales[ignored] = bounds[ignored] = INSENSITIVE_LENGTH_SCALE  # equal bounds: not fitted
    return ConstantKernel(LEVEL_MEAN_VARIANCE, "fixed") + ConstantKernel(1.0, CONSTANT_BOUNDS) * Matern(
        length_scale=scales, length_scale_bounds=bounds, nu=2.5)


class FidelityWhiteKernel(Kernel):
    """White noise with its own level at each fidelity (the last input column: 0 source, 1 target).

    The noise of the realized outputs that is independent between runs (design_correlated_standard_errors).
    A level whose bounds are "fixed" is not fitted.
    """

    def __init__(self, source_noise_level=1.0, target_noise_level=1.0, source_noise_level_bounds=(1e-5, 1e5),
                 target_noise_level_bounds=(1e-5, 1e5)):
        self.source_noise_level = source_noise_level
        self.target_noise_level = target_noise_level
        self.source_noise_level_bounds = source_noise_level_bounds
        self.target_noise_level_bounds = target_noise_level_bounds

    @property
    def hyperparameter_source_noise_level(self):
        return Hyperparameter("source_noise_level", "numeric", self.source_noise_level_bounds)

    @property
    def hyperparameter_target_noise_level(self):
        return Hyperparameter("target_noise_level", "numeric", self.target_noise_level_bounds)

    def _levels(self, X: np.ndarray) -> np.ndarray:
        return np.where(AutoregressiveKernel._levels(np.asarray(X, dtype=float)) == 1.0,
                        self.target_noise_level, self.source_noise_level)

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.asarray(X, dtype=float)
        if Y is not None:
            if eval_gradient:
                raise ValueError("Gradient can only be evaluated when Y is None.")
            return np.zeros((len(X), len(Y)))
        target = AutoregressiveKernel._levels(X) == 1.0
        K = np.diag(self._levels(X))
        if not eval_gradient:
            return K
        gradients = []
        for name, rows in (("source_noise_level", ~target), ("target_noise_level", target)):
            if not getattr(self, f"hyperparameter_{name}").fixed:
                gradients.append(np.diag(getattr(self, name) * rows.astype(float))[:, :, None])  # d/dlog level
        n = len(X)
        return K, (np.concatenate(gradients, axis=2) if gradients else np.empty((n, n, 0)))

    def diag(self, X):
        return self._levels(X)

    def is_stationary(self):
        return False

    @property
    def requires_vector_input(self):
        return True

    def __repr__(self):
        return (f"white noise (source {self.source_noise_level:.3g}, target {self.target_noise_level:.3g})")


def _treated_as(factor) -> str:
    """The noise treatment of one fidelity under design_correlated_standard_errors, by whether its runs share
    noise (a standardized factor, or None)."""
    return "correlated_standard_errors" if factor is None else "design_correlated_standard_errors"


def with_fidelity_noise(kernel, caps: tuple[float | None, float | None]):
    """``kernel`` plus a :class:`FidelityWhiteKernel` whose levels are capped at ``caps`` (source, target;
    normalized units); a negligible cap, or None (known noise, not learned), fixes that level at 0."""
    low, high = INDEPENDENT_NOISE_RELATIVE_BOUNDS
    levels, bounds = [], []
    for cap in caps:
        if cap is None or cap < MIN_INDEPENDENT_NOISE_CAP:
            levels.append(0.0)
            bounds.append("fixed")
        else:
            levels.append(0.1 * cap)
            bounds.append((low * cap, high * cap))
    return kernel + FidelityWhiteKernel(levels[0], levels[1], bounds[0], bounds[1])


def strip_fidelity_noise(gp) -> tuple[float, float]:
    """Remove a fitted GP's :class:`FidelityWhiteKernel` from the kernel it predicts with; returns its levels
    (source, target; normalized units), (0, 0) without one."""
    kernel = gp.kernel_
    if isinstance(kernel, Sum) and isinstance(kernel.k2, FidelityWhiteKernel):
        gp.kernel_ = kernel.k1
        return float(kernel.k2.source_noise_level), float(kernel.k2.target_noise_level)
    return 0.0, 0.0


def _describe_fidelity_noise(info: dict[str, Any], component: int, levels, caps) -> None:
    # None: that fidelity's runs share no noise, so theirs is known and none is learned.
    levels = [None if cap is None else level for level, cap in zip(levels, caps)]
    info["independent_noise_normalized"] = {"source": levels[0], "target": levels[1]}
    info["independent_noise_cap_normalized"] = {"source": caps[0], "target": caps[1]}
    for name, level, cap in zip(("source", "target"), levels, caps):
        if cap is not None and cap >= MIN_INDEPENDENT_NOISE_CAP and level >= INDEPENDENT_NOISE_RELATIVE_BOUNDS[1] * cap * (1 - 1e-3):
            info["bound_hits"].append(f"{name} independent noise at its cap (the supplied run noise)")
            info["warnings"].append(
                f"PCA component {component + 1}: the {name} runs' learned noise independent between runs reached "
                "their supplied noise (its cap): their values scatter about a smooth function at least as much as "
                "all of their noise would. Check that the noise is shared between runs as the factor says "
                "(common random numbers), or the emulator lacks fit")


def _level_parts(kernel) -> tuple[float, np.ndarray]:
    """Amplitude and length scales of a :func:`level_kernel`."""
    product = kernel.k2
    return float(product.k1.constant_value), np.atleast_1d(product.k2.length_scale).astype(float)


def source_output_rescale(target_outputs: np.ndarray, source_outputs: np.ndarray) -> np.ndarray | None:
    """Per observable, the factor that gives the source outputs the target's standard deviation over the runs, if
    any observable's differ by more than SOURCE_SPREAD_RATIO_MAX; None if all are alike.

    The two fidelities share the output scale, the PCA basis and the score scale, so source outputs in other units
    or of another normalization would take over the basis and push rho to its bounds.  All observables are rescaled
    or none: rescaling some would distort the source's pattern across observables.  Alike spreads are left alone:
    their ratio, estimated from few target runs, would only add noise.  Observables constant at a fidelity keep 1.
    """
    constant = (np.ptp(target_outputs, axis=0) == 0) | (np.ptp(source_outputs, axis=0) == 0)
    target, source = target_outputs.std(axis=0), source_outputs.std(axis=0)
    ratio = np.divide(target, source, out=np.ones_like(target), where=~constant)
    return ratio if np.any(np.abs(np.log(ratio)) > np.log(SOURCE_SPREAD_RATIO_MAX)) else None


def nested_fraction(target_design: np.ndarray, source_design: np.ndarray) -> tuple[int, int]:
    """(target points with a source run at the same parameters, target points)."""
    return int(source_runs_at(target_design, source_design).any(axis=1).sum()), len(target_design)


def _principal_basis(Z_target: np.ndarray, Z_source: np.ndarray, k: int):
    """Leading k eigenvectors (k, m) and eigenvalues of the mean of the two fidelities' covariances (each
    centred on its own mean, ddof 0), with a deterministic sign (largest entry of each vector positive)."""
    C = 0.5 * Z_target.T @ Z_target / len(Z_target) + 0.5 * Z_source.T @ Z_source / len(Z_source)
    C = 0.5 * (C + C.T)
    eigenvalues, vectors = np.linalg.eigh(C)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    W = vectors[:, :k].T.copy()
    signs = np.sign(W[np.arange(k), np.argmax(np.abs(W), axis=1)])
    W *= signs[:, None]
    return W, np.clip(eigenvalues, 0.0, None), float(np.trace(C))


class MultiFidelityEmulator(PCAGPEmulator):
    """PCA + autoregressive two-fidelity GP emulator of the target fidelity (see the module docstring)."""

    method = "pca_gp_multifidelity"
    implementation = "builtin"

    # ------------------------------------------------------------------ fitting

    def _prepare(self, training: TrainingData, output_scale: np.ndarray | None) -> dict[str, Any]:
        """Scaling, the common basis, scores, the target truncation covariance and the projected noise."""
        settings = self.settings
        source = training.source
        if source is None:
            raise PocketknifeError("multifidelity emulation needs source runs (inputs.source_design and "
                                   "inputs.source_simulations)")
        mode = settings.training_noise
        noisy = mode != "deterministic"
        correlated = mode == "correlated_standard_errors"
        between = mode == "design_correlated_standard_errors"
        if between:  # a fidelity whose runs share no noise has known noise per run, as in the other noisy modes
            training = training.recognize_independent_runs()
            source = training.source
        for name, data in (("target", training), ("source", source)):
            if noisy and data.output_se is None:
                raise PocketknifeError(f"emulator.settings.training_noise = {mode!r} requires the {name} runs' "
                                       "standard errors")
            if not noisy and data.output_se is not None:
                raise PocketknifeError(f"the {name} runs carry standard errors but emulator.settings.training_noise "
                                       "is 'deterministic'; they must not be ignored")
            if between and data.output_noise_factor is None and data.output_corr is not None:
                continue
            if correlated != (data.output_corr is not None):
                raise PocketknifeError(
                    f"emulator.settings.training_noise = {mode!r} requires the {name} runs' noise correlation"
                    if correlated else
                    f"the {name} runs carry a noise correlation matrix but emulator.settings.training_noise is "
                    f"{mode!r}; it must not be ignored")
            if between != (data.output_noise_factor is not None):
                raise PocketknifeError(
                    f"emulator.settings.training_noise = {mode!r} requires the {name} runs' noise factor"
                    if between else
                    f"the {name} runs carry noise correlated between runs but emulator.settings.training_noise is "
                    f"{mode!r}; it must not be ignored")
        XT, YT = np.asarray(training.design, dtype=float), np.asarray(training.outputs, dtype=float)
        XS, YS = np.asarray(source.design, dtype=float), np.asarray(source.outputs, dtype=float)
        nT, nS, m = len(XT), len(XS), YT.shape[1]
        if nT < 2:
            raise PocketknifeError(f"multifidelity emulation needs at least 2 target runs; got {nT}")
        if nS < 2:
            dropped = ("; in validation, the source runs at held-out target points are dropped (validation."
                       "source_counterparts: drop): set it to 'keep' or add source runs"
                       if training.drop_source_counterparts else "")
            raise PocketknifeError(f"multifidelity emulation needs at least 2 source runs; got {nS}{dropped}")
        k = settings.pca_components
        limit = min(nT + nS - 2, m)  # each fidelity is centred on its own mean
        if k > limit:
            raise ConfigError(f"emulator.settings.pca_components = {k} is too large: with {nT} target runs, {nS} source "
                              f"runs and {m} observables at most {limit} components carry variance "
                              "(min(n_target + n_source - 2, n_observable))")

        constant = training.constant_columns()
        if constant is not None:
            raise PocketknifeError(f"no emulator can be fitted: {constant}")
        # The source's GP ignores a parameter that the source model does not have.  Its value there, a placeholder such as
        # -999, must not enter the range that scales the inputs.
        absent = absent_from_source(XT, XS)
        XS = np.where(absent, 0.5 * (XT.min(axis=0) + XT.max(axis=0)), XS)
        X = np.vstack([XS, XT])
        lower, upper = X.min(axis=0), X.max(axis=0)
        mean_T, mean_S = YT.mean(axis=0), YS.mean(axis=0)
        rescale = source_output_rescale(YT, YS)
        source_factor = np.ones(m) if rescale is None else rescale
        spread = np.sqrt(0.5 * (YT.var(axis=0) + source_factor**2 * YS.var(axis=0)))
        if settings.output_scaling == "measurement_sd":
            if output_scale is None:
                raise PocketknifeError("emulator.settings.output_scaling = 'measurement_sd' requires the measurement "
                                       "standard errors as output_scale (see output_scale_for)")
            y_scale = np.array(output_scale, dtype=float)
            if y_scale.shape != (m,) or not np.all(np.isfinite(y_scale) & (y_scale > 0)):
                raise PocketknifeError(f"output_scale must hold {m} finite positive values")
        else:
            if output_scale is not None:
                raise PocketknifeError("output_scale was given but emulator.settings.output_scaling is 'standard'; "
                                       "it must not be ignored")
            y_scale = spread
        ZT = (YT - mean_T) / y_scale  # the target, centred on its mean: the prediction's reference
        source_scale = y_scale / source_factor  # the source's outputs and noise, on the target's scale
        ZS = (YS - mean_S) / source_scale  # the source, centred on its own mean
        variance_T, variance_S = float(ZT.var(axis=0).sum()), float(ZS.var(axis=0).sum())
        W, eigenvalues, total = _principal_basis(ZT, ZS, k)
        if eigenvalues[k - 1] <= MIN_EIGENVALUE_RATIO * eigenvalues[0]:
            raise ConfigError(f"emulator.settings.pca_components = {k}: component {k} carries no variance "
                              f"(eigenvalue ratio {eigenvalues[k - 1] / eigenvalues[0]:.2e}); use fewer components")
        tT, tS = ZT @ W.T, ZS @ W.T
        residual = ZT - tT @ W
        truncation_cov = residual.T @ residual / (nT - 1)
        truncation_cov = 0.5 * (truncation_cov + truncation_cov.T)
        target_total = float(np.trace(ZT.T @ ZT))
        if target_total <= NO_VARIANCE * ZT.size:  # a rounding error: these target runs' outputs do not vary
            target_total = float("nan")
        noise_T, noise_S = np.zeros((nT, k)), np.zeros((nS, k))
        varying_noise_T = noise_T  # the part that varies between target runs, for the noise fractions
        noise_info, FT, FS = None, None, None
        if noisy:
            AT, AS = np.asarray(training.output_se) / y_scale, np.asarray(source.output_se) / source_scale
            RT = None if training.output_corr is None else np.asarray(training.output_corr, dtype=float)
            RS = None if source.output_corr is None else np.asarray(source.output_corr, dtype=float)
            # Noise shared between runs: the realized-output model.  A fidelity's shared noise is
            # part of its emulated function; its projected run noise only caps its learned independent noise.
            # Otherwise each run's projected noise is its observation noise.
            if source.output_noise_factor is not None:
                FS = np.asarray(source.output_noise_factor, dtype=float) / source_scale[None, :, None]
                noise_S = (np.einsum("jl,ilr->ijr", W, FS) ** 2).sum(axis=2)
            else:
                noise_S = _projected_noise_variance(AS, W, RS)
            if training.output_noise_factor is not None:
                FT = np.asarray(training.output_noise_factor, dtype=float) / y_scale[None, :, None]
                noise_T = (np.einsum("jl,ilr->ijr", W, FT) ** 2).sum(axis=2)
                varying_noise_T = _varying_noise_variance(FT, W)
                noise_info = {"truncation_trace": float(np.trace(truncation_cov)),
                              "truncation_note": "the target runs' residual covariance of the realized outputs, "
                              "nothing subtracted (the shared noise is part of the emulated function)"}
            else:
                noise_T = _projected_noise_variance(AT, W, RT)
                varying_noise_T = noise_T
                mean_noise = _mean_noise_covariance(AT, RT)
                truncation_cov, noise_info = _remove_truncation_noise(truncation_cov, mean_noise, W)
            noise_info["mean_standardized_noise_variance_by_observable"] = (AT**2).mean(axis=0).tolist()
            for key, A, variance in (("mean_noise_variance_over_output_variance", AT, variance_T),
                                     ("source_mean_noise_variance_over_output_variance", AS, variance_S)):
                noise_info[key] = float((A**2).mean(axis=0).sum() / variance) if variance > 0 else None
            if FT is not None and FS is not None:
                noise_info["noise_correlation"] = {
                    "between_design_points": True,
                    "rank": int(FT.shape[2]),
                    "source_rank": int(FS.shape[2]),
                }
            elif RT is not None or RS is not None:
                noise_info["noise_correlation"] = {
                    fidelity: {"between_design_points": True, "rank": int(F.shape[2])} if F is not None else
                    {"shared_by_all_runs": R.ndim == 2,
                     "max_abs_offdiagonal": float(np.abs(R[..., ~np.eye(m, dtype=bool)]).max()) if m > 1 else 0.0,
                     **({"independent_runs": INDEPENDENT_RUNS_NOTE} if between else {})}
                    for fidelity, F, R in (("target", FT, RT), ("source", FS, RS))}
            if between:
                noise_info["source_mode"] = _treated_as(FS)
        unit = lambda x: (x - lower) / (upper - lower)  # noqa: E731
        inputs = np.vstack([np.hstack([unit(XS), np.zeros((nS, 1))]), np.hstack([unit(XT), np.ones((nT, 1))])])
        return {
            "W": W, "eigenvalues": eigenvalues, "total": total, "target_total": target_total, "tT": tT, "tS": tS,
            "truncation_cov": truncation_cov, "noise": np.vstack([noise_S, noise_T]), "noise_info": noise_info,
            "inputs": inputs, "lower": lower, "upper": upper, "mean_T": mean_T, "mean_S": mean_S,
            "absent": np.flatnonzero(absent),
            "y_scale": y_scale, "rescale": rescale, "varying_noise_T": varying_noise_T, "nT": nT, "nS": nS,
            "noisy": noisy, "FT": FT, "FS": FS, "source_shared": FS is not None, "unit_XT": unit(XT), "variance_T": variance_T,
            "noise_correlation": None if training.output_corr is None else np.array(training.output_corr, dtype=float),
            "training_noise": _treated_as(FT) if between else mode,
        }

    def fit(self, training: TrainingData, output_scale: np.ndarray | None = None) -> MultiFidelityEmulator:
        settings = self.settings
        if settings.multifidelity is None or settings.multifidelity.implementation != self.implementation:
            raise PocketknifeError(f"{type(self).__name__} needs emulator settings with multifidelity.implementation "
                                   f"{self.implementation!r}; make_emulator picks the class the settings describe")
        prep = self._prepare(training, output_scale)
        k, p = settings.pca_components, training.design.shape[1]
        seeds = np.random.SeedSequence(self.seed).generate_state(k)
        models, infos, score_sds, independent = [], [], [], []
        FT, nS = prep["FT"], prep["nS"]
        # The fidelities (source, target) whose runs share noise; the part they do not share is learned (or, averaged,
        # set), the other fidelity's noise is known.
        sharing = np.array([prep["source_shared"], FT is not None])
        known_rows = np.repeat(~sharing, [nS, prep["nT"]])
        averaged, interpolation, set_shares = settings.hyperparameters == "averaged", None, [0.0, 0.0]
        if averaged:  # set as with one fidelity (PCAGPEmulator.fit)
            if prep["source_shared"]:
                set_shares[0] = _private_share_of(_factor_length_scales(prep["inputs"][:nS, :-1], prep["FS"])[1], 0.0)
            if FT is not None:
                interpolation = _factor_length_scales(prep["unit_XT"], FT)
                set_shares[1] = _private_share_of(interpolation[1], 0.0)
        for j in range(k):
            y = np.concatenate([prep["tS"][:, j], prep["tT"][:, j]])
            score_var = float(np.var(y))
            score_sds.append(float(np.sqrt(score_var)))
            caps = None
            if sharing.any():
                # Noise independent between runs at a fidelity whose runs share noise: a learned white-noise
                # level, capped at its mean projected run noise (normalized units), or a set share of that;
                # left out of predictions.
                means = (prep["noise"][:nS, j].mean(), prep["noise"][nS:, j].mean())
                caps = tuple(float(mean / score_var) if on else None for mean, on in zip(means, sharing))
                alpha = settings.jitter
                if known_rows.any():
                    alpha = settings.jitter + np.where(known_rows, prep["noise"][:, j] / score_var, 0.0)
                if averaged:
                    levels = [0.0 if cap is None else share * cap for share, cap in zip(set_shares, caps)]
                    alpha = alpha + np.repeat(levels, [nS, prep["nT"]])
            else:
                alpha = settings.jitter + (prep["noise"][:, j] / score_var if prep["noisy"] else 0.0)
            model, info = self._fit_component(j, prep["inputs"], y, alpha, int(seeds[j]), p, training.parameter_names,
                                              prep["absent"], independent_caps=caps)
            if caps is not None:
                if averaged:
                    info["independent_noise_normalized"] = {
                        name: None if cap is None else level
                        for name, level, cap in zip(("source", "target"), levels, caps)}
                else:
                    levels = strip_fidelity_noise(model)
                    _describe_fidelity_noise(info, j, levels, caps)
                independent.append([level * score_var for level in levels])  # score units
            if prep["noisy"]:
                target_var = float(np.var(prep["tT"][:, j]))  # the target runs' own, not that of both fidelities
                fraction = float(prep["varying_noise_T"][:, j].mean() / target_var) if target_var > 0 else None
                info["training_noise_fraction_of_score_variance"] = fraction
                if fraction is not None and fraction > NOISE_DOMINATED_FRACTION:
                    info["notes"].append(f"PCA component {j + 1}: the target runs' training noise is {fraction:.0%} "
                                         "of the score variance; this component is noise dominated")
            for message in info["warnings"]:
                warnings.warn(message, PocketknifeWarning, stacklevel=2)
            models.append(model)
            infos.append(info)
        nested, _ = nested_fraction(training.design, training.source.design)
        W = prep["W"]
        target_ratio = (np.sum(prep["tT"] ** 2, axis=0) / prep["target_total"]).tolist()
        self._state = {
            "parameter_names": tuple(training.parameter_names),
            "observable_ids": tuple(training.observable_ids),
            "training_design_ids": tuple(training.design_ids),
            "source_design_ids": tuple(training.source.design_ids),
            "input_lower": prep["lower"],
            "input_upper": prep["upper"],
            "target_lower": np.min(training.design, axis=0),
            "target_upper": np.max(training.design, axis=0),
            "output_mean": prep["mean_T"],
            "source_output_mean": prep["mean_S"],
            "source_output_rescale": prep["rescale"],
            "output_scale": prep["y_scale"],
            "standardized_variance": prep["variance_T"],
            "pca": None,
            "components": W,
            "pca_mean": np.zeros(W.shape[1]),
            "explained_variance": prep["eigenvalues"][:k],
            "explained_variance_ratio": prep["eigenvalues"][:k] / prep["total"],
            "target_explained_variance_ratio": np.array(target_ratio),
            "truncation_cov": prep["truncation_cov"],
            "training_noise": prep["training_noise"],  # the target runs' treatment, see PCAGPEmulator.training_noise
            "training_noise_info": prep["noise_info"],
            # The target's: held-out target points are predicted with it (see _target_correlation).
            "noise_correlation": prep["noise_correlation"],
            "noise_rank": None if FT is None else int(FT.shape[2]),
            "score_sd": np.array(score_sds),
            "gps": models,
            "gp_info": infos,
            "nested_target_points": nested,
            "absent_from_source": tuple(training.parameter_names[i] for i in prep["absent"]),
        }
        independent = np.array(independent)  # (k, 2): source, target
        noise_T, noise_S = prep["noise"][nS:], prep["noise"][:nS]
        if FT is not None:
            # Predictions are at the target fidelity: the realized noise and the independent share are the
            # target runs'.
            self._state.update(_realized_noise_state(prep["unit_XT"], FT, W, noise_T, independent[:, 1], interpolation))
            self._state["training_noise_info"].update(_realized_noise_info(self._state, noise_T))
        if prep["source_shared"]:
            source_noise = float(noise_S.mean(axis=0).sum())
            self._state["training_noise_info"]["source_independent_noise_share"] = (
                float(np.clip(independent[:, 0].sum() / source_noise, 0, 1)) if source_noise > 0 else 0.0)
        if averaged and sharing.any():
            self._state["training_noise_info"].update(independent_noise_set=True,
                                                      independent_noise_note=SET_FIDELITY_NOISE_NOTE)
        return self

    def _fit_component(self, j, inputs, y, alpha, seed, p, parameter_names, absent, independent_caps=None):
        if self.settings.hyperparameters == "averaged":
            y_mean, y_sd = float(y.mean()), float(y.std())
            target, noise = (y - y_mean) / y_sd, np.broadcast_to(np.asarray(alpha, dtype=float), len(y))
            draws, chain = sample_hyperparameters(inputs, target, noise, self.settings.averaging or AveragingSettings(),
                                                  seed, linked=True, absent_from_source=absent)
            with ill_conditioned_as_error(j + 1):
                gp = AveragedGP(inputs, target, noise, draws, y_mean, y_sd, linked=True)
            return gp, describe(gp, chain, j, seed, parameter_names)
        kernel = AutoregressiveKernel(level_kernel(p, absent), level_kernel(p))
        if independent_caps is not None:
            kernel = with_fidelity_noise(kernel, independent_caps)
        optimizer = RecordingLBFGSB()
        gp = GaussianProcessRegressor(kernel=kernel, optimizer=optimizer, alpha=alpha, normalize_y=True,
                                      n_restarts_optimizer=self.settings.optimizer_restarts, random_state=seed)
        with warnings.catch_warnings(), ill_conditioned_as_error(j + 1):
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(inputs, y)
        return gp, describe_autoregressive_gp(gp, j, seed, parameter_names, optimizer.runs)

    # ------------------------------------------------------------------ prediction

    @property
    def training_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The range of the target runs.  The source runs may reach further (``input_bounds`` covers both),
        but there the discrepancy between the fidelities is extrapolated."""
        state = self._require_fitted()
        if "target_lower" not in state:
            warnings.warn("this multifidelity emulator was saved without the range of its target runs: the "
                          "extrapolation checks use the range of the target and source runs together. Fit it "
                          "again to check against the target runs", PocketknifeWarning, stacklevel=2)
            return self.input_bounds
        return np.array(state["target_lower"], dtype=float), np.array(state["target_upper"], dtype=float)

    def _gp_location(self, unit_X: np.ndarray) -> np.ndarray:
        """Prediction points are at the target fidelity: the scaled parameters and the fidelity column 1."""
        return np.hstack([unit_X, np.ones((len(unit_X), 1))])

    @property
    def jitter(self) -> float:
        """The value on the kernel diagonals (normalized units)."""
        return self.settings.jitter

    @property
    def pca(self):
        raise PocketknifeError("the multifidelity emulator's basis is not a scikit-learn PCA: use "
                               "transform_outputs and the metadata")

    @property
    def semantics(self) -> str:
        return super().semantics + MULTIFIDELITY_NOTES[self.settings.multifidelity.model]

    def transform_outputs(self, outputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project target-fidelity outputs onto the retained components: (scores, standardized residual)."""
        state = self._require_fitted()
        Z = (np.atleast_2d(outputs) - state["output_mean"]) / state["output_scale"]
        W = state["components"]
        scores = Z @ W.T
        return scores, Z - scores @ W

    # ------------------------------------------------------------------ persistence

    def metadata(self) -> dict[str, Any]:
        state = self._require_fitted()
        trunc = state["truncation_cov"]
        trunc_eigen = np.linalg.eigvalsh(trunc)
        rank = int(np.sum(self.truncation_directions(trunc_eigen)))
        nT, nS = len(state["training_design_ids"]), len(state["source_design_ids"])
        mf = self.settings.multifidelity
        noise, averaged = self.training_noise, self.settings.hyperparameters == "averaged"
        return {
            "format_version": FORMAT_VERSION,
            "backend": self.backend,
            "method": self.method,
            "settings": self.settings.model_dump(mode="json"),
            "seed": self.seed,
            "parameter_names": list(state["parameter_names"]),
            "observable_ids": list(state["observable_ids"]),
            "training_design_ids": list(state["training_design_ids"]),
            "n_train": nT,
            "multifidelity": {
                "model": mf.model,
                "implementation": self.implementation,
                "n_target": nT,
                "n_source": nS,
                "source_design_ids": list(state["source_design_ids"]),
                "nested_target_points": state["nested_target_points"],
                "parameters_absent_from_source": list(state.get("absent_from_source", ())),
                "rho": [gp.get("rho") for gp in state["gp_info"]],
                "source_share_of_target_variance": [gp.get("source_share_of_target_variance")
                                                    for gp in state["gp_info"]],
                **({name: [gp[name] for gp in state["gp_info"]] for name in
                    ("rho_68", "source_share_of_target_variance_68")} if averaged else {}),
                "source_output_mean": state["source_output_mean"].tolist(),
                "source_output_rescale": None if state.get("source_output_rescale") is None
                else state["source_output_rescale"].tolist(),
                "note": "the analysis is at the target fidelity (design.csv); the source runs only train the "
                "emulator. "
                + ("rho: the source's coefficient per component (normalized score units); source share: the share of "
                   "the variation of each component over the target runs that comes from rho x source. Medians and 68 % "
                   "ranges over the hyperparameter draws. " if averaged else
                   "rho: the source's coefficient per component (normalized score units); source share: "
                   "rho^2 var_source / (rho^2 var_source + var_delta) from the fitted amplitudes. "
                   if mf.model == "linear" else "The nonlinear model has no rho and no source share. ")
                + "source_output_rescale: factor per observable on the source outputs before the fit (the target's spread "
                f"over the source's), applied when one differs from 1 by more than a factor {SOURCE_SPREAD_RATIO_MAX:g}; "
                "null: none",
            },
            "input_scaling": {
                "method": "training_bounds",
                "lower": state["input_lower"].tolist(),
                "upper": state["input_upper"].tolist(),
                "target_lower": [float(v) for v in state.get("target_lower", [])] or None,
                "target_upper": [float(v) for v in state.get("target_upper", [])] or None,
                "note": "lower, upper: bounds of the target and source runs it was fitted on, together. "
                "target_lower, target_upper: those of its target runs alone, beyond which the emulator extrapolates",
            },
            "output_scaling": {
                "method": self.settings.output_scaling,
                "mean": state["output_mean"].tolist(),
                "scale": state["output_scale"].tolist(),
                "note": "mean: the target runs'; scale: "
                + ("sqrt of the mean of the two fidelities' variances (ddof 0), the source's after its rescaling"
                   if self.settings.output_scaling == "standard" else
                   "measurement standard errors (sqrt of the measurement covariance diagonal)"),
            },
            "pca": {
                "n_components": len(state["gps"]),
                "method": "eigenvectors of the mean of the two fidelities' covariances, each centred on its own mean",
                "explained_variance": state["explained_variance"].tolist(),
                "explained_variance_ratio": state["explained_variance_ratio"].tolist(),
                "retained_variance_fraction": float(state["explained_variance_ratio"].sum()),
                "target_explained_variance_ratio": state["target_explained_variance_ratio"].tolist(),
                "target_retained_variance_fraction": float(state["target_explained_variance_ratio"].sum()),
                "components": state["components"].tolist(),
                "mean": state["pca_mean"].tolist(),
            },
            "training_noise": {
                "mode": noise,
                **({"model": "outputs are exact simulator evaluations"} if noise == "deterministic" else {
                    "model": _noise_model_text(noise, state["training_noise_info"].get("source_mode", noise), averaged),
                    **state["training_noise_info"]}),
            },
            "truncation": {
                "method": "training_residual",
                "definition": "S = R^T R / (n_target - 1), R = standardized target outputs minus their "
                "reconstruction from the retained components; constant in theta; in-sample"
                + ("; the expected training-noise contribution P mean(N_i) P is subtracted and the result clipped "
                   "to positive semidefinite" if noise in ("independent_standard_errors", "correlated_standard_errors")
                   else "; nothing subtracted: the noise shared between target runs is part of the emulated realized output"
                   if noise == "design_correlated_standard_errors" else ""),
                "trace_standardized": float(np.trace(trunc)),
                "fraction_of_standardized_variance": self.truncated_fraction,
                "rank": rank,
                "sd_original_units": np.sqrt(np.clip(np.diag(self.truncation_cov), 0, None)).tolist(),
            },
            "jitter": {
                "value": self.jitter,
                "applied_to": "diagonal of each component GP kernel matrix (normalized target units)",
                "meaning": "numerical regularization; not a training-noise model",
            },
            "gaussian_processes": state["gp_info"],
            "uncertainty_semantics": self.semantics,
            "versions": self._versions(),
        }



def _noise_model_text(mode: str, source_mode: str, averaged: bool = False) -> str:
    """The metadata's description of the training-noise model at both fidelities (``mode``: the target's).
    ``averaged``: averaged hyperparameters, with which the noise independent between runs is set, not learned."""
    term, level = (("a noise term independent between runs", "the share of its projected supplied noise that its factor "
                    "gives as not shared") if averaged else
                   ("a learned noise term independent between runs", "capped at its projected supplied noise"))
    text = "simulated value = latent simulator mean + Gaussian noise with the supplied standard error, "
    if mode != source_mode:
        shared, other = ("source", "target") if mode == "correlated_standard_errors" else ("target", "source")
        return text + (
            f"correlated between observables. The {shared} runs' noise is also correlated between runs (common random "
            "numbers): their realized output (the simulator plus this realization of the shared noise) is emulated, "
            f"with {term} ({level}, left out of predictions). The {other} runs share no noise: each run's projected noise "
            "variance is its GP observation noise, and a simulation sharing the training random numbers adds "
            + ("all of its own noise" if shared == "source" else
               "pi F F^T (F: its factor; pi: the target factor's leave-one-out error); the target's latent prediction "
               "adds its realized noise, Phi(x) Phi(x)^T (Phi: the target runs' factor averaged over nearby target "
               "runs)"))
    if mode == "independent_standard_errors":
        return text + ("independent between observables and runs, at both fidelities; the per-run projected noise "
                       "variance is the GP observation noise of each retained component")
    if mode == "correlated_standard_errors":
        return text + ("correlated between observables by each fidelity's supplied correlation, independent between "
                       "runs; the per-run projected noise variance is the GP observation noise of each retained "
                       "component (cross-component noise correlation is neglected)")
    return text + ("correlated between observables and between runs by each fidelity's supplied factor (common "
                   "random numbers, shared between the fidelities or not). Each fidelity's realized output (its "
                   f"simulator plus that realization of its shared noise) is emulated, with {term} "
                   f"per fidelity ({level}, left out of predictions); the target's latent prediction adds its realized "
                   "noise, Phi(x) Phi(x)^T (Phi: the target runs' factor averaged over nearby target runs), and a "
                   "target simulation sharing the training random numbers, with factor F, adds pi F F^T (pi: the target factor's leave-one-out error)")


def autoregressive_bound_checks(c: int, rho: float, source_amp: float, source_ell, delta_amp: float, delta_ell,
                                parameter_names) -> tuple[list[str], list[str], list[str]]:
    """Bound hits, warnings and notes of component ``c``'s fitted autoregressive hyperparameters."""
    hits, messages, notes = [], [], []
    if np.isclose(rho, RHO_BOUNDS[0], rtol=1e-3):
        hits.append(f"rho at lower bound {RHO_BOUNDS[0]}")
        messages.append(f"PCA component {c}: rho is at its lower bound ({RHO_BOUNDS[0]}); the source runs do not "
                        "inform this component (the target runs alone carry it)")
    elif np.isclose(rho, RHO_BOUNDS[1], rtol=1e-3):
        hits.append(f"rho at upper bound {RHO_BOUNDS[1]}")
        messages.append(f"PCA component {c}: rho is at its upper bound ({RHO_BOUNDS[1]}); the source varies far less "
                        "than the target in this component")
    if np.isclose(source_amp, CONSTANT_BOUNDS[0], rtol=1e-3):
        hits.append(f"source signal variance at lower bound {CONSTANT_BOUNDS[0]}")
    elif np.isclose(source_amp, CONSTANT_BOUNDS[1], rtol=1e-3):
        hits.append(f"source signal variance at upper bound {CONSTANT_BOUNDS[1]} (very smooth output)")
    if np.isclose(delta_amp, CONSTANT_BOUNDS[0], rtol=1e-3):
        hits.append(f"discrepancy variance at lower bound {CONSTANT_BOUNDS[0]}")
        notes.append(f"PCA component {c}: the discrepancy delta is at its smallest; rho times the source carries the "
                     "target")
    elif np.isclose(delta_amp, CONSTANT_BOUNDS[1], rtol=1e-3):
        hits.append(f"discrepancy variance at upper bound {CONSTANT_BOUNDS[1]} (very smooth discrepancy)")
    for level, ells in (("source", source_ell), ("discrepancy", delta_ell)):
        for name, ell in zip(parameter_names, ells):
            if np.isclose(ell, LENGTH_SCALE_BOUNDS[0], rtol=1e-3):
                hits.append(f"{level} length scale of {name} at lower bound {LENGTH_SCALE_BOUNDS[0]}")
                messages.append(f"PCA component {c}: the {level} GP's length scale for {name} is at its lower bound "
                                f"({LENGTH_SCALE_BOUNDS[0]}); outputs may be rough or noisy in this direction")
            elif np.isclose(ell, LENGTH_SCALE_BOUNDS[1], rtol=1e-3):
                hits.append(f"{level} length scale of {name} at upper bound {LENGTH_SCALE_BOUNDS[1]} (insensitive)")
    return hits, messages, notes


def _optimum_confirmed(runs: list[dict[str, Any]], name: str, messages: list[str]) -> bool | None:
    """Whether a converged optimizer run reached the best optimum found (None without runs); if not, adds a
    warning to ``messages``."""
    if not runs:
        return None
    best = min(run["negative_log_marginal_likelihood"] for run in runs)
    confirmed = any(run["converged"] and run["negative_log_marginal_likelihood"]
                    <= best + OPTIMUM_CONFIRMATION_TOLERANCE for run in runs)
    if not confirmed:
        failures = sorted({run["message"] for run in runs if not run["converged"]})
        messages.append(f"{name}: no converged L-BFGS-B run reached the selected hyperparameter optimum "
                        f"({'; '.join(failures)}); the fitted hyperparameters may be imprecise (try more "
                        "emulator.settings.optimizer_restarts)")
    return confirmed


def _emukit_runs(model, component: int, level: str | None = None, library: str = "Emukit") -> list[dict[str, Any]]:
    """The optimizer runs of a GPy model, as RecordingLBFGSB records them.  GPy leaves out runs that raised;
    if all did, the model still has its initial hyperparameters."""
    runs = [{**({} if level is None else {"level": level}), "converged": run.status == "Converged",
             "message": str(run.status), "negative_log_marginal_likelihood": float(run.f_opt),
             "iterations": None, "function_evaluations": int(run.funct_eval)} for run in model.optimization_runs]
    if not runs:
        raise PocketknifeError(f"{library}'s {'' if level is None else level + ' '}model for principal component "
                               f"{component} could not be fitted: every optimizer run failed")
    return runs


def describe_autoregressive_gp(gp, component: int, seed: int, parameter_names, runs) -> dict[str, Any]:
    """Fitted hyperparameters of one component's autoregressive GP, with bound checks."""
    kernel = gp.kernel_.k1 if isinstance(gp.kernel_, Sum) else gp.kernel_  # without its FidelityWhiteKernel
    source_amp, source_ell = _level_parts(kernel.source_kernel)
    delta_amp, delta_ell = _level_parts(kernel.delta_kernel)
    rho = float(kernel.rho)
    c = component + 1
    hits, messages, notes = autoregressive_bound_checks(c, rho, source_amp, source_ell, delta_amp, delta_ell,
                                                        parameter_names)
    confirmed = _optimum_confirmed(runs, f"PCA component {c}", messages)
    explained = rho**2 * source_amp
    return {
        "component": c,
        "kernel": str(kernel),
        "signal_variance_normalized": source_amp,
        "length_scales_unit_inputs": dict(zip(parameter_names, source_ell.tolist())),
        "rho": rho,
        "discrepancy_variance_normalized": delta_amp,
        "discrepancy_length_scales_unit_inputs": dict(zip(parameter_names, delta_ell.tolist())),
        "source_share_of_target_variance": float(explained / (explained + delta_amp)),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "random_state": seed,
        "bound_hits": hits,
        "optimizer_runs": runs,
        "optimum_confirmed_by_converged_run": confirmed,
        "warnings": messages,
        "notes": notes,
    }


# --------------------------------------------------------------------------- Emukit


def _require_emukit():
    try:
        import GPy  # noqa: F401
        import emukit  # noqa: F401
    except ImportError:
        raise PocketknifeError("emulator.settings.multifidelity.implementation 'emukit' needs Emukit with GPy: "
                               "pip install 'emukit[gpy]'") from None


@contextlib.contextmanager
def _seeded_global_numpy(seed: int):
    """GPy and Emukit draw from NumPy's global generator (restarts, Monte Carlo numbers): seed it, then restore."""
    state = np.random.get_state()
    np.random.seed(seed % 2**32)
    try:
        yield
    finally:
        np.random.set_state(state)


def _bound_gpy(kernel) -> None:
    """Give every Matern-5/2 part of a GPy kernel BPK's hyperparameter bounds (CONSTANT_BOUNDS on its variance,
    LENGTH_SCALE_BOUNDS on its length scales), so that Emukit fits the model the builtin emulator fits: unbounded,
    GPy runs very smooth outputs to amplitudes of 1e4-1e5 with long length scales, whose predictions are
    overconfident (on the multifidelity example: cross-validated likelihood chi2/m 3.5 against 1.2 bounded)."""
    import GPy

    if isinstance(kernel, GPy.kern.Matern52):
        kernel.variance.constrain_bounded(*CONSTANT_BOUNDS, warning=False)
        kernel.lengthscale.constrain_bounded(*LENGTH_SCALE_BOUNDS, warning=False)
    for part in getattr(kernel, "parts", []):
        _bound_gpy(part)


def _ignore_gpy(kernel, columns) -> None:
    """Make a GPy Matern kernel independent of the input ``columns``: their length scales are long and not fitted."""
    if len(columns):
        scales = kernel.lengthscale
        scales[columns].unconstrain()
        scales[columns] = INSENSITIVE_LENGTH_SCALE
        scales[columns].fix(warning=False)


def _emukit_hyperparameters(model, parameter_names) -> dict[str, Any]:
    """The fitted hyperparameters of Emukit's linear model, in the builtin metadata's terms."""
    out = {"rho": float(np.asarray(model.multifidelity.scaling_param).ravel()[0])}
    for level, kern in zip(("source", "discrepancy"), model.multifidelity.kernels):
        variance = float(np.asarray(kern.Mat52.variance).ravel()[0])
        ells = dict(zip(parameter_names, np.asarray(kern.Mat52.lengthscale).ravel().astype(float).tolist()))
        if level == "source":
            out["signal_variance_normalized"], out["length_scales_unit_inputs"] = variance, ells
        else:
            out["discrepancy_variance_normalized"] = variance
            out["discrepancy_length_scales_unit_inputs"] = ells
    explained = out["rho"] ** 2 * out["signal_variance_normalized"]
    out["source_share_of_target_variance"] = explained / (explained + out["discrepancy_variance_normalized"])
    return out


def _emukit_nonlinear_hyperparameters(model, parameter_names) -> dict[str, Any]:
    """The fitted hyperparameters of Emukit's nonlinear model: the source GP and, for the target, a kernel in
    (parameters) x (source output) plus a discrepancy kernel in the parameters."""

    def matern(kernel, names):
        return (float(np.asarray(kernel.variance).ravel()[0]),
                dict(zip(names, np.asarray(kernel.lengthscale).ravel().astype(float).tolist())))

    interaction, discrepancy = model.models[1].kern.parts
    scaling, previous = interaction.parts
    source, delta = matern(model.models[0].kern, parameter_names), matern(discrepancy, parameter_names)
    return {
        "signal_variance_normalized": source[0], "length_scales_unit_inputs": source[1],
        "discrepancy_variance_normalized": delta[0], "discrepancy_length_scales_unit_inputs": delta[1],
        "scaling_kernel": dict(zip(("variance", "length_scales_unit_inputs"), matern(scaling, parameter_names))),
        "source_output_kernel": dict(zip(("variance", "length_scale_source_output"),
                                         matern(previous, ("source output",)))),
    }


def nonlinear_bound_checks(c: int, fitted: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Bound hits, warnings and notes of component ``c``'s nonlinear model (no rho: the source's output is an
    input of the target's kernel)."""
    hits, messages = [], []
    parts = (("source", fitted["signal_variance_normalized"], fitted["length_scales_unit_inputs"]),
             ("discrepancy", fitted["discrepancy_variance_normalized"], fitted["discrepancy_length_scales_unit_inputs"]),
             ("scaling", *fitted["scaling_kernel"].values()), ("source-output", *fitted["source_output_kernel"].values()))
    for level, variance, ells in parts:
        for bound, side in zip(CONSTANT_BOUNDS, ("lower", "upper")):
            if np.isclose(variance, bound, rtol=1e-3):
                hits.append(f"{level} variance at {side} bound {bound}")
        for name, ell in ells.items():
            if np.isclose(ell, LENGTH_SCALE_BOUNDS[0], rtol=1e-3):
                hits.append(f"{level} length scale of {name} at lower bound {LENGTH_SCALE_BOUNDS[0]}")
                messages.append(f"PCA component {c}: the {level} kernel's length scale for {name} is at its lower bound "
                                f"({LENGTH_SCALE_BOUNDS[0]}); outputs may be rough or noisy in this direction")
            elif np.isclose(ell, LENGTH_SCALE_BOUNDS[1], rtol=1e-3):
                hits.append(f"{level} length scale of {name} at upper bound {LENGTH_SCALE_BOUNDS[1]} (insensitive)")
    return hits, messages, []


class EmukitComponent:
    """One retained score's Emukit model, on normalized scores (y / sd); predicts the target fidelity."""

    def __init__(self, model, nonlinear: bool, sd: float):
        self.model = model
        self.nonlinear = nonlinear
        self.sd = sd

    def predict(self, X_target: np.ndarray, return_std: bool = False, return_cov: bool = False):
        if self.nonlinear:
            if return_cov:
                raise PocketknifeError("the nonlinear multifidelity model gives no joint covariance between points")
            mean, var = self.model.predict(X_target)
        elif return_cov:
            mean, cov = self.model.predict_noiseless(X_target, full_cov=True)
            return mean[:, 0] * self.sd, cov * self.sd**2
        else:
            mean, var = self.model.predict_noiseless(X_target)
        mean, var = mean[:, 0] * self.sd, np.clip(var[:, 0], 0.0, None) * self.sd**2
        return (mean, np.sqrt(var)) if return_std else mean


class EmukitMultiFidelityEmulator(MultiFidelityEmulator):
    """The multifidelity emulator with Emukit's per-component models (linear or nonlinear), on BPK's common
    PCA basis.  Deterministic training data only (Emukit's noise is one level per fidelity)."""

    method = "pca_gp_multifidelity_emukit"
    implementation = "emukit"

    @property
    def jitter(self) -> float:
        return max(float(self.settings.jitter), EMUKIT_MIN_JITTER)

    def fit(self, training: TrainingData, output_scale: np.ndarray | None = None) -> EmukitMultiFidelityEmulator:
        _require_emukit()
        if self.settings.training_noise != "deterministic":
            raise PocketknifeError("the Emukit multifidelity models take deterministic training data only")
        return super().fit(training, output_scale)

    def _fit_component(self, j, inputs, y, alpha, seed, p, parameter_names, absent, independent_caps=None):
        import GPy
        from emukit.multi_fidelity.kernels import LinearMultiFidelityKernel
        from emukit.multi_fidelity.models import GPyLinearMultiFidelityModel
        from emukit.multi_fidelity.models.non_linear_multi_fidelity_model import (
            NonLinearMultiFidelityModel,
            make_non_linear_kernels,
        )

        mf = self.settings.multifidelity
        sd = float(np.std(y))
        Y = (y / sd)[:, None]
        noise = self.jitter
        restarts = self.settings.optimizer_restarts
        with _seeded_global_numpy(seed), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if mf.model == "linear":
                kernels = [GPy.kern.Bias(p, variance=LEVEL_MEAN_VARIANCE) + GPy.kern.Matern52(
                    p, lengthscale=np.full(p, INITIAL_LENGTH_SCALE), ARD=True) for _ in range(2)]
                for kern in kernels:
                    kern.bias.variance.fix()
                    _bound_gpy(kern)
                _ignore_gpy(kernels[0].Mat52, absent)
                kernel = LinearMultiFidelityKernel(kernels)
                kernel.scaling_param.constrain_bounded(*RHO_BOUNDS, warning=False)
                model = GPyLinearMultiFidelityModel(inputs, Y, kernel, n_fidelities=2)
                model.mixed_noise.Gaussian_noise.fix(noise)
                model.mixed_noise.Gaussian_noise_1.fix(noise)
                model.optimize_restarts(max(1, restarts + 1), verbose=False, robust=True)
                fitted = _emukit_hyperparameters(model, parameter_names)
                levels = {None: _emukit_runs(model, j + 1)}
            else:
                kernels = make_non_linear_kernels(GPy.kern.Matern52, 2, p, ARD=True)
                for kern in kernels:
                    _bound_gpy(kern)
                # The first GP sees the source runs only, which say nothing about the length scale of a parameter they do
                # not vary, absent or not.  Left at its start value, the GP would forget the source away from their
                # value, where the target runs are.
                source_runs = inputs[inputs[:, -1] == 0.0, :-1]
                _ignore_gpy(kernels[0], np.flatnonzero(np.ptp(source_runs, axis=0) == 0.0))
                model = NonLinearMultiFidelityModel(inputs, Y, n_fidelities=2, kernels=kernels, n_samples=mf.samples,
                                                    verbose=False, optimization_restarts=max(1, restarts + 1))
                # Emukit averages over random numbers, the same ones at every point, which would shift the mean by a
                # tenth of its error bar.  The quantiles of the normal distribution, scaled to its sd, do not.
                quantiles = stats.norm.ppf((np.arange(mf.samples) + 0.5) / mf.samples)
                model.monte_carlo_rand_numbers = (quantiles / quantiles.std())[:, None]
                for level in model.models:
                    level.Gaussian_noise.variance.fix(noise)
                model.optimize()
                fitted = _emukit_nonlinear_hyperparameters(model, parameter_names)
                levels = {name: _emukit_runs(level, j + 1, name)
                          for name, level in zip(("source", "target"), model.models)}
        component = EmukitComponent(model, mf.model == "nonlinear", sd)
        if mf.model == "nonlinear":
            hits, messages, notes = nonlinear_bound_checks(j + 1, fitted)
        else:
            hits, messages, notes = autoregressive_bound_checks(
                j + 1, fitted["rho"], fitted["signal_variance_normalized"],
                list(fitted["length_scales_unit_inputs"].values()), fitted["discrepancy_variance_normalized"],
                list(fitted["discrepancy_length_scales_unit_inputs"].values()), parameter_names)
        confirmed = [_optimum_confirmed(runs, f"PCA component {j + 1}" + ("" if name is None else f", {name} model"),
                                        messages) for name, runs in levels.items()]
        info = {
            "component": j + 1,
            "kernel": f"Emukit {mf.model} multifidelity model (GPy)",
            "rho": None,
            "source_share_of_target_variance": None,
            **fitted,
            "log_marginal_likelihood": float(model.log_likelihood()) if mf.model == "linear" else None,
            "random_state": seed,
            "bound_hits": hits,
            "optimizer_runs": [run for runs in levels.values() for run in runs],
            "optimum_confirmed_by_converged_run": all(confirmed),
            "warnings": messages,
            "notes": notes,
        }
        return component, info

    @property
    def gives_covariance_between_points(self) -> bool:
        return self.settings.multifidelity.model == "linear"

    def sample_component_functions(self, points, n_draws, rng):
        if self.settings.multifidelity.model == "nonlinear":
            raise PocketknifeError("the nonlinear multifidelity model gives no joint draws of the emulator")
        return super().sample_component_functions(points, n_draws, rng)

    def joint_covariance(self, points):
        if self.settings.multifidelity.model == "nonlinear":
            raise PocketknifeError("the nonlinear multifidelity model gives no joint covariance between points")
        return super().joint_covariance(points)

    @classmethod
    def load(cls, directory: str | Path) -> PCAGPEmulator:
        _require_emukit()  # before the pickle, which would fail on a missing module
        return super().load(directory)

    @classmethod
    def _versions(cls) -> dict[str, str]:
        _require_emukit()
        import GPy
        import emukit

        return {**super()._versions(), "emukit": emukit.__version__, "GPy": GPy.__version__}


EMULATOR_CLASSES = {cls.method: cls for cls in (PCAGPEmulator, MultiFidelityEmulator, EmukitMultiFidelityEmulator)}


def make_emulator(settings: PCAGPSettings, seed: int | None = None) -> PCAGPEmulator:
    """The emulator ``settings`` describe: PCA-GP (of the settings' back end), or multifidelity (builtin or Emukit)."""
    mf = settings.multifidelity
    if mf is None:
        from .backends import BACKENDS

        return BACKENDS[settings.backend](settings, seed=seed)
    if mf.implementation == "emukit":
        _require_emukit()
        return EmukitMultiFidelityEmulator(settings, seed=seed)
    return MultiFidelityEmulator(settings, seed=seed)


def load_emulator(directory: str | Path) -> PCAGPEmulator:
    """Load an emulator saved by ``save`` (of whichever class saved it); trusted files only (pickle)."""
    path = Path(directory) / "metadata.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError) as error:
        raise PocketknifeError(f"{path} cannot be read ({error}); fit the emulator again") from None
    method, backend = meta.get("method", PCAGPEmulator.method), meta.get("backend", PCAGPEmulator.backend)
    if method == PCAGPEmulator.method and backend != PCAGPEmulator.backend:
        from .backends import BACKENDS

        if backend not in BACKENDS:
            raise PocketknifeError(f"{directory}: unknown emulator backend {backend!r}")
        return BACKENDS[backend].load(directory)
    if method not in EMULATOR_CLASSES:
        raise PocketknifeError(f"{directory}: unknown emulator method {method!r}")
    return EMULATOR_CLASSES[method].load(directory)


def target_only_settings(settings: PCAGPSettings) -> PCAGPSettings:
    """The same settings without multifidelity: the target-only emulator the comparison fits."""
    return settings.model_copy(update={"multifidelity": None})


__all__ = ["AutoregressiveKernel", "EmukitMultiFidelityEmulator", "MultiFidelityEmulator", "load_emulator",
           "make_emulator", "nested_fraction", "target_only_settings"]
