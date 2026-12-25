"""GP predictions averaged over the hyperparameters (``emulator.settings.hyperparameters: averaged``).

A best fit (``optimized``) takes one amplitude and one length scale per parameter as if they were known.
From few runs they are not, and the emulator's error bars come out too small.  Here each retained score's
hyperparameters are sampled from their posterior instead, and the prediction is that of the equal mixture of
the GPs with the sampled values: the mean of their means, and as variance the mean of their variances plus
the variance of their means.

The model of a score, normalized to zero mean and unit variance over the training runs, with inputs x in the
unit box and known noise variances a_i (each run's projected noise, plus the jitter; with noise shared between
runs, the part of it that is not shared), is

    y_i = m + f(x_i) + noise_i,   f ~ GP(0, s2 k),   m ~ N(0, 1),   noise_i ~ N(0, a_i),

with k the ARD Matern-5/2 kernel of the best fit.  The mean m is integrated out exactly (a constant added to
the kernel).  Priors on the signal variance s2 and the length scales l_d:

* ``saas`` (sparse axis-aligned subspaces; Eriksson and Jankowiak, UAI 2021): 1/l_d^2 = t2 r_d, with r_d
  half-Cauchy(1) for each parameter and one t2 half-Cauchy(0.1) for the component, and s2 ~ Gamma(2, rate
  0.15): the model of BoTorch's SaasFullyBayesianSingleTaskGP, except that the noise is known.  Most of the
  prior is near 1/l_d^2 = 0 (the component does not depend on the parameter), with a heavy tail for the
  parameters the runs show to matter.
* ``weak``: ln l_d ~ N(ln 2, 1), within the best fit's bounds, and s2 uniform in its logarithm within its
  bounds: no parameter is singled out.

With source runs (multifidelity) a score follows the autoregressive model of
:mod:`.multifidelity`, target = rho source + delta, and the source's, the discrepancy's and rho's values are
sampled together: k is then the linked kernel, with a mean and a prior as above for each of the two GPs, and
ln rho ~ N(0, 1): positive as in the best fit, and mostly between 0.4 and 2.7.

One emcee chain per component.  A walker can start next to a false optimum that no move leaves, or in a broad
region of low probability that the moves leave only slowly; its share of the draws would be far too large (one of
32, for a mode with e^-100 of the probability).  Twice in the burn-in, walkers whose log posterior is below any the
posterior reaches (STRANDED_MARGIN under the best), or that never came near the other walkers'
(STRANDED_BELOW_MEDIAN), are therefore moved to the position of another walker, if the others span every
direction; one still stranded afterwards is reported.  The draws averaged are taken at random from its last two
thirds and saved with the emulator, so every later prediction uses the same ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import emcee
import numpy as np

from . import _signals
from .config import AVERAGING_WALKERS as MIN_WALKERS
from .config import AveragingSettings
from .errors import PocketknifeError, RunInterrupted

#: Prior variance of the normalized score's mean, integrated out.
MEAN_VARIANCE = 1.0
#: weak prior: mean and sd of ln(length scale).
WEAK_LOG_LENGTH = (float(np.log(2.0)), 1.0)
#: saas prior: half-Cauchy scale of the component's t2; shape and rate of the signal variance's Gamma.
SAAS_GLOBAL_SCALE = 0.1
SAAS_VARIANCE = (2.0, 0.15)
#: Bound on the logs of the saas parameters: only to keep the numbers finite.
SAAS_LOG_BOUND = 30.0
#: Bound on |ln rho|, far beyond what its prior N(0, 1) allows: likewise only to keep the numbers finite.
LOG_RHO_BOUND = 20.0
#: Independent draws of the posterior (all walkers' steps kept over the autocorrelation time) below which the
#: chain is reported as short.
MIN_EFFECTIVE_DRAWS = 200
#: A walker is stranded if its log posterior lies this far below the best, plus one per dimension: for a Gaussian
#: posterior in 8 dimensions, 33 below the best has a probability of about 1e-10.
STRANDED_MARGIN = 25.0
#: Walkers below that after the burn-in are reported if they hold more than this share of the samples: about 1 in 15
#: sets of 32 draws then has one of theirs.
MAX_STRANDED_SHARE = 0.002
#: A walker is also stranded if over a whole stretch of the chain it never comes within this many nats of the median
#: log posterior of the walkers, which one that samples the posterior exceeds every few steps.
STRANDED_BELOW_MEDIAN = 3.0
#: Length scale, in unit inputs, of a parameter that a GP ignores.
INSENSITIVE_LENGTH_SCALE = 1e6
#: Largest array (numbers) a prediction builds at once.
CHUNK_ELEMENTS = 1 << 22


def matern52(log_theta: np.ndarray, squared_differences: np.ndarray) -> np.ndarray:
    """Kernels (S, a, b) for S rows (ln s2, ln l_1, ..., ln l_p) and squared input differences (a, b, p)."""
    a, b, p = squared_differences.shape
    r2 = 5.0 * np.exp(-2.0 * log_theta[:, 1:]) @ squared_differences.reshape(a * b, p).T
    r = np.sqrt(r2, out=r2)
    k = (1.0 + r + r * r / 3.0) * np.exp(-r)
    return (np.exp(log_theta[:, 0])[:, None] * k).reshape(len(log_theta), a, b)


def _squared_differences(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A[:, None, :] - B[None, :, :]) ** 2


def _log_half_cauchy(log_x: np.ndarray, scale: float) -> np.ndarray:
    """Log density (up to a constant) of ln x for x ~ half-Cauchy(scale)."""
    return log_x - np.logaddexp(0.0, 2.0 * (log_x - np.log(scale)))


def _saas(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ln s2, ln l) and the log prior for chain rows (ln s2, ln r_1, ..., ln r_p, ln t2)."""
    log_theta = np.column_stack([q[:, 0], -0.5 * (q[:, 1:-1] + q[:, -1:])])
    shape, rate = SAAS_VARIANCE
    log_prior = shape * q[:, 0] - rate * np.exp(np.minimum(q[:, 0], SAAS_LOG_BOUND))
    log_prior = log_prior + _log_half_cauchy(q[:, -1], SAAS_GLOBAL_SCALE) + _log_half_cauchy(q[:, 1:-1], 1.0).sum(axis=1)
    return log_theta, np.where((np.abs(q) < SAAS_LOG_BOUND).all(axis=1), log_prior, -np.inf)


def _weak(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from .emulator import CONSTANT_BOUNDS, LENGTH_SCALE_BOUNDS

    inside = ((q[:, 0] > np.log(CONSTANT_BOUNDS[0])) & (q[:, 0] < np.log(CONSTANT_BOUNDS[1]))
              & (q[:, 1:] > np.log(LENGTH_SCALE_BOUNDS[0])).all(axis=1)
              & (q[:, 1:] < np.log(LENGTH_SCALE_BOUNDS[1])).all(axis=1))
    mean, sd = WEAK_LOG_LENGTH
    return q, np.where(inside, -0.5 * (((q[:, 1:] - mean) / sd) ** 2).sum(axis=1), -np.inf)


PRIORS = {"saas": _saas, "weak": _weak}


class _Single:
    """The GP of one set of runs: inputs x, hyperparameter rows (ln s2, ln l_1, ..., ln l_p).  An instance adds the
    prior its chain samples."""

    def __init__(self, prior: str, p: int) -> None:
        self.p, self.prior, self._saas = p, PRIORS[prior], prior == "saas"
        #: Of a chain row, which prior() maps to a hyperparameter row and its log prior.
        self.dimension = p + (2 if self._saas else 1)

    def start(self, rng: np.random.Generator, walkers: int) -> np.ndarray:
        """Chain rows with moderate length scales and any signal variance near 1."""
        start = WEAK_LOG_LENGTH[0] + 0.7 * rng.standard_normal((walkers, self.p + 1))
        start[:, 0] = 0.7 * rng.standard_normal(walkers)
        if self._saas:
            t2 = -3.0 + 0.7 * rng.standard_normal(walkers)
            start = np.column_stack([start[:, 0] + 1.0, -2.0 * start[:, 1:] - t2[:, None], t2])
        return start

    @staticmethod
    def geometry(A: np.ndarray, B: np.ndarray):
        """What :meth:`kernel` needs to know of the inputs."""
        return _squared_differences(A, B)

    @staticmethod
    def kernel(log_theta: np.ndarray, geometry) -> np.ndarray:
        """(S, a, b) for S hyperparameter rows."""
        return matern52(log_theta, geometry) + MEAN_VARIANCE

    @staticmethod
    def variance(log_theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """The kernel's diagonal at X, (S, n_point) or (S, 1)."""
        return np.exp(log_theta[:, 0])[:, None] + MEAN_VARIANCE

    def pairs(self, X: np.ndarray):
        """What :meth:`fill` needs to know of the training inputs."""
        return self.geometry(X, X)

    def fill(self, K: np.ndarray, log_theta: np.ndarray, pairs) -> None:
        """Write the training runs' kernel into the first n rows and columns of the matrices K (S, n + 1, n + 1)."""
        K[:, :-1, :-1] = self.kernel(log_theta, pairs)

    @staticmethod
    def monitored(log_theta: np.ndarray) -> np.ndarray:
        """The quantities whose autocorrelation counts: beyond the clip a length scale no longer changes the kernel."""
        return np.concatenate([log_theta[:, :1], np.clip(log_theta[:, 1:], -10, 10)], axis=1)


class _Linked:
    """Source and target linked by target = rho source + delta, two GPs as :class:`_Single` describes: inputs
    (x, fidelity), fidelity 0 (source) or 1 (target), hyperparameter rows (the source's, delta's, ln rho).  The kernel is
    that of :class:`~.multifidelity.AutoregressiveKernel`.  The source's GP ignores the parameters ``absent`` (columns),
    whose length scales the chain then samples from the prior."""

    def __init__(self, prior: str, p: int, absent: Sequence[int] = ()) -> None:
        self._source, self._delta = _Single(prior, p - 1), _Single(prior, p - 1)  # p counts the fidelity
        self._absent = 1 + np.asarray(absent, dtype=int)
        self.dimension = self._source.dimension + self._delta.dimension + 1

    def prior(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self._source.dimension
        source, source_prior = self._source.prior(q[:, :d])
        delta, delta_prior = self._delta.prior(q[:, d:-1])
        log_prior = source_prior + delta_prior - 0.5 * q[:, -1] ** 2
        if self._absent.size:
            source = source.copy()  # the weak prior's is q itself
            source[:, self._absent] = np.log(INSENSITIVE_LENGTH_SCALE)
        return np.column_stack([source, delta, q[:, -1]]), np.where(np.abs(q[:, -1]) < LOG_RHO_BOUND, log_prior, -np.inf)

    def start(self, rng: np.random.Generator, walkers: int) -> np.ndarray:
        source, delta = self._source.start(rng, walkers), self._delta.start(rng, walkers)
        delta[:, 0] -= 1.5  # a discrepancy smaller than the source
        return np.column_stack([source, delta, 0.3 * rng.standard_normal(walkers)])

    @staticmethod
    def parts(log_theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The source's and delta's columns, and rho (S, 1)."""
        width = (log_theta.shape[1] - 1) // 2
        return log_theta[:, :width], log_theta[:, width:-1], np.exp(log_theta[:, -1:])

    @staticmethod
    def geometry(A: np.ndarray, B: np.ndarray):
        a, b = np.flatnonzero(A[:, -1] == 1), np.flatnonzero(B[:, -1] == 1)
        return (_squared_differences(A[:, :-1], B[:, :-1]), (A[:, -1][:, None] + B[:, -1][None, :]).astype(int),
                _squared_differences(A[a, :-1], B[b, :-1]), np.ix_(a, b))

    @classmethod
    def kernel(cls, log_theta: np.ndarray, geometry) -> np.ndarray:
        d2, power, d2_target, target = geometry
        source, delta, rho = cls.parts(log_theta)
        K = matern52(source, d2) + MEAN_VARIANCE
        K *= _powers(rho)[:, power]
        if d2_target.size:
            K[:, target[0], target[1]] += matern52(delta, d2_target) + MEAN_VARIANCE
        return K

    @classmethod
    def variance(cls, log_theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        source, delta, rho = cls.parts(log_theta)
        of_source, of_delta = (np.exp(part[:, :1]) + MEAN_VARIANCE for part in (source, delta))
        return np.where(X[:, -1][None, :] == 1, rho**2 * of_source + of_delta, of_source)

    @staticmethod
    def pairs(X: np.ndarray):
        # The Cholesky factorization reads the lower triangle only: with many runs the kernel costs more than it.
        i, j = np.tril_indices(len(X))
        d2, power = (X[i, :-1] - X[j, :-1]) ** 2, (X[i, -1] + X[j, -1]).astype(int)
        target = np.flatnonzero(power == 2)
        return d2[None], power, d2[target][None], target, i * (len(X) + 1) + j

    @classmethod
    def fill(cls, K: np.ndarray, log_theta: np.ndarray, pairs) -> None:
        """As :meth:`_Single.fill`, but the lower triangle only."""
        d2, power, d2_target, target, position = pairs
        source, delta, rho = cls.parts(log_theta)
        k = matern52(source, d2)[:, 0] + MEAN_VARIANCE
        k *= _powers(rho)[:, power]
        k[:, target] += matern52(delta, d2_target)[:, 0] + MEAN_VARIANCE
        K.reshape(len(K), -1)[:, position] = k

    @classmethod
    def monitored(cls, log_theta: np.ndarray) -> np.ndarray:
        source, delta, _ = cls.parts(log_theta)
        return np.concatenate([_Single.monitored(source), _Single.monitored(delta), log_theta[:, -1:]], axis=1)


def _powers(rho: np.ndarray) -> np.ndarray:
    """rho^0, rho^1 and rho^2, (S, 3): the factors on the source's kernel between runs of fidelities l and l', by l + l'."""
    return np.concatenate([np.ones_like(rho), rho, rho**2], axis=1)


def sample_hyperparameters(unit_X: np.ndarray, y: np.ndarray, noise: np.ndarray, settings: AveragingSettings,
                           seed: int, linked: bool = False,
                           absent_from_source: Sequence[int] = ()) -> tuple[np.ndarray, dict[str, Any]]:
    """Posterior draws (settings.draws, ...) of the hyperparameter rows, (ln s2, ln l), for normalized scores ``y``
    with noise variances ``noise``, and a record of the chain.  ``linked``: source and target runs together, with
    the fidelity as the inputs' last column (rows as :class:`_Linked` describes); the source's GP then ignores the
    columns ``absent_from_source``."""
    n, p = unit_X.shape
    model = _Linked(settings.prior, p, absent_from_source) if linked else _Single(settings.prior, p)
    prior, pairs = model.prior, model.pairs(unit_X)
    diagonal = np.arange(n)
    # The Cholesky factor of [[K, y], [y^T, big]] has (L^-1 y)^T as its last row: one batched call gives the
    # determinant and the quadratic form.  big > y^T K^-1 y, as K's eigenvalues are at least min(noise).
    corner = 2.0 * float(y @ y) / float(np.min(noise)) + 1.0

    def log_posterior(q: np.ndarray) -> np.ndarray:
        log_theta, out = prior(q)
        ok = np.isfinite(out)
        if not ok.any():
            return out
        K = np.zeros((int(ok.sum()), n + 1, n + 1))
        model.fill(K, log_theta[ok], pairs)
        K[:, diagonal, diagonal] += noise
        K[:, n, :n] = K[:, :n, n] = y
        K[:, n, n] = corner
        out[ok] += _log_likelihoods(K, n)
        return out

    rng = np.random.default_rng(seed)
    walkers = max(MIN_WALKERS, 2 * (model.dimension + 1))  # so that half of them span every direction
    start = model.start(rng, walkers)
    sampler = emcee.EnsembleSampler(
        walkers, start.shape[1], log_posterior, vectorize=True,
        moves=[(emcee.moves.StretchMove(), 0.4), (emcee.moves.DEMove(), 0.5), (emcee.moves.DEMove(gamma0=1.0), 0.1)])
    sampler.random_state = np.random.RandomState(int(rng.integers(2**31))).get_state()
    margin = STRANDED_MARGIN + start.shape[1]
    discard, best, moved, position = settings.steps // 3, -np.inf, 0, start
    for steps in (discard // 2, discard - discard // 2):
        state = _advance(sampler, position, steps)
        log_prob = sampler.get_log_prob()
        best = max(best, float(log_prob.max()))
        position = state.coords.copy()
        stranded = ~(state.log_prob >= best - margin) | _never_near(log_prob, state.log_prob)
        # The moves never leave the subspace the walkers span: unless the others span every direction (early in a
        # short burn-in they may still be a few that have arrived), the stranded ones stay where they are.
        if stranded.any() and _span_every_direction(position[~stranded]):
            position[stranded] = position[rng.choice(np.flatnonzero(~stranded), stranded.sum())]
            moved += int(stranded.sum())
        sampler.reset()
    _advance(sampler, position, settings.steps - discard)
    chain = sampler.get_chain()  # (steps, walkers, dimensions)
    log_prob = sampler.get_log_prob()
    best = float(log_prob.max())
    # Also walkers that arrived late: the draws from before would be far too many.
    far = log_prob < best - margin
    stranded = int(far.any(axis=0).sum()) if far.mean() > MAX_STRANDED_SHARE else 0
    stranded = max(stranded, int(_never_near(log_prob, log_prob).sum()))
    if not np.isfinite(log_prob).all():
        raise PocketknifeError("the hyperparameter chain has walkers without a valid GP fit: the kernel matrix is "
                               "ill-conditioned. Increase emulator.settings.jitter (numerical regularization)")
    kept = chain.reshape(-1, chain.shape[2])
    log_theta = prior(kept)[0]
    monitored = np.concatenate([log_prob[..., None], model.monitored(log_theta).reshape(*chain.shape[:2], -1)], axis=2)
    tau = _autocorrelation_time(monitored)
    draws = log_theta[rng.choice(len(log_theta), settings.draws, replace=False)]
    info = {
        "prior": settings.prior,
        "draws": settings.draws,
        "walkers": walkers,
        "steps": settings.steps,
        "discarded": discard,
        "acceptance_fraction": float(sampler.acceptance_fraction.mean()),
        "autocorrelation_time": tau,
        "effective_draws": len(kept) / tau if np.isfinite(tau) and tau > 0 else None,
        "best_log_posterior": best,
        "walkers_moved_in_burn_in": moved,
        "stranded_walkers": stranded,
    }
    return draws, info


def _advance(sampler: emcee.EnsembleSampler, start, steps: int) -> emcee.State:
    """``steps`` steps from ``start``; Ctrl-C stops the chain between two of them (within one, emcee would print a
    traceback of its own)."""
    _signals.check()
    with _signals.deferred(default_action=False) as stop:
        for state in sampler.sample(start, iterations=steps, skip_initial_state_check=True):
            if stop.signal_name is not None:
                raise RunInterrupted(f"{stop.signal_name} received")
    return state


def _never_near(log_prob: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per walker of ``log_prob`` (steps, walkers): whether it stayed STRANDED_BELOW_MEDIAN below the median of
    ``reference`` all along."""
    return ~(log_prob.max(axis=0) >= np.median(reference) - STRANDED_BELOW_MEDIAN)


def _autocorrelation_time(monitored: np.ndarray) -> float:
    """The longest autocorrelation time of the monitored quantities (steps, walkers, quantity), the log posterior
    first; NaN if a walker never moved."""
    if (np.ptp(monitored[:, :, 0], axis=0) == 0).any():
        return float("nan")
    times = []
    for j in range(monitored.shape[2]):
        # A walker may keep an irrelevant parameter's length scale beyond the clip all along: it says nothing there.
        varying = np.ptp(monitored[:, :, j], axis=0) > 0
        if varying.any():
            times.append(emcee.autocorr.integrated_time(monitored[:, varying, j:j + 1], tol=0, quiet=True)[0])
    return float(np.max(times))


def _span_every_direction(walkers: np.ndarray) -> bool:
    """Whether differences between the walkers (n, dimension) reach every point of the space."""
    n, dimension = walkers.shape
    return n > dimension and np.linalg.matrix_rank(walkers - walkers.mean(axis=0)) == dimension


def _log_likelihoods(K: np.ndarray, n: int) -> np.ndarray:
    """Log marginal likelihoods (without the constant) from the augmented matrices; -inf where K is not
    positive definite to rounding."""
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        if len(K) == 1:
            return np.array([-np.inf])
        return np.concatenate([_log_likelihoods(K[i:i + 1], n) for i in range(len(K))])
    return -0.5 * (L[:, n, :n] ** 2).sum(axis=1) - np.log(np.einsum("sii->si", L)[:, :n]).sum(axis=1)


class AveragedGP:
    """One score's GP averaged over hyperparameter draws, with the ``predict`` of scikit-learn's regressor.

    ``linked``: fitted to source and target runs; the last column of its inputs is then the fidelity, also of the
    points it predicts."""

    #: Emulators saved before 0.13 do not have it.
    linked = False

    def __init__(self, unit_X: np.ndarray, y: np.ndarray, noise: np.ndarray, log_theta: np.ndarray, y_mean: float,
                 y_sd: float, linked: bool = False) -> None:
        self.linked = bool(linked)
        self.X = np.array(unit_X)
        self.log_theta = np.array(log_theta)
        self.y_mean, self.y_sd = float(y_mean), float(y_sd)
        K = self._model.kernel(self.log_theta, self._model.geometry(self.X, self.X))
        index = np.arange(len(self.X))
        K[:, index, index] += noise
        # Inverses of the Cholesky factors: a prediction is then matrix products only.
        self.inverse = np.linalg.inv(np.linalg.cholesky(K))
        self.weights = np.einsum("sji,sj->si", self.inverse, self.inverse @ y)

    @property
    def _model(self) -> type:
        return _Linked if self.linked else _Single

    def _moments(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance under each draw, (S, n_point) each, normalized units."""
        Ks = self._model.kernel(self.log_theta, self._model.geometry(X, self.X))
        mean = np.einsum("svn,sn->sv", Ks, self.weights)
        reduction = ((Ks @ np.swapaxes(self.inverse, 1, 2)) ** 2).sum(axis=2)
        return mean, np.clip(self._model.variance(self.log_theta, X) - reduction, 0.0, None)

    def _per_draw(self, X: np.ndarray):
        """(mean, covariance between the points) under each draw in turn, normalized units."""
        kernel = self._model.kernel
        between, across = self._model.geometry(X, self.X), self._model.geometry(X, X)
        for s in range(len(self.log_theta)):
            theta = self.log_theta[s:s + 1]
            Ks = kernel(theta, between)[0]
            half = Ks @ self.inverse[s].T
            yield Ks @ self.weights[s], kernel(theta, across)[0] - half @ half.T

    def predict(self, X: np.ndarray, return_std: bool = False, return_cov: bool = False):
        X = np.asarray(X, dtype=float)
        if return_cov:
            means, total = [], np.zeros((len(X), len(X)))
            for mean, cov in self._per_draw(X):
                means.append(mean)
                total += cov
            means = np.array(means)
            deviation = means - means.mean(axis=0)
            cov = (total + deviation.T @ deviation) / len(means)
            return self.y_mean + self.y_sd * means.mean(axis=0), 0.5 * (cov + cov.T) * self.y_sd**2
        rows = max(1, CHUNK_ELEMENTS // (len(self.log_theta) * len(self.X)))
        mean, var = np.empty(len(X)), np.empty(len(X))
        for i in range(0, len(X), rows):
            m, v = self._moments(X[i:i + rows])
            mean[i:i + rows], var[i:i + rows] = m.mean(axis=0), v.mean(axis=0) + m.var(axis=0)
        mean = self.y_mean + self.y_sd * mean
        return (mean, self.y_sd * np.sqrt(var)) if return_std else mean

    def sample(self, X: np.ndarray, n_draws: int, rng: np.random.Generator, cholesky) -> np.ndarray:
        """Joint draws of the function at ``X``, (n_draws, n_point): each from the GP of one hyperparameter
        draw (the mixture itself, not a Gaussian with its moments)."""
        which = rng.integers(len(self.log_theta), size=n_draws)
        out = np.empty((n_draws, len(X)))
        for s, (mean, cov) in enumerate(self._per_draw(np.asarray(X, dtype=float))):
            rows = np.flatnonzero(which == s)
            if len(rows):
                out[rows] = mean + rng.standard_normal((len(rows), len(X))) @ cholesky(0.5 * (cov + cov.T)).T
        return self.y_mean + self.y_sd * out


def describe(gp: AveragedGP, chain: dict[str, Any], component: int, seed: int, parameter_names) -> dict[str, Any]:
    """The component's entry in the emulator metadata: medians and ranges of its hyperparameter draws."""
    draws = len(gp.log_theta)
    source, delta, rho = _Linked.parts(gp.log_theta) if gp.linked else (gp.log_theta, None, None)
    low, median, high = _quantiles(np.exp(source))
    messages, linked, kernel = [], {}, "Matern-5/2"
    if gp.linked:
        kernel = "rho x source + discrepancy, each Matern-5/2,"
        delta_low, delta_median, delta_high = _quantiles(np.exp(delta))
        rho_low, rho_median, rho_high = _quantiles(rho[:, 0])
        share_low, share, share_high = _quantiles(_source_share(gp))
        linked = {
            "rho": float(rho_median),
            "rho_68": [float(rho_low), float(rho_high)],
            "discrepancy_variance_normalized": float(delta_median[0]),
            "discrepancy_length_scales_unit_inputs": dict(zip(parameter_names, delta_median[1:].tolist())),
            "discrepancy_length_scales_68": {name: [float(a), float(b)] for name, a, b in
                                             zip(parameter_names, delta_low[1:], delta_high[1:])},
            "discrepancy_variance_68": [float(delta_low[0]), float(delta_high[0])],
            "source_share_of_target_variance": float(share),
            "source_share_of_target_variance_68": [float(share_low), float(share_high)],
        }
    effective = chain["effective_draws"]
    if effective is None or effective < MIN_EFFECTIVE_DRAWS:
        messages.append(
            f"PCA component {component + 1}: the chain that averages the GP hyperparameters is short (about "
            f"{0 if effective is None else effective:.0f} independent draws, {MIN_EFFECTIVE_DRAWS} wanted); increase "
            "emulator.settings.averaging.steps")
    if chain["stranded_walkers"]:
        messages.append(
            f"PCA component {component + 1}: {chain['stranded_walkers']} of the {chain['walkers']} walkers that average "
            "the GP hyperparameters were still in a region of low probability after the burn-in, which distorts the "
            "emulator's error bars; increase emulator.settings.averaging.steps, or change run.seed")
    return {
        "component": component + 1,
        "kernel": f"{kernel} averaged over {draws} hyperparameter draws ({chain['prior']} prior)",
        "signal_variance_normalized": float(median[0]),
        "length_scales_unit_inputs": dict(zip(parameter_names, median[1:].tolist())),
        "length_scales_68": {name: [float(a), float(b)] for name, a, b in zip(parameter_names, low[1:], high[1:])},
        "signal_variance_68": [float(low[0]), float(high[0])],
        **linked,
        "log_marginal_likelihood": None,
        "random_state": seed,
        "bound_hits": [],
        "averaging": chain,
        "warnings": messages,
        "notes": [],
    }


def _quantiles(values: np.ndarray) -> np.ndarray:
    """The 16, 50 and 84 % points over the draws."""
    return np.percentile(values, [16, 50, 84], axis=0)


def _source_share(gp: AveragedGP) -> np.ndarray:
    """Per draw, the share of the target's variation over its runs that comes from rho x source.  Not of the signal
    variances, as with a best fit: with long length scales, which the priors allow, only little of a large signal
    variance shows over the runs."""
    source, delta, rho = _Linked.parts(gp.log_theta)
    X = gp.X[gp.X[:, -1] == 1, :-1]
    d2 = _squared_differences(X, X)

    def variation(log_theta):  # the expected variance of a function of the GP over the points
        K = matern52(log_theta, d2)
        return np.clip(np.einsum("sii->s", K) / len(X) - K.mean(axis=(1, 2)), 0.0, None)

    from_source = rho[:, 0] ** 2 * variation(source)
    total = from_source + variation(delta)
    return np.divide(from_source, total, out=np.zeros_like(total), where=total > 0)
