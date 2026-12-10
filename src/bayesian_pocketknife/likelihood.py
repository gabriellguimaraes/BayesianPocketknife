"""The statistical problem: prior and Gaussian likelihood, independent of any sampler.

For measurement vector d, model mean mu(theta) and covariances::

    C_total(theta) = C_measurement + C_model(theta)
    r = d - mu(theta)
    log L = -1/2 [ r^T C_total^-1 r + log det C_total + n_obs log(2 pi) ]

The model is the emulator evaluated at the emulated parameters, multiplied per
observable by the scale factors F_l(theta) = prod_k lambda_k ** p_kl of the scale
parameters lambda_k (none by default)::

    mu(theta) = F * mu_emulator(theta_emulated)
    C_model(theta) = diag(F) C_emulator(theta_emulated) diag(F)

The measurement covariance is not scaled.

evaluated with a Cholesky factorization (no explicit inverse; the log-determinant
is kept).  The sum of covariances assumes independent measurement and emulator
errors.  No regularization is added: a failed factorization is an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Protocol

import numpy as np

from .data import Parameter
from .emulator import Prediction
from .errors import PocketknifeError

LOG_2PI = float(np.log(2.0 * np.pi))


class Emulator(Protocol):
    """Anything with ``predict(points) -> Prediction`` can serve as the model."""

    def predict(self, points) -> Prediction: ...


class UniformPrior:
    """Independent uniform priors on finite intervals."""

    def __init__(self, names: Sequence[str], lower, upper) -> None:
        self.names = tuple(names)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        if self.lower.shape != (len(self.names),) or self.upper.shape != self.lower.shape:
            raise ValueError("prior bounds must have one entry per parameter")
        if not np.all(self.upper > self.lower):
            raise ValueError("prior upper bounds must exceed lower bounds")
        self.log_density = -float(np.sum(np.log(self.upper - self.lower)))

    @classmethod
    def from_parameters(cls, parameters: Sequence[Parameter]) -> UniformPrior:
        return cls([p.name for p in parameters], [p.lower for p in parameters], [p.upper for p in parameters])

    @property
    def ndim(self) -> int:
        return len(self.names)

    def in_support(self, theta) -> np.ndarray:
        theta = np.atleast_2d(theta)
        return np.all((theta >= self.lower) & (theta <= self.upper), axis=1)

    def log_prob(self, theta) -> np.ndarray:
        """Normalized log density, ``-inf`` outside the support; shape ``(n_point,)``."""
        return np.where(self.in_support(theta), self.log_density, -np.inf)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.uniform(self.lower, self.upper, size=(n, self.ndim))

    def prior_transform(self, unit) -> np.ndarray:
        """Map the unit cube to the prior (for future nested samplers)."""
        return self.lower + np.asarray(unit) * (self.upper - self.lower)


def gaussian_loglike(data: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Batched multivariate normal log density of ``data`` given ``mean`` (n, m) and ``cov`` (n, m, m)."""
    mean = np.atleast_2d(mean)
    cov = np.asarray(cov)
    if cov.ndim == 2:
        cov = np.broadcast_to(cov, (mean.shape[0], *cov.shape))
    residual = data - mean
    chol = np.linalg.cholesky(cov)
    white = np.linalg.solve(chol, residual[..., None])[..., 0]
    log_det = 2.0 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    return -0.5 * ((white**2).sum(axis=-1) + log_det + residual.shape[-1] * LOG_2PI)


class Problem:
    """Prior + emulator-based Gaussian likelihood, with batched evaluation.

    ``emulator_uncertainty=False`` drops the whole emulator covariance (GP and
    PCA truncation terms) and treats the emulator mean as exact.

    ``scale_powers`` maps the names of *scale parameters* to their power per
    observable.  Scale parameters are sampled like the others but not passed to
    the emulator; they multiply observable l of the prediction by
    ``value ** power[l]``.  All other prior parameters are the emulator inputs, in
    prior order.
    """

    def __init__(
        self,
        prior: UniformPrior,
        emulator: Emulator,
        data: np.ndarray,
        measurement_cov: np.ndarray,
        emulator_uncertainty: bool = True,
        observable_ids: Sequence[str] | None = None,
        scale_powers: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.prior = prior
        self.emulator = emulator
        self.data = np.asarray(data, dtype=float)
        self.measurement_cov = np.asarray(measurement_cov, dtype=float)
        self.emulator_uncertainty = emulator_uncertainty
        m = self.data.shape[0]
        if self.measurement_cov.shape != (m, m):
            raise ValueError(f"measurement covariance must be ({m}, {m})")
        scale_powers = dict(scale_powers or {})
        unknown = [name for name in scale_powers if name not in prior.names]
        if unknown:
            raise ValueError(f"scale parameters {unknown} are not prior parameters")
        self.scale_index = np.array([j for j, n in enumerate(prior.names) if n in scale_powers], dtype=int)
        self.emulated_index = np.array([j for j, n in enumerate(prior.names) if n not in scale_powers], dtype=int)
        if self.emulated_index.size == 0:
            raise ValueError("at least one parameter must be an emulator input")
        if np.any(prior.lower[self.scale_index] <= 0):
            raise ValueError("scale parameters need a positive prior support")
        self.scale_powers = np.zeros((self.scale_index.size, m))
        for row, j in enumerate(self.scale_index):
            power = np.asarray(scale_powers[prior.names[j]], dtype=float)
            if power.shape != (m,) or not np.all(np.isfinite(power)):
                raise ValueError(f"scale powers of {prior.names[j]!r} must be {m} finite values")
            self.scale_powers[row] = power
        check = getattr(emulator, "check_compatible", None)
        if check is not None and observable_ids is not None:
            check(self.emulated_names, observable_ids)
        try:
            self._measurement_chol = np.linalg.cholesky(self.measurement_cov)
        except np.linalg.LinAlgError:
            raise PocketknifeError("measurement covariance is not positive definite") from None

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return self.prior.names

    @property
    def emulated_names(self) -> tuple[str, ...]:
        return tuple(self.prior.names[j] for j in self.emulated_index)

    @property
    def scale_names(self) -> tuple[str, ...]:
        return tuple(self.prior.names[j] for j in self.scale_index)

    def scale_factors(self, theta) -> np.ndarray:
        """Per-observable factors prod_k lambda_k ** p_kl, shape (n_point, n_observable)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        if self.scale_index.size == 0:
            return np.ones((theta.shape[0], self.data.shape[0]))
        return np.exp(np.log(theta[:, self.scale_index]) @ self.scale_powers)

    def predict(self, theta) -> Prediction:
        """Model prediction at full parameter points: emulator output times the scale factors.

        The covariance is the emulator covariance (zero with ``emulator_uncertainty=False``),
        scaled by the same factors.
        """
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        prediction = self.emulator.predict(theta[:, self.emulated_index])
        cov = self.emulator_covariance(prediction)
        if self.scale_index.size == 0:
            return replace(prediction, cov=cov)
        factors = self.scale_factors(theta)
        return replace(
            prediction,
            mean=prediction.mean * factors,
            cov=cov * factors[:, :, None] * factors[:, None, :],
            semantics=prediction.semantics + " Multiplied per observable by the scale factors of the scale parameters.",
            component_mean=None,
            component_var=None,
        )

    @property
    def measurement_chol(self) -> np.ndarray:
        """Lower Cholesky factor of the measurement covariance."""
        return self._measurement_chol

    @property
    def ndim(self) -> int:
        return self.prior.ndim

    def log_prior(self, theta) -> np.ndarray:
        return self.prior.log_prob(theta)

    def emulator_covariance(self, prediction: Prediction) -> np.ndarray:
        if self.emulator_uncertainty:
            return prediction.cov
        return np.zeros_like(prediction.cov)

    def log_likelihood(self, theta) -> np.ndarray:
        """Log likelihood for each row of ``theta`` (no prior check)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        prediction = self.predict(theta)
        if not self.emulator_uncertainty:
            return gaussian_loglike(self.data, prediction.mean, self.measurement_cov)
        total = self.measurement_cov + prediction.cov
        try:
            return gaussian_loglike(self.data, prediction.mean, total)
        except np.linalg.LinAlgError:
            for row, cov in zip(theta, total):
                try:
                    np.linalg.cholesky(cov)
                except np.linalg.LinAlgError:
                    raise PocketknifeError(
                        f"total covariance is not positive definite at theta = {row.tolist()}"
                    ) from None
            raise

    def log_posterior(self, theta) -> np.ndarray:
        """Unnormalized log posterior; the emulator is called only inside the prior support."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        log_prior = self.log_prior(theta)
        result = np.full(theta.shape[0], -np.inf)
        inside = np.isfinite(log_prior)
        if inside.any():
            result[inside] = log_prior[inside] + self.log_likelihood(theta[inside])
        return result
