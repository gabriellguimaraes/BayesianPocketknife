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

The likelihood is evaluated with a Cholesky factorization (no explicit inverse; the
log-determinant is kept).  The sum of covariances assumes independent measurement and
emulator errors.  No regularization is added: a failed factorization is an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Protocol

import numpy as np

from .data import check_covariance
from .emulator import Prediction
from .errors import PocketknifeError
from .priors import Prior, UniformPrior  # noqa: F401  (UniformPrior re-exported)

LOG_2PI = float(np.log(2.0 * np.pi))


class Emulator(Protocol):
    """Anything with ``predict(points) -> Prediction`` can serve as the model."""

    def predict(self, points) -> Prediction: ...


def gaussian_loglike(data: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Batched multivariate normal log density of ``data`` given ``mean`` (n, m) and ``cov`` (n, m, m), symmetric."""
    mean = np.atleast_2d(mean)
    cov = np.asarray(cov)
    if cov.ndim == 2:
        cov = np.broadcast_to(cov, (mean.shape[0], *cov.shape))
    residual = data - mean
    chol = np.linalg.cholesky(cov)
    # In units of each observable's sd: the solver picks its pivots by size, whatever the observables' units are.
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    white = np.linalg.solve(chol / sd[..., None], (residual / sd)[..., None])[..., 0]
    log_det = 2.0 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    return -0.5 * ((white**2).sum(axis=-1) + log_det + residual.shape[-1] * LOG_2PI)


class Problem:
    """Prior + emulator-based Gaussian likelihood, with batched evaluation.

    ``emulator_uncertainty=False`` drops the whole emulator covariance (GP and
    PCA truncation terms) and treats the emulator mean as exact.

    ``emulator_inflation`` multiplies the emulator covariance (likelihood.emulator_inflation);
    it must be 1 when the emulator uncertainty is off.

    ``scale_powers`` maps the names of *scale parameters* to their power per
    observable.  Scale parameters are sampled like the others but not passed to
    the emulator; they multiply observable l of the prediction by
    ``value ** power[l]``.  All other prior parameters are the emulator inputs, in
    prior order.

    A fitted emulator must have been trained on these parameters, in this order.
    ``observable_ids`` names the observables of ``data``, which are then compared with
    the emulator's too: without it, only their number is.
    """

    def __init__(
        self,
        prior: Prior,
        emulator: Emulator,
        data: np.ndarray,
        measurement_cov: np.ndarray,
        emulator_uncertainty: bool = True,
        observable_ids: Sequence[str] | None = None,
        scale_powers: Mapping[str, np.ndarray] | None = None,
        emulator_inflation: float = 1.0,
    ) -> None:
        self.prior = prior
        self.emulator = emulator
        # Copies: the caller may go on to change the arrays.
        self.data = np.array(data, dtype=float)
        if self.data.ndim != 1 or not np.all(np.isfinite(self.data)):
            raise PocketknifeError("data must hold one finite value per observable")
        names = observable_ids if observable_ids is not None else [str(i) for i in range(len(self.data))]
        if len(names) != len(self.data):
            raise PocketknifeError(f"data has {len(self.data)} values for {len(names)} observable_ids")
        self.measurement_cov = check_covariance(np.array(measurement_cov, dtype=float), names, "measurement_cov")[0]
        self.emulator_uncertainty = emulator_uncertainty
        self.emulator_inflation = float(emulator_inflation)
        if not (np.isfinite(self.emulator_inflation) and self.emulator_inflation > 0):
            raise ValueError("emulator_inflation must be a positive finite number")
        if not emulator_uncertainty and self.emulator_inflation != 1.0:
            raise ValueError("emulator_inflation needs the emulator uncertainty in the likelihood")
        m = self.data.shape[0]
        scale_powers = dict(scale_powers or {})
        unknown = [name for name in scale_powers if name not in prior.names]
        if unknown:
            raise ValueError(f"scale parameters {unknown} are not prior parameters")
        self.scale_index = np.array([j for j, n in enumerate(prior.names) if n in scale_powers], dtype=int)
        self.emulated_index = np.array([j for j, n in enumerate(prior.names) if n not in scale_powers], dtype=int)
        if self.emulated_index.size == 0:
            raise ValueError("at least one parameter must be an emulator input")
        if not all(prior.distributions[j].positive for j in self.scale_index):
            raise ValueError("scale parameters need a positive prior support")
        self.scale_powers = np.zeros((self.scale_index.size, m))
        for row, j in enumerate(self.scale_index):
            power = np.asarray(scale_powers[prior.names[j]], dtype=float)
            if power.shape != (m,) or not np.all(np.isfinite(power)):
                raise ValueError(f"scale powers of {prior.names[j]!r} must be {m} finite values")
            self.scale_powers[row] = power
        check = getattr(emulator, "check_compatible", None)
        if check is not None:
            check(self.emulated_names, emulator.observable_ids if observable_ids is None else observable_ids)
        self._measurement_chol = np.linalg.cholesky(self.measurement_cov)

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
        theta = self.prior.as_points(theta)
        if self.scale_index.size == 0:
            return np.ones((theta.shape[0], self.data.shape[0]))
        return np.exp(np.log(theta[:, self.scale_index]) @ self.scale_powers)

    def predict(self, theta) -> Prediction:
        """Model prediction at full parameter points: emulator output times the scale factors.

        The covariance is the emulator covariance (zero with ``emulator_uncertainty=False``) times
        ``emulator_inflation``, scaled by the same factors.
        """
        theta = self.prior.as_points(theta)
        prediction = self.emulator.predict(theta[:, self.emulated_index])
        if np.shape(prediction.mean) != (len(theta), len(self.data)):
            raise PocketknifeError(f"the emulator predicts an array of shape {np.shape(prediction.mean)} for {len(theta)} "
                                   f"points, but there are {len(self.data)} measured values: it must be (points, "
                                   "observables), with the observables of data in the same order")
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
            return prediction.cov if self.emulator_inflation == 1.0 else self.emulator_inflation * prediction.cov
        return np.zeros_like(prediction.cov)

    def log_likelihood(self, theta) -> np.ndarray:
        """Log likelihood for each row of ``theta`` (no prior check)."""
        theta = self.prior.as_points(theta)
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
        theta = self.prior.as_points(theta)
        log_prior = self.log_prior(theta)
        result = np.full(theta.shape[0], -np.inf)
        inside = np.isfinite(log_prior)
        if inside.any():
            result[inside] = log_prior[inside] + self.log_likelihood(theta[inside])
        return result
