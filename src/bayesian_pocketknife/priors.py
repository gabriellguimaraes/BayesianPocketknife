"""Prior distributions: independent one-dimensional priors, optionally truncated.

Each parameter's prior is one of

- ``uniform`` on [minimum, maximum];
- ``normal`` with ``mean`` and ``sd``;
- ``lognormal`` with ``median`` and ``sigma``, the standard deviation of ln(value).

The normal and lognormal priors are truncated to [minimum, maximum] when those are given (and
renormalized).  Emulated parameters always need both, so the emulator is never asked to
extrapolate far from its design.

Every distribution is handled through its truncated cumulative distribution function F and its
inverse.  The prior transform (unit cube -> parameters, used for sampling, for the optimized
walker start and for Sobol sampling) is theta_j = F_j^-1(u_j), the affine map lower + u * width
for uniform priors (computed exactly so, which keeps uniform-prior results unchanged).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import special, stats

from .errors import PocketknifeError

#: The parameters of each kind of prior.
PRIOR_PARAMETERS = {"uniform": (), "normal": ("mean", "sd"), "lognormal": ("median", "sigma")}

#: Unit-cube margin for the prior transform of unbounded priors (F^-1(0) = -inf).
UNIT_EPS = 1e-12


def _log_gauss_mass(a: float, b: float) -> float:
    """log(Phi(b) - Phi(a)) for a < b, accurate in both tails."""
    if b <= 0:
        return float(special.log_ndtr(b) + np.log1p(-np.exp(special.log_ndtr(a) - special.log_ndtr(b))))
    if a >= 0:
        return _log_gauss_mass(-b, -a)
    return float(np.log1p(-special.ndtr(a) - special.ndtr(-b)))


@dataclass(frozen=True)
class Distribution:
    """A one-dimensional prior: ``kind`` with ``params``, truncated to [lower, upper]."""

    kind: str  # "uniform" | "normal" | "lognormal"
    params: dict[str, float] = field(default_factory=dict, compare=True, hash=False)
    lower: float = -np.inf
    upper: float = np.inf

    def __post_init__(self) -> None:
        if self.kind not in PRIOR_PARAMETERS:
            raise ValueError(f"unknown prior distribution {self.kind!r}")
        # A copy: the caller may go on to use the dict for another prior.
        object.__setattr__(self, "params", dict(self.params))
        if set(self.params) != set(PRIOR_PARAMETERS[self.kind]):
            raise ValueError(f"a {self.kind} prior has the parameters {list(PRIOR_PARAMETERS[self.kind])}, not "
                             f"{sorted(self.params)}; its bounds are the arguments lower and upper")
        if self.kind == "lognormal" and self.lower == -np.inf:
            object.__setattr__(self, "lower", 0.0)
        if not self.lower < self.upper:
            raise ValueError(f"prior minimum ({self.lower}) must be below maximum ({self.upper})")
        if self.kind == "uniform" and not (np.isfinite(self.lower) and np.isfinite(self.upper)):
            raise ValueError("a uniform prior needs a finite minimum and maximum")
        if self.kind == "normal" and not self.params.get("sd", 0) > 0:
            raise ValueError("a normal prior needs sd > 0")
        if self.kind == "lognormal":
            if not self.params.get("median", 0) > 0 or not self.params.get("sigma", 0) > 0:
                raise ValueError("a lognormal prior needs median > 0 and sigma > 0")
            if self.lower < 0:
                raise ValueError("a lognormal prior lives on positive values: minimum must be >= 0")
        if not self._usable:
            raise ValueError(f"the prior has no probability mass between {self.lower} and {self.upper} that "
                             "can be computed: the interval lies too far in the tail, or is so narrow that a uniform "
                             "prior is the same")

    @classmethod
    def uniform(cls, lower: float, upper: float) -> Distribution:
        return cls("uniform", {}, float(lower), float(upper))

    # -- the truncated normal behind both normal and lognormal priors ---------------
    #
    # A normal prior is a truncated normal in x; a lognormal prior is a truncated normal in
    # y = ln x (median -> exp(loc), sigma -> scale).  scipy's truncnorm computes far-tail
    # truncations accurately, where differences of two CDF values close to 1 would not.

    @cached_property
    def _normal(self):
        if self.kind == "normal":
            loc, scale, lo, hi = self.params["mean"], self.params["sd"], self.lower, self.upper
        else:
            loc, scale = np.log(self.params["median"]), self.params["sigma"]
            lo = np.log(self.lower) if self.lower > 0 else -np.inf
            hi = np.log(self.upper) if np.isfinite(self.upper) else np.inf
        return stats.truncnorm((lo - loc) / scale, (hi - loc) / scale, loc=loc, scale=scale)

    @cached_property
    def _normal_moments(self) -> tuple[float, float]:
        """Mean and sd of the truncated normal.  Where the limits are close together compared with the sd (an almost
        flat prior), by quadrature: scipy's variance there is the difference of nearly equal numbers."""
        a, b = self.search_bounds
        if b - a < 0.01 and min(abs(a), abs(b)) < 500:
            x, w = np.polynomial.legendre.leggauss(16)
            t = 0.5 * (b - a) * (1 + x)
            p = w * np.exp(-t * (a + 0.5 * t))
            p /= p.sum()
            mean = p @ t
            return float(self._loc + self._scale * (a + mean)), float(self._scale * np.sqrt(p @ (t - mean) ** 2))
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            mean, var = self._normal.stats("mv")
            return float(mean), float(np.sqrt(var))

    def _to_normal(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "normal":
            return x
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(x)

    def _from_normal(self, y: np.ndarray) -> np.ndarray:
        return y if self.kind == "normal" else np.exp(y)

    @cached_property
    def _usable(self) -> bool:
        if self.kind == "uniform":
            return True
        mean, sd = self._moments
        a, b = self.search_bounds
        resolved = b - a > 1e-12 * max(1.0, abs(a) if np.isfinite(a) else 0.0, abs(b) if np.isfinite(b) else 0.0)
        return bool(np.isfinite(mean) and np.isfinite(sd) and sd > 0 and resolved)

    @property
    def truncated(self) -> bool:
        """Whether [lower, upper] cuts the distribution's natural support (lognormal: [0, inf))."""
        natural_lower = 0.0 if self.kind == "lognormal" else -np.inf
        return self.kind != "uniform" and (self.lower > natural_lower or np.isfinite(self.upper))

    # -- density, CDF and its inverse ---------------------------------------------

    def logpdf(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        inside = (x >= self.lower) & (x <= self.upper)
        if self.kind == "uniform":
            return np.where(inside, -np.log(self.upper - self.lower), -np.inf)
        y = self._to_normal(np.where(inside, x, 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            value = self._normal.logpdf(y) - (0.0 if self.kind == "normal" else y)
        return np.where(inside & np.isfinite(value), value, -np.inf)

    def cdf(self, x) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        if self.kind == "uniform":
            return (x - self.lower) / (self.upper - self.lower)
        return np.clip(self._normal.cdf(self._to_normal(x)), 0.0, 1.0)

    def ppf(self, u) -> np.ndarray:
        """Inverse CDF; ``u`` in [0, 1] maps into [lower, upper] (u kept off 0 and 1 for unbounded priors)."""
        u = np.asarray(u, dtype=float)
        if self.kind == "uniform":
            return np.clip(self.lower + u * (self.upper - self.lower), self.lower, self.upper)
        x = self._from_normal(self._normal.ppf(np.clip(u, UNIT_EPS, 1.0 - UNIT_EPS)))
        return np.clip(x, self.lower, self.upper)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.ppf(rng.uniform(size=n))

    # -- coordinates for the optimized walker start ------------------------------
    #
    # Uniform: the position as a fraction of the prior width, in [0, 1].  Normal and lognormal:
    # the standardized underlying normal, (theta - mean) / sd or (ln theta - ln median) / sigma,
    # bounded by the truncation.  Unlike prior quantiles, these do not squeeze a posterior in the
    # prior's tail into a sliver near 0 or 1.

    @property
    def search_bounds(self) -> tuple[float, float]:
        if self.kind == "uniform":
            return 0.0, 1.0
        return float(self._normal.a), float(self._normal.b)

    @property
    def search_spread(self) -> float:
        """Search-coordinate length of one prior width (uniform) or of sqrt(12) sds of the truncated
        underlying normal (normal, lognormal): sqrt(12) without truncation, about the truncated width
        when the truncation is narrow, so the walker ball scales like the uniform case."""
        if self.kind == "uniform":
            return 1.0
        sd = self._normal_moments[1] / self._scale
        return float(np.sqrt(12.0) * sd) if np.isfinite(sd) and sd > 0 else float(np.sqrt(12.0))

    def unit_to_search(self, u) -> np.ndarray:
        """Search coordinates of the prior quantiles ``u`` (identity for uniform priors)."""
        u = np.asarray(u, dtype=float)
        if self.kind == "uniform":
            return u
        return (self._normal.ppf(np.clip(u, UNIT_EPS, 1.0 - UNIT_EPS)) - self._loc) / self._scale

    def to_search(self, theta) -> np.ndarray:
        """Inverse of :meth:`from_search`."""
        theta = np.asarray(theta, dtype=float)
        if self.kind == "uniform":
            return (theta - self.lower) / (self.upper - self.lower)
        return (self._to_normal(theta) - self._loc) / self._scale

    def from_search(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.kind == "uniform":
            return np.clip(self.lower + x * (self.upper - self.lower), self.lower, self.upper)
        with np.errstate(over="ignore"):
            return np.clip(self._from_normal(self._loc + self._scale * x), self.lower, self.upper)

    @property
    def _loc(self) -> float:
        return float(self.params["mean"]) if self.kind == "normal" else float(np.log(self.params["median"]))

    @property
    def _scale(self) -> float:
        return float(self.params["sd"]) if self.kind == "normal" else float(self.params["sigma"])

    @property
    def positive(self) -> bool:
        """Whether every value of the support is > 0 (needed by scale parameters)."""
        return self.lower > 0 or self.kind == "lognormal"

    @cached_property
    def _moments(self) -> tuple[float, float]:
        if self.kind == "uniform":
            return 0.5 * (self.lower + self.upper), (self.upper - self.lower) / np.sqrt(12.0)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            if self.kind == "normal":
                return self._normal_moments
            if not self.truncated:
                mu, sigma = np.log(self.params["median"]), self.params["sigma"]
                mean = np.exp(mu + sigma**2 / 2)
                return float(mean), float(mean * np.sqrt(np.expm1(sigma**2)))
            # E[x^k] = E[exp(k y)] for y ~ N(mu, sigma^2) truncated to standardized [a, b]:
            # exp(k mu + k^2 sigma^2 / 2) [Phi(b - k sigma) - Phi(a - k sigma)] / [Phi(b) - Phi(a)]
            mu, sigma = np.log(self.params["median"]), self.params["sigma"]
            a, b = float(self._normal.a), float(self._normal.b)
            log_mass = _log_gauss_mass(a, b)

            def log_moment(k: int) -> float:
                return k * mu + 0.5 * (k * sigma) ** 2 + _log_gauss_mass(a - k * sigma, b - k * sigma) - log_mass

            mean = float(np.exp(log_moment(1)))
            var = mean**2 * np.expm1(log_moment(2) - 2 * log_moment(1))
            return mean, float(np.sqrt(max(var, 0.0)))

    @property
    def mean(self) -> float:
        return self._moments[0]

    @property
    def sd(self) -> float:
        return self._moments[1]

    # -- description ---------------------------------------------------------------

    def describe(self) -> str:
        def bound(v):
            return f"{v:g}"

        if self.kind == "uniform":
            return f"uniform [{bound(self.lower)}, {bound(self.upper)}]"
        if self.kind == "normal":
            text = f"normal(mean {self.params['mean']:g}, sd {self.params['sd']:g})"
        else:
            text = f"lognormal(median {self.params['median']:g}, sigma {self.params['sigma']:g})"
        if self.truncated:
            text += f" truncated to [{bound(self.lower)}, {bound(self.upper)}]"
        return text


class Prior:
    """Independent priors on the parameters (in order)."""

    def __init__(self, names: Sequence[str], distributions: Sequence[Distribution]) -> None:
        self.names = tuple(names)
        self.distributions = tuple(distributions)
        if len(self.distributions) != len(self.names):
            raise ValueError("one prior distribution per parameter is needed")
        self.lower = np.array([d.lower for d in self.distributions])
        self.upper = np.array([d.upper for d in self.distributions])

    @classmethod
    def from_parameters(cls, parameters) -> Prior:
        return cls([p.name for p in parameters], [p.prior for p in parameters])

    @property
    def ndim(self) -> int:
        return len(self.names)

    @property
    def is_uniform(self) -> bool:
        return all(d.kind == "uniform" for d in self.distributions)

    @property
    def sd(self) -> np.ndarray:
        return np.array([d.sd for d in self.distributions])

    def as_points(self, theta) -> np.ndarray:
        """``theta`` as an array (n_point, n_parameter).  Of a table, the columns with the parameters' names are used."""
        if isinstance(theta, pd.DataFrame):
            missing = [n for n in self.names if n not in theta.columns]
            if missing:
                raise PocketknifeError(f"the points lack parameter column(s) {missing}")
            theta = theta[list(self.names)]
        points = np.atleast_2d(np.asarray(theta, dtype=float))
        if points.ndim != 2 or points.shape[1] != self.ndim:
            raise PocketknifeError(f"the points must have shape (n_point, {self.ndim}) in order {list(self.names)}; got "
                                   f"{np.shape(theta)}")
        return points

    def in_support(self, theta) -> np.ndarray:
        theta = self.as_points(theta)
        return np.all((theta >= self.lower) & (theta <= self.upper), axis=1)

    def log_prob(self, theta) -> np.ndarray:
        """Normalized log density, ``-inf`` outside the support; shape ``(n_point,)``."""
        theta = self.as_points(theta)
        if self.is_uniform:
            density = -float(np.sum(np.log(self.upper - self.lower)))
            return np.where(self.in_support(theta), density, -np.inf)
        total = np.zeros(theta.shape[0])
        for j, d in enumerate(self.distributions):
            total = total + d.logpdf(theta[:, j])
        return total

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.prior_transform(rng.uniform(size=(n, self.ndim)))

    def describe(self) -> dict[str, str]:
        return {name: d.describe() for name, d in zip(self.names, self.distributions)}

    def prior_transform(self, unit) -> np.ndarray:
        """Map the unit cube to the parameters: theta_j = F_j^-1(u_j)."""
        unit = np.atleast_2d(np.asarray(unit, dtype=float))
        return np.column_stack([d.ppf(unit[:, j]) for j, d in enumerate(self.distributions)])

    def search_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        bounds = np.array([d.search_bounds for d in self.distributions])
        return bounds[:, 0], bounds[:, 1]

    def search_spread(self) -> np.ndarray:
        return np.array([d.search_spread for d in self.distributions])

    def unit_to_search(self, unit) -> np.ndarray:
        unit = np.atleast_2d(np.asarray(unit, dtype=float))
        return np.column_stack([d.unit_to_search(unit[:, j]) for j, d in enumerate(self.distributions)])

    def to_search(self, theta) -> np.ndarray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        return np.column_stack([d.to_search(theta[:, j]) for j, d in enumerate(self.distributions)])

    def search_log_jacobian(self, theta) -> np.ndarray:
        """ln |d theta / d x| of the search coordinates x, up to a constant: added to a log density of theta, it
        gives that of x (they differ for lognormal priors only)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        logs = [np.log(theta[:, j]) for j, d in enumerate(self.distributions) if d.kind == "lognormal"]
        return np.sum(logs, axis=0) if logs else np.zeros(len(theta))

    def from_search(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.column_stack([d.from_search(x[:, j]) for j, d in enumerate(self.distributions)])

    def to_unit(self, theta) -> np.ndarray:
        """Inverse of :meth:`prior_transform`: u_j = F_j(theta_j)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        return np.column_stack([d.cdf(theta[:, j]) for j, d in enumerate(self.distributions)])


class UniformPrior(Prior):
    """Independent uniform priors on finite intervals."""

    def __init__(self, names: Sequence[str], lower, upper) -> None:
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if lower.shape != (len(names),) or upper.shape != lower.shape:
            raise ValueError("prior bounds must have one entry per parameter")
        if not np.all(upper > lower):
            raise ValueError("prior upper bounds must exceed lower bounds")
        super().__init__(names, [Distribution.uniform(a, b) for a, b in zip(lower, upper)])

    @classmethod
    def from_parameters(cls, parameters) -> UniformPrior:
        if any(p.prior.kind != "uniform" for p in parameters):
            raise ValueError("UniformPrior needs uniform priors; use Prior.from_parameters")
        return cls([p.name for p in parameters], [p.lower for p in parameters], [p.upper for p in parameters])

    @property
    def log_density(self) -> float:
        return -float(np.sum(np.log(self.upper - self.lower)))


__all__ = ["Distribution", "Prior", "UniformPrior"]
