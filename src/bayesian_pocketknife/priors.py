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

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy import stats

#: Unit-cube margin for the prior transform of unbounded priors (F^-1(0) = -inf).
UNIT_EPS = 1e-12


@dataclass(frozen=True)
class Distribution:
    """A one-dimensional prior: ``kind`` with ``params``, truncated to [lower, upper]."""

    kind: str  # "uniform" | "normal" | "lognormal"
    params: dict[str, float] = field(default_factory=dict, compare=True, hash=False)
    lower: float = -np.inf
    upper: float = np.inf

    def __post_init__(self) -> None:
        if self.kind not in ("uniform", "normal", "lognormal"):
            raise ValueError(f"unknown prior distribution {self.kind!r}")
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
        if not self._mass > 0:
            raise ValueError(f"the prior has no probability mass between {self.lower} and {self.upper}")

    @classmethod
    def uniform(cls, lower: float, upper: float) -> Distribution:
        return cls("uniform", {}, float(lower), float(upper))

    # -- base distribution and truncation -----------------------------------------

    @cached_property
    def _base(self):
        if self.kind == "uniform":
            return stats.uniform(self.lower, self.upper - self.lower)
        if self.kind == "normal":
            return stats.norm(self.params["mean"], self.params["sd"])
        return stats.lognorm(self.params["sigma"], scale=self.params["median"])

    @cached_property
    def _cdf_lower(self) -> float:
        return float(self._base.cdf(self.lower)) if np.isfinite(self.lower) else 0.0

    @cached_property
    def _cdf_upper(self) -> float:
        return float(self._base.cdf(self.upper)) if np.isfinite(self.upper) else 1.0

    @cached_property
    def _mass(self) -> float:
        return self._cdf_upper - self._cdf_lower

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
        with np.errstate(divide="ignore"):
            value = self._base.logpdf(x) - np.log(self._mass)
        return np.where(inside, value, -np.inf)

    def cdf(self, x) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        if self.kind == "uniform":
            return (x - self.lower) / (self.upper - self.lower)
        return np.clip((self._base.cdf(x) - self._cdf_lower) / self._mass, 0.0, 1.0)

    def ppf(self, u) -> np.ndarray:
        """Inverse CDF; ``u`` in [0, 1] maps into [lower, upper] (u kept off 0 and 1 for unbounded priors)."""
        u = np.asarray(u, dtype=float)
        if self.kind == "uniform":
            return np.clip(self.lower + u * (self.upper - self.lower), self.lower, self.upper)
        x = self._base.ppf(self._cdf_lower + np.clip(u, UNIT_EPS, 1.0 - UNIT_EPS) * self._mass)
        return np.clip(x, self.lower, self.upper)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.ppf(rng.uniform(size=n))

    @property
    def positive(self) -> bool:
        """Whether every value of the support is > 0 (needed by scale parameters)."""
        return self.lower > 0 or self.kind == "lognormal"

    @cached_property
    def _moments(self) -> tuple[float, float]:
        if self.kind == "uniform":
            return 0.5 * (self.lower + self.upper), (self.upper - self.lower) / np.sqrt(12.0)
        if not self.truncated:
            mean, var = self._base.stats("mv")
            return float(mean), float(np.sqrt(var))
        if self.kind == "normal":
            mu, sd = self.params["mean"], self.params["sd"]
            mean, var = stats.truncnorm((self.lower - mu) / sd, (self.upper - mu) / sd, mu, sd).stats("mv")
            return float(mean), float(np.sqrt(var))
        lo, hi = max(self.lower, 0.0), self.upper
        mean = float(self._base.expect(lb=lo, ub=hi, conditional=True))
        second = float(self._base.expect(lambda x: x**2, lb=lo, ub=hi, conditional=True))
        return mean, float(np.sqrt(max(second - mean**2, 0.0)))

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

    def in_support(self, theta) -> np.ndarray:
        theta = np.atleast_2d(theta)
        return np.all((theta >= self.lower) & (theta <= self.upper), axis=1)

    def log_prob(self, theta) -> np.ndarray:
        """Normalized log density, ``-inf`` outside the support; shape ``(n_point,)``."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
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
