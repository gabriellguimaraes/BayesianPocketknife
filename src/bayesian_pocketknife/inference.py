"""Direct emcee integration: sampling, native persistence and diagnostics.

The sampler sees only ``Problem.log_posterior`` and ``Problem.prior``.
Walkers start in a small ball around the best optimum found by multi-start
L-BFGS-B or, with ``initialization = "prior"``, from independent prior draws
(which strand walkers in posteriors with far-separated local optima).
Walkers in one ensemble are not independent chains, so no
Gelman-Rubin statistic is computed; diagnostics use the integrated
autocorrelation time, acceptance fractions and per-walker log-posterior levels,
with explicit heuristic thresholds.

A chain stored in an HDF5 file can be continued after an interruption: emcee saves the walker
positions, log posteriors and its random state after every step, so the continued chain is
identical to an uninterrupted one.  The file also records the sampling settings and the
walker-start summary (root attributes ``bpk_*``), which a continuation checks and reuses.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import emcee
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from . import _signals
from .errors import PocketknifeError, RunInterrupted
from .jsonio import json_text
from .likelihood import Problem

#: Heuristic thresholds for flagging insufficient runs (recorded in outputs).
DIAGNOSTIC_THRESHOLDS = {
    "min_steps_per_tau_after_discard": 50,
    "min_discard_per_tau": 3,
    # The moves have no step size to tune, and healthy chains range from 0.7 (stretch, near-Gaussian posterior of few
    # parameters) to 0.04 (either move, 30 parameters that the data hardly constrain), so only clearly pathological
    # values are flagged.  Whether the chain is long enough is judged by its autocorrelation time.
    "acceptance_range": [0.02, 0.9],
    "stuck_walker_relative_acceptance": 0.25,
    # A walker this many nats below the others at the same step (their median, or the best of them if the median lies
    # more than half as far below it) sits in another region (e.g. a local optimum the moves cannot leave); flagged
    # if it happens at any retained step.
    # The limit is the (1 - tail probability) quantile of chi2(n_parameter) / 2, the log-posterior drop
    # of a Gaussian posterior: 27.6 nats for 2 parameters, 35.4 for 7, 50 for 20.  Healthy chains in
    # paired closure studies (2-7 parameters, 280 mock analyses) reached at most 18 nats; the
    # stranded walkers there sat 51-310 nats below the ensemble.
    "stranded_walker_chi2_tail_probability": 1.0e-12,
    # An optimum behind a dip in the log posterior is reported as missed if at least this share of the samples
    # should lie near it (separate_optima), worth at least this many independent samples, but less than this fraction
    # of them do.
    "missed_optimum_min_expected_share": 0.01,
    "missed_optimum_min_expected_independent_samples": 10,
    "missed_optimum_max_share_over_expected": 1 / 3,
    # Fewer draws than this after thinning are reported, if the chain is worth more: 10 beyond each 95% limit.
    "min_draws_after_thinning": 400,
}

#: Optimized initialization: an optimizer run starts from a candidate that is better than its nearest neighbours, this
#: many or twice the number of parameters if that is more (topographical global optimization).  The best candidates
#: alone crowd around one mode: they found both modes of 328 random two-mode posteriors in 1 to 10 dimensions in 51 %
#: of the cases, 10 neighbours in 93 %; in 10 dimensions 20 neighbours were better than 10.
START_NEIGHBOURS = 10
#: Optimized initialization: the initial ball is tried at initial_scale / 2**i, i = 0..INITIAL_SCALE_HALVINGS, and only
#: if that fails (a posterior thousands of times narrower than the prior) up to MAX_INITIAL_SCALE_HALVINGS.
INITIAL_SCALE_HALVINGS = 6
MAX_INITIAL_SCALE_HALVINGS = 30
#: Optimized initialization: a dip of more than this many nats along the straight segment between the
#: best optimum and another optimum marks them as separate.  The walkers may still reach it another way:
#: separate_optima checks that after the sampling.
MODE_SEPARATION_BARRIER = 3.0
#: separate_optima: finite-difference step for the curvature (prior widths; halved until the log posterior changes by
#: less than 1 nat over it), points drawn around an optimum, how many of them are evaluated at a time, and the
#: effective number of them that ends it (the mean density is then good to about 10 %).  Points more than
#: REGION_LEVEL_MARGIN nats above the optimum belong to another, higher mode.  Optimizer runs that end closer than
#: SAME_OPTIMUM (prior widths, in every parameter), or without a dip between them, reached the same mode.  How many
#: samples a probability should have is measured around REFERENCE_SAMPLES samples, drawn at random.
CURVATURE_STEP = 1.0e-3
CURVATURE_HALVINGS = 40
REGION_TRIALS = 2**15
REGION_DRAWS = 512
REGION_EFFECTIVE_DRAWS = 100
REGION_LEVEL_MARGIN = 1.0
SAME_OPTIMUM = 1.0e-2
REFERENCE_SAMPLES = 16
#: Optimized initialization: the length unit of L-BFGS-B, in prior widths.  Its first step is the gradient itself, which
#: in units of a prior width leaps over other modes, to the other end of the prior.
OPTIMIZER_UNIT = 0.1
#: Central finite-difference step for the L-BFGS-B gradient, in search coordinates (see optimized_start).
FINITE_DIFFERENCE_STEP = 1.0e-6
#: Points per log-posterior call when scoring many candidates.
EVALUATION_CHUNK = 256
#: Continuing a chain: the log posterior recomputed at the last saved walker positions may differ from
#: the stored value by RESUME_TOLERANCE_ABSOLUTE + RESUME_TOLERANCE_RELATIVE x |stored value| (nats),
#: per walker.  Batched linear algebra rounds differently with the batch size (emcee evaluates
#: half-ensembles, the check the whole ensemble) and across CPUs: up to about 1e-9 relative was
#: measured.  A changed emulator, data or code changes it far more, and continuing would then mix two
#: posteriors in one chain; differences within the tolerance cannot matter for the posterior.
RESUME_TOLERANCE_ABSOLUTE = 1.0e-6
RESUME_TOLERANCE_RELATIVE = 1.0e-7
#: Root attributes of the chain file written by run_emcee (JSON strings).
CHAIN_ATTRIBUTES = {"sampling": "bpk_sampling", "initialization": "bpk_initialization", "resumes": "bpk_resumes"}


@dataclass(frozen=True)
class OptimizedStart:
    """Settings of the optimized initialization (mirrors ``inference.settings.optimization``)."""

    candidates: int = 4096
    starts: int = 16
    window: float = 20.0
    initial_scale: float = 0.02


def significant_digits(value: float, sd: float, least: int = 4) -> int:
    """How many significant digits of ``value`` to print: at least ``least``, and as many as show two digits of its
    ``sd``."""
    if not (np.isfinite(value) and np.isfinite(sd) and value != 0 and sd > 0):
        return least
    return min(15, max(least, math.floor(math.log10(abs(value))) - math.floor(math.log10(sd)) + 2))


class SamplerResult(ABC):
    """What every sampler returns: posterior draws of equal weight, how they were made and what the checks found.

    :func:`run_emcee` returns an :class:`EmceeResult`, which adds the walkers and steps.  Code that uses only what
    is defined here works with any sampler:

    * ``settings["sampler"]``: the sampler's name (its other settings depend on the sampler);
    * ``diagnostics["flags"]``: what the sampler's checks found, as text; empty if nothing;
    * ``diagnostics["effective_sample_size"]``: per parameter, how many independent draws the samples are worth.
    """

    parameter_names: tuple[str, ...]
    settings: dict[str, Any]
    diagnostics: dict[str, Any]
    log_prior: Callable[[np.ndarray], np.ndarray] | None

    @abstractmethod
    def flat_samples(self) -> np.ndarray:
        """The posterior draws ``(n_sample, ndim)``, all of the same weight."""

    @abstractmethod
    def flat_log_prob(self) -> np.ndarray:
        """The log posterior density (not normalized) of each draw, ``(n_sample,)``."""

    def samples_table(self) -> pd.DataFrame:
        """One row per draw: the parameters, ``log_prob`` (log posterior) and ``log_likelihood``."""
        samples, log_prob = self.flat_samples(), self.flat_log_prob()
        table = pd.DataFrame(samples, columns=list(self.parameter_names))
        table["log_prob"] = log_prob
        if self.log_prior is not None:
            table["log_likelihood"] = log_prob - self.log_prior(samples)
        return table

    def summary_table(self, truth: dict[str, float] | None = None) -> pd.DataFrame:
        """Mean, sd and quantiles of each parameter; with a ``truth``, where it lies among the draws."""
        if truth is not None and (missing := [name for name in self.parameter_names if name not in truth]):
            raise PocketknifeError(f"truth has no value for {missing}; it needs one for each of "
                                   f"{list(self.parameter_names)}")
        samples = self.flat_samples()
        quantiles = [0.025, 0.05, 0.16, 0.5, 0.84, 0.95, 0.975]
        rows = []
        for j, name in enumerate(self.parameter_names):
            x = samples[:, j]
            q = np.quantile(x, quantiles)
            row = {"parameter": name, "mean": x.mean(), "sd": x.std(ddof=1)}
            row.update({f"q{int(round(p * 1000)):03d}": v for p, v in zip(quantiles, q)})
            if truth is not None:
                t = truth[name]
                row["truth"] = t
                row["truth_percentile"] = float(np.mean(x < t))
                row["truth_in_68"] = bool(q[2] <= t <= q[4])
                row["truth_in_95"] = bool(q[0] <= t <= q[6])
            rows.append(row)
        return pd.DataFrame(rows)

    def save(self, directory: Path) -> None:
        """Write ``settings.json``, ``diagnostics.json`` and ``posterior_samples.csv`` (:meth:`samples_table`)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "settings.json").write_text(json_text(self.settings))
        (directory / "diagnostics.json").write_text(json_text(self.diagnostics))
        self.samples_table().to_csv(directory / "posterior_samples.csv", index=False)


@dataclass(eq=False)
class EmceeResult(SamplerResult):
    """emcee's whole chain.  The draws are its steps after ``discard``, every ``thin``-th, of all walkers."""

    parameter_names: tuple[str, ...]
    chain: np.ndarray  # (nsteps, nwalkers, ndim)
    log_prob: np.ndarray  # (nsteps, nwalkers)
    acceptance_fraction: np.ndarray  # (nwalkers,)
    settings: dict[str, Any]
    diagnostics: dict[str, Any]
    backend_path: Path | None = None
    log_prior: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)

    @property
    def discard(self) -> int:
        return self.settings["discard"]

    @property
    def thin(self) -> int:
        return self.settings["thin"]

    def flat_samples(self) -> np.ndarray:
        """The draws ``(n_sample, ndim)``, ordered step-major then walker (a copy)."""
        return self.chain[self.discard :: self.thin].reshape(-1, self.chain.shape[-1]).copy()

    def flat_log_prob(self) -> np.ndarray:
        """The log posterior density of each draw, in the order of :meth:`flat_samples` (a copy)."""
        return self.log_prob[self.discard :: self.thin].reshape(-1).copy()

    def samples_table(self) -> pd.DataFrame:
        """The table every sampler gives, after the ``step`` and ``walker`` of each draw."""
        table = super().samples_table()
        steps, nwalkers = np.arange(self.discard, self.chain.shape[0], self.thin), self.chain.shape[1]
        table.insert(0, "step", np.repeat(steps, nwalkers))
        table.insert(1, "walker", np.tile(np.arange(nwalkers), len(steps)))
        return table


def truth_credible_level(problem: Problem, result: SamplerResult, truth: np.ndarray) -> dict[str, Any]:
    """Joint closure statistic: the highest-posterior-density level at which the truth is reached.

    It is the fraction of posterior samples with a higher log posterior density than the truth;
    values near 1 mean the truth lies in the posterior's tails.  Marginal intervals alone can
    mislead for correlated parameters.
    """
    log_post_truth = float(problem.log_posterior(np.atleast_2d(truth))[0])
    level = float(np.mean(result.flat_log_prob() > log_post_truth))
    return {
        "truth": dict(zip(result.parameter_names, np.asarray(truth, dtype=float).tolist())),
        "log_posterior_at_truth": log_post_truth,
        "hpd_level_of_truth": level,
        "inside_95_hpd": bool(level <= 0.95),
        "method": "fraction of post-burn-in samples whose log posterior exceeds the log posterior at the truth",
        "note": "one closure point with one noise realization is a single check, not calibration",
    }


def _evaluate(log_posterior, points: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [np.asarray(log_posterior(points[i : i + EVALUATION_CHUNK]), dtype=float)
         for i in range(0, len(points), EVALUATION_CHUNK)]
    )


def optimized_start(
    problem: Problem, nwalkers: int, rng: np.random.Generator, settings: OptimizedStart | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Walker positions near the best posterior optimum, and a record of how they were found.

    1. ``candidates`` prior draws are scored by the log posterior.
    2. The best ``starts`` of those that are better than their nearest neighbours (START_NEIGHBOURS), so that they
       do not all sit in one mode, are refined by bounded L-BFGS-B, with batched central
       finite-difference gradients, in search coordinates: for a uniform prior the position as a
       fraction of the prior width; for normal and lognormal priors the standardized underlying
       normal, (theta - mean) / sd or (ln theta - ln median) / sigma (so a posterior in the prior's
       tail is not squeezed against a boundary).
    3. Walkers are drawn from a Gaussian ball (sd ``initial_scale`` prior widths, or
       ``initial_scale`` x sqrt(12) prior sds for normal and lognormal priors, halved when
       needed) around the best optimum and the optima connected to it (within ``window`` nats and
       with no log-posterior dip between them), and kept only within ``window`` nats of the best and inside the
       prior.  If too few are, those outside the prior are reflected at its bounds.

    Optima more than ``window`` nats below the best (such as emulator artifacts at the edge of
    the prior box) receive no walkers, and neither do optima inside the window but separated from the best by a
    dip.  These are recorded, and :func:`separate_optima` checks after the sampling whether the walkers reached them.
    The truth is never used.
    """
    settings = settings or OptimizedStart()
    prior, ndim = problem.prior, problem.ndim
    evaluations = 0
    # Search coordinates per parameter (Prior.from_search): fraction of the prior width for uniform
    # priors, the standardized underlying normal for normal and lognormal priors.
    low, high = prior.search_bounds()
    spread = prior.search_spread()

    def log_post(x: np.ndarray) -> np.ndarray:
        nonlocal evaluations
        x = np.atleast_2d(x)
        evaluations += len(x)
        return _evaluate(problem.log_posterior, prior.from_search(x))

    candidates = prior.unit_to_search(rng.uniform(size=(settings.candidates, ndim)))
    scores = log_post(candidates)
    finite = np.flatnonzero(np.isfinite(scores))
    if finite.size == 0:
        raise PocketknifeError("optimized initialization: no prior draw has a finite log posterior")
    ranked = finite[np.argsort(scores[finite])[::-1]]
    best_candidates = ranked[_peaks(candidates[ranked] / spread, settings.starts)]

    eye = np.diag(FINITE_DIFFERENCE_STEP * np.minimum(spread, 1.0))  # shorter if the limits are close together
    unit = OPTIMIZER_UNIT * spread

    def objective(scaled: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.clip(scaled * unit, low, high)
        up, down = np.clip(x + eye, low, high), np.clip(x - eye, low, high)
        values = log_post(np.vstack([x[None, :], up, down]))
        if not np.isfinite(values[0]):
            return 1.0e300, np.zeros(ndim)
        step = np.diag(up - down)
        gradient = (values[1 : ndim + 1] - values[ndim + 1 :]) / step
        gradient[~np.isfinite(gradient)] = 0.0
        return -float(values[0]), -gradient * unit

    optima = []
    bounds = [(a if np.isfinite(a) else None, b if np.isfinite(b) else None) for a, b in zip(low / unit, high / unit)]
    for index in best_candidates:
        result = minimize(objective, candidates[index] / unit, jac=True, method="L-BFGS-B", bounds=bounds)
        optima.append({"x": np.clip(result.x * unit, low, high), "log_posterior": -float(result.fun),
                       "converged": bool(result.success), "iterations": int(result.nit)})
    optima.sort(key=lambda o: -o["log_posterior"])
    best = optima[0]
    if not np.isfinite(best["log_posterior"]):
        raise PocketknifeError("optimized initialization: no optimizer run reached a finite log posterior")
    level = best["log_posterior"]

    along = np.linspace(0.0, 1.0, 11)[1:-1, None]
    for optimum in optima:
        optimum["relative_to_best"] = optimum["log_posterior"] - level
        optimum["within_window"] = bool(optimum["relative_to_best"] >= -settings.window)
        optimum["separated_from_best"] = None
        if optimum is best:
            optimum["separated_from_best"] = False
        elif optimum["within_window"]:
            segment = log_post(best["x"] + along * (optimum["x"] - best["x"]))
            dip = min(level, optimum["log_posterior"]) - float(np.min(segment))
            optimum["separated_from_best"] = bool(dip > MODE_SEPARATION_BARRIER)
    centers = np.array([o["x"] for o in optima if o["separated_from_best"] is False])

    n_trial = 40 * nwalkers
    positions = None
    # An optimum at the prior bounds of several parameters leaves few trials inside, however small the ball (1 in 2^6
    # for six bounds): if that fails, the trials outside are reflected at the bounds.
    halvings = range(INITIAL_SCALE_HALVINGS + 1), range(INITIAL_SCALE_HALVINGS + 1, MAX_INITIAL_SCALE_HALVINGS + 1)
    for reflect, halving in itertools.chain(*(itertools.product((False, True), steps) for steps in halvings)):
        scale = settings.initial_scale / 2**halving
        trial = centers[rng.integers(len(centers), size=n_trial)]
        trial = trial + rng.normal(0.0, scale, size=(n_trial, ndim)) * spread
        if reflect:
            trial = np.where(trial < low, 2 * low - trial, trial)
            trial = np.where(trial > high, 2 * high - trial, trial)
        trial = trial[np.all((trial > low) & (trial < high), axis=1)]
        if len(trial) == 0:
            continue
        keep = trial[log_post(trial) >= level - settings.window]
        if len(keep) >= nwalkers:
            positions = keep[:nwalkers]
            break
    if positions is None:
        raise PocketknifeError(
            f"optimized initialization: could not place {nwalkers} walkers within {settings.window:g} nats of the "
            f"best log posterior, even with an initial ball of {scale:.3g} x the prior width"
            " (sqrt(12) prior sds for normal and lognormal priors)"
        )

    names = list(problem.parameter_names)
    info = {
        "method": "optimized",
        "settings": asdict(settings),
        "finite_candidates": int(finite.size),
        "best_candidate_log_posterior": float(scores[best_candidates[0]]),
        "best_log_posterior": level,
        "optima": [
            {"log_posterior": o["log_posterior"], "relative_to_best": o["relative_to_best"],
             "within_window": o["within_window"], "separated_from_best": o["separated_from_best"],
             "converged": o["converged"], "iterations": o["iterations"],
             "position": dict(zip(names, prior.from_search(o["x"])[0].tolist()))}
            for o in optima
        ],
        "centers": int(len(centers)),
        "optima_far_below_window": int(sum(not o["within_window"] for o in optima)),
        "optima_separated_within_window": int(sum(bool(o["separated_from_best"]) for o in optima)),
        "initial_scale_used": float(scale),
        **({"reflected_at_prior_bounds": True} if reflect else {}),
        "log_posterior_evaluations": int(evaluations),
        "mode_separation_barrier": MODE_SEPARATION_BARRIER,
        "truth_used": False,
    }
    return prior.from_search(positions), info


def _peaks(points: np.ndarray, number: int) -> np.ndarray:
    """Indices of the first ``number`` of ``points`` (the best first) that are better than their nearest neighbours,
    START_NEIGHBOURS or 2 n_parameter of them; if there are not enough, also the best of the other points."""
    neighbours = min(max(START_NEIGHBOURS, 2 * points.shape[1]), len(points) - 1)
    tree = cKDTree(points)
    peaks: list[int] = []
    for start in range(0, len(points), EVALUATION_CHUNK):
        index = np.arange(start, min(start + EVALUATION_CHUNK, len(points)))
        nearest = tree.query(points[index], neighbours + 1)[1].reshape(len(index), -1)  # with the point itself
        peaks.extend(index[nearest.min(axis=1) >= index])
        if len(peaks) >= number:
            break
    others = np.setdiff1d(np.arange(len(points)), peaks)
    return np.concatenate([peaks[:number], others[: max(number - len(peaks), 0)]]).astype(int)


def _surroundings(problem: Problem, centre: np.ndarray, level: float,
                  rng: np.random.Generator) -> tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], float]:
    """The surroundings of a point (search coordinates over their spread) with log posterior ``level``: a function
    telling which samples lie in them, and the log of their posterior probability, up to a common constant.

    They are the ellipsoid that the local curvature of the log posterior gives, at a Mahalanobis distance up to
    sqrt(n_parameter), without what lies outside the prior or in a higher mode (REGION_LEVEL_MARGIN).  They hold about
    half of a Gaussian mode.  The probability is their volume times the mean density at uniform draws in them."""
    prior, ndim = problem.prior, problem.ndim
    spread = prior.search_spread()
    low, high = (bound / spread for bound in prior.search_bounds())

    def evaluate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta = prior.from_search(points * spread)
        log_post = _evaluate(problem.log_posterior, theta)
        return log_post, log_post + prior.search_log_jacobian(theta)  # the second: the density in these coordinates

    step = np.full(ndim, CURVATURE_STEP)
    for _ in range(CURVATURE_HALVINGS):
        middle = np.clip(centre, low + 1.01 * step, high - 1.01 * step)
        top, *beside = evaluate(np.vstack([middle[None], middle + np.diag(step), middle - np.diag(step)]))[0]
        up, down = np.reshape(beside, (2, ndim))
        wide = ~(np.maximum(np.abs(up - top), np.abs(down - top)) < 1.0)
        if not wide.any():
            break
        step = np.where(wide, step / 2, step)
    pairs = list(itertools.combinations(range(ndim), 2))
    crossed = [middle + a * np.diag(step)[i] + b * np.diag(step)[j] for i, j in pairs for a in (1, -1) for b in (1, -1)]
    # At a prior bound the density falls off as exp(-|gradient| x): the squared gradient stands in for the curvature.
    precision = np.diag(((up - down) / (2 * step)) ** 2 - (up - 2 * top + down) / step**2)
    if pairs:
        for (i, j), (pp, pm, mp, mm) in zip(pairs, evaluate(np.array(crossed))[0].reshape(-1, 4)):
            precision[i, j] = precision[j, i] = -(pp - pm - mp + mm) / (4 * step[i] * step[j])
    eigenvalues, axes = np.linalg.eigh(np.nan_to_num(precision, nan=0.0, posinf=0.0, neginf=0.0))
    scale = np.sqrt(np.maximum(eigenvalues, 12.0))  # a standard deviation is at most the prior's

    ball = rng.standard_normal((REGION_TRIALS, ndim))
    radius = np.sqrt(ndim) * rng.uniform(size=(REGION_TRIALS, 1)) ** (1 / ndim)
    ball *= radius / np.linalg.norm(ball, axis=1, keepdims=True)
    trials = centre + (ball / scale) @ axes.T
    inside = np.all((trials > low) & (trials < high), axis=1)
    log_mass, log_density = -np.inf, np.empty(0)
    for start in range(0, int(inside.sum()), REGION_DRAWS):
        log_post, density = evaluate(trials[inside][start : start + REGION_DRAWS])
        log_density = np.append(log_density, np.where(log_post <= level + REGION_LEVEL_MARGIN, density, -np.inf))
        total = logsumexp(log_density)
        log_mass = float(total - np.log(len(log_density)) + np.log(np.mean(inside)) - np.log(scale).sum())
        if np.isfinite(total) and 2 * total - logsumexp(2 * log_density) > np.log(REGION_EFFECTIVE_DRAWS):
            break

    def contain(points: np.ndarray, log_post: np.ndarray) -> np.ndarray:
        distance = np.sum(((points - centre) @ axes * scale) ** 2, axis=1)
        return (distance <= ndim) & (log_post <= level + REGION_LEVEL_MARGIN)

    return contain, log_mass


def _modes(problem: Problem, optima: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """``optima`` (the best first) grouped by mode: those that no dip of the log posterior separates, as along a
    parameter that the data leave free, where every optimizer run ends at another place."""
    prior, spread = problem.prior, problem.prior.search_spread()
    along = np.linspace(0.0, 1.0, 11)[1:-1, None]

    def joined(a: dict[str, Any], b: dict[str, Any]) -> bool:
        segment = _evaluate(problem.log_posterior, prior.from_search((a["x"] + along * (b["x"] - a["x"])) * spread))
        return min(a["log_posterior"], b["log_posterior"]) - float(np.min(segment)) <= MODE_SEPARATION_BARRIER

    modes: list[list[dict[str, Any]]] = []
    for optimum in optima:
        position = [optimum["position"][name] for name in problem.parameter_names]
        optimum = {**optimum, "x": prior.to_search(position)[0] / spread}
        if any(np.max(np.abs(optimum["x"] - other["x"])) < SAME_OPTIMUM for mode in modes for other in mode):
            continue  # several optimizer runs reached it
        same = [mode for mode in modes if any(joined(optimum, other) for other in mode)]
        rest = [mode for mode in modes if not any(mode is other for other in same)]
        modes = [*rest, sum(same, []) + [optimum]]
    return modes


def separate_optima(problem: Problem, info: dict[str, Any], chain: np.ndarray,
                    log_prob: np.ndarray) -> list[dict[str, Any]] | None:
    """The modes that a dip separates from the best optimum in ``info`` (of :func:`optimized_start`), each with the
    share of the samples that lie near its optimum (``share_of_samples``) and the share that should
    (``expected_share_of_samples``).  None if that cannot be computed.

    A dip on the straight line between two optima need not stop the walkers, and an optimum that is narrow or far
    down need not matter.  So the samples near each optimum are counted and compared with the posterior probability
    there (:func:`_surroundings`); the samples per probability are those around samples drawn at random, so from where
    most of the samples lie.  Nothing is assumed about the shape of the modes: both numbers are of the same region.
    Of a mode that several optimizer runs reached at different places, the place with the most probability counts."""
    separate = [optimum for optimum in info["optima"] if optimum["separated_from_best"]]
    if not separate:
        return []
    rng = np.random.default_rng(0)  # its own random numbers: one chain, one result
    log_prob = log_prob.ravel()
    spread = problem.prior.search_spread()
    points = problem.prior.to_search(chain.reshape(-1, problem.ndim)) / spread

    def near(centre: np.ndarray, level: float) -> tuple[float, float]:
        contain, log_mass = _surroundings(problem, centre, level, rng)
        return float(np.mean(contain(points, log_prob))), log_mass

    shares, log_masses = np.transpose([near(points[i], float(log_prob[i]))
                                       for i in rng.integers(len(points), size=REFERENCE_SAMPLES)])
    if not np.isfinite(logsumexp(log_masses)):
        return None
    log_rate = np.log(np.sum(shares)) - logsumexp(log_masses)
    found = []
    for mode in _modes(problem, separate):
        regions = [near(optimum["x"], optimum["log_posterior"]) for optimum in mode]
        optimum, (share, log_mass) = max(zip(mode, regions), key=lambda pair: pair[1][1])
        found.append({"position": optimum["position"], "relative_to_best": optimum["relative_to_best"],
                      "share_of_samples": share,
                      "expected_share_of_samples": float(np.exp(min(log_rate + log_mass, 700.0)))})
    # So far relative to the samples there are; those that are missing would add to them.
    total = 1.0 + sum(max(o["expected_share_of_samples"] - o["share_of_samples"], 0.0) for o in found)
    return [{**o, "expected_share_of_samples": o["expected_share_of_samples"] / total} for o in found]


def stranded_walker_limit(ndim: int) -> float:
    """Log-posterior gap (nats) below the other walkers at the same step that marks a stranded walker."""
    tail = DIAGNOSTIC_THRESHOLDS["stranded_walker_chi2_tail_probability"]
    return float(0.5 * stats.chi2.isf(tail, ndim))


def emcee_diagnostics(
    chain: np.ndarray,
    log_prob: np.ndarray,
    acceptance: np.ndarray,
    discard: int,
    initialization: dict[str, Any] | None = None,
    thin: int = 1,
) -> dict[str, Any]:
    post = chain[discard:]
    n_post, nwalkers, ndim = post.shape
    with np.errstate(invalid="ignore", divide="ignore"):  # a frozen walker gives NaN; flagged below
        tau = emcee.autocorr.integrated_time(post, quiet=True, tol=0)
    tau_max = float(np.max(tau))
    thresholds = DIAGNOSTIC_THRESHOLDS
    flags = []
    if not np.all(np.isfinite(tau)):
        # NaN comparisons are False, so without this check a NaN tau would silently pass the tests below.
        flags.append(
            "the autocorrelation time could not be estimated (non-finite for "
            f"parameter index(es) {np.flatnonzero(~np.isfinite(tau)).tolist()}), "
            "e.g. because a walker never moved; the chain cannot be assessed"
        )
    if n_post < thresholds["min_steps_per_tau_after_discard"] * tau_max:
        flags.append(
            f"only {n_post} post-burn-in steps = {n_post / tau_max:.1f} autocorrelation times "
            f"(< {thresholds['min_steps_per_tau_after_discard']}); tau and posterior estimates are unreliable"
        )
    if discard < thresholds["min_discard_per_tau"] * tau_max:
        flags.append(
            f"discard = {discard} is {discard / tau_max:.1f} autocorrelation times "
            f"(< {thresholds['min_discard_per_tau']}); burn-in may be insufficient"
        )
    mean_acceptance = float(acceptance.mean())
    low, high = thresholds["acceptance_range"]
    if not low <= mean_acceptance <= high:
        flags.append(f"mean acceptance fraction {mean_acceptance:.3f} outside [{low}, {high}]")
    median = float(np.median(acceptance))
    stuck = np.flatnonzero(acceptance < thresholds["stuck_walker_relative_acceptance"] * median)
    if stuck.size:
        flags.append(f"walker(s) {stuck.tolist()} have acceptance below "
                     f"{thresholds['stuck_walker_relative_acceptance']} x the median (stuck walkers)")
    # Gap of each walker below the ensemble at the same step: a walker that is ever this far
    # below sits in a region of negligible posterior mass (another local optimum, or unfinished
    # burn-in), even if it escapes later and its median looks normal.  The ensemble's level is its
    # median, or its best walker if so many walkers are stranded that the median is too.
    post_log_prob = log_prob[discard:]
    limit = stranded_walker_limit(ndim)
    middle, top = np.median(post_log_prob, axis=1, keepdims=True), post_log_prob.max(axis=1, keepdims=True)
    gap = np.where(top - middle > limit / 2, top, middle) - post_log_prob
    fraction_below = np.mean(gap > limit, axis=0)
    stranded = np.flatnonzero(fraction_below > 0)
    if stranded.size:
        flags.append(
            f"walker(s) {stranded.tolist()} were stranded: more than {limit:g} nats below the other walkers at the "
            f"same step for up to {fraction_below.max():.1%} of the post-burn-in steps (largest gap "
            f"{gap.max():.1f}); they sat in another region, typically a local optimum, so the posterior samples "
            "are not valid (consider " + ("a longer burn-in, or more optimization.candidates and starts"
                                          if (initialization or {}).get("method") == "optimized" else
                                          "initialization: optimized, or a longer burn-in") + ")"
        )
    separate = (initialization or {}).get("separate_optima", [])
    if separate is None:
        flags.append("the optimizer found separate modes, but whether the walkers missed one could not be computed: the "
                     "log posterior is not finite around them")
    for optimum in separate or []:
        share, expected = optimum["share_of_samples"], optimum["expected_share_of_samples"]
        if (expected >= thresholds["missed_optimum_min_expected_share"]
                and expected * nwalkers * n_post
                >= thresholds["missed_optimum_min_expected_independent_samples"] * tau_max
                and share < thresholds["missed_optimum_max_share_over_expected"] * expected):
            place = ", ".join(f"{name} = {value:.{significant_digits(value, sd)}g}" for (name, value), sd in
                              zip(optimum["position"].items(), post.reshape(-1, ndim).std(axis=0)))
            flags.append(
                f"the walkers missed a mode of the posterior: about {expected:.1%} of the probability lies near the "
                f"optimum at {place}, but only {share:.1%} of the samples do; the posterior samples are not valid "
                "(emcee does not weight separated modes reliably: sample each mode with its own prior range)"
            )
    # Thinning keeps fewer independent draws than the chain holds if ``thin`` is longer than the autocorrelation time.
    kept = nwalkers * len(post[::thin])
    effective = nwalkers * n_post / tau
    if kept < thresholds["min_draws_after_thinning"] and kept < 0.5 * np.min(effective):
        flags.append(f"thin = {thin} keeps only {kept} draws of a chain worth about {np.min(effective):.0f} independent "
                     "ones: the tables and figures are made from these; use a smaller thin")
    return {
        "n_steps_after_discard": int(n_post),
        "autocorrelation_time": tau.tolist(),
        "autocorrelation_time_max": tau_max,
        "effective_sample_size": np.minimum(effective, kept).tolist(),
        "acceptance_fraction": {
            "mean": mean_acceptance,
            "min": float(acceptance.min()),
            "max": float(acceptance.max()),
            "median": median,
        },
        "walker_log_posterior_gap": {
            "limit": limit,
            "max": float(gap.max()),
            "stranded_walkers": stranded.tolist(),
            "fraction_of_steps_stranded": {int(w): float(fraction_below[w]) for w in stranded},
        },
        "initialization": initialization or {"method": "prior"},
        "thresholds": copy.deepcopy(thresholds),
        "flags": flags,
        "note": "walkers of one ensemble are not independent chains; no Gelman-Rubin statistic is computed",
    }


#: Offered proposals.  emcee's DESnookerMove is deliberately absent: in emcee 3.1.6 it scales the
#: snooker step by sqrt(|x - z|) and its acceptance factor does not match, and on a test
#: posterior it gave sd 0.67x the truth.
MOVES = {
    "stretch": ("StretchMove (a = 2)", lambda: emcee.moves.StretchMove()),
    "de": ("DEMove (gamma0 = 2.38 / sqrt(2 ndim), sigma = 1e-5)", lambda: emcee.moves.DEMove()),
}


def minimum_walkers(ndim: int, move_types: Sequence[str]) -> int:
    """Smallest ensemble for the moves: 2 ndim for the stretch move; 2 (ndim + 1) with DE, whose
    difference vectors of the other half-ensemble must span all ndim directions."""
    return 2 * (ndim + 1) if "de" in move_types else 2 * ndim


def build_moves(moves: Sequence[tuple[str, float]] | None) -> tuple[list, list[dict[str, Any]]]:
    """emcee move mixture and its description; the default is differential evolution alone."""
    moves = list(moves) if moves is not None else [("de", 1.0)]
    if not moves:
        raise PocketknifeError("moves must not be empty")
    types = [t for t, _ in moves]
    unknown = [t for t in types if t not in MOVES]
    if unknown:
        raise PocketknifeError(f"unknown move type(s) {unknown}; use {sorted(MOVES)}")
    if len(set(types)) != len(types):
        raise PocketknifeError(f"each move type may appear once; got {types}")
    weights = np.array([float(w) for _, w in moves])
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise PocketknifeError("move weights must be finite and positive")
    probabilities = weights / weights.max()  # first, as the sum of very large ones overflows
    probabilities /= probabilities.sum()
    built = [(MOVES[t][1](), float(p)) for t, p in zip(types, probabilities)]
    info = [{"type": t, "probability": float(p), "emcee": MOVES[t][0]} for t, p in zip(types, probabilities)]
    return built, info


class _ChainFile(emcee.backends.HDFBackend):
    """emcee's HDF5 backend; a stop request never interrupts the writing of a step."""

    stop: _signals.StopRequest | None = None

    def save_step(self, state, accepted):
        stop = self.stop
        if stop is None:
            return super().save_step(state, accepted)
        stop.saving = True
        try:
            super().save_step(state, accepted)
        finally:
            stop.saving = False
        if stop.pending is not None:
            raise RunInterrupted(f"{stop.pending} received twice: sampling stopped after step {self.iteration}, "
                                 "which is saved in the chain file")


def _advance(sampler: emcee.EnsembleSampler, state: emcee.State, steps: int, progress: bool,
             interruptible: bool, resumed: bool) -> None:
    """Run ``steps`` emcee steps; with ``interruptible``, SIGINT/SIGTERM stop after the current step."""
    if steps <= 0:
        return
    chain_file = sampler.backend if isinstance(sampler.backend, _ChainFile) else None
    _signals.check()
    with _signals.deferred(interruptible) as stop:
        # A continued chain skips emcee's initial-state check, as an uninterrupted chain never repeats it.
        steps_iter = sampler.sample(state, iterations=steps, progress=progress, skip_initial_state_check=resumed)
        if chain_file is not None:
            chain_file.stop = stop
        try:
            for _ in steps_iter:
                if stop.signal_name is not None:
                    break
        finally:
            steps_iter.close()
            if chain_file is not None:
                chain_file.stop = None
    if stop.signal_name is not None:
        raise RunInterrupted(f"{stop.signal_name} received: sampling stopped after step {sampler.iteration}, " + (
            "which is saved in the chain file" if chain_file is not None else "and nothing is saved (no backend_path)"))


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_chain_attributes(path: Path, **values: Any) -> None:
    with h5py.File(path, "a") as handle:
        for key, value in values.items():
            handle.attrs[CHAIN_ATTRIBUTES[key]] = json.dumps(value, default=_json_default)


def _create_chain_file(path: Path, nwalkers: int, ndim: int, **attributes: Any) -> _ChainFile:
    """A new chain file with its records, created under a temporary name and then renamed, so that
    ``path`` never exists without them (whenever the process is stopped)."""
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        _ChainFile(str(partial)).reset(nwalkers, ndim)
        _write_chain_attributes(partial, **attributes)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)
    return _ChainFile(str(path))


def _log_posterior_change(recomputed: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """|recomputed - stored| per walker; equal values, including equal infinities, count as unchanged."""
    with np.errstate(invalid="ignore"):
        return np.where(recomputed == stored, 0.0, np.abs(recomputed - stored))


def read_chain_file(path: str | Path) -> dict[str, Any]:
    """Saved steps, shape and BayesianPocketknife records of a chain file written by :func:`run_emcee`."""
    path = Path(path)
    try:
        backend = emcee.backends.HDFBackend(str(path), read_only=True)
        with h5py.File(path, "r") as handle:
            attributes = {key: json.loads(handle.attrs[name]) for key, name in CHAIN_ATTRIBUTES.items()
                          if name in handle.attrs}
        initialized = backend.initialized
        steps = int(backend.iteration) if initialized else 0
        shape = tuple(int(n) for n in backend.shape) if initialized else None
        if steps:
            backend.get_last_sample()  # after a full disk the file opens, but its last steps cannot be read
    except (OSError, KeyError) as error:
        raise PocketknifeError(f"cannot read the chain file {path} ({error}); it may have been damaged when the "
                               "run was stopped. Deleting it makes `bpk resume` sample the chain again from its "
                               "start") from error
    if "sampling" not in attributes:
        raise PocketknifeError(f"{path} has no BayesianPocketknife sampling record (attribute "
                               f"{CHAIN_ATTRIBUTES['sampling']}); it was not written by this version of run_emcee")
    return {"steps": steps, "shape": shape, **attributes}


def _sampling_record(problem: Problem, nwalkers: int, move_info: list[dict[str, Any]], initialization: str,
                     optimization: OptimizedStart | None, init_seed: int | None,
                     sampler_seed: int | None) -> dict[str, Any]:
    """Everything that determines the chain apart from its length; a continuation must match it.

    Plain JSON values (numpy integers such as seeds become ints), as stored in the chain file.
    """
    record = {
        "nwalkers": nwalkers,
        "parameter_names": [str(name) for name in problem.parameter_names],
        "moves": [[m["type"], m["probability"]] for m in move_info],
        "initialization": initialization,
        "optimization": asdict(optimization) if optimization is not None else None,
        "init_seed": init_seed,
        "sampler_seed": sampler_seed,
    }
    return json.loads(json.dumps(record, default=_json_default))


def _continuation(problem: Problem, path: Path, sampling: dict[str, Any], nsteps: int) -> dict[str, Any] | None:
    """Check that the chain in ``path`` can be continued to ``nsteps``; None if it holds no step yet."""
    saved = read_chain_file(path)
    shape = (sampling["nwalkers"], problem.ndim)
    if saved["shape"] is not None and saved["shape"] != shape:
        raise PocketknifeError(f"{path} holds {saved['shape']} (walkers, parameters), but the run has {shape}")
    changed = sorted(key for key in sampling if saved["sampling"].get(key) != sampling[key])
    if changed:
        details = "; ".join(f"{key}: {saved['sampling'].get(key)!r} in the file, {sampling[key]!r} now"
                            for key in changed)
        raise PocketknifeError(f"{path} was sampled with different settings ({details}); it cannot be continued")
    if saved["steps"] > nsteps:
        raise PocketknifeError(f"{path} already holds {saved['steps']} steps, more than nsteps = {nsteps}")
    if saved["steps"] == 0:
        return None
    last = emcee.backends.HDFBackend(str(path), read_only=True).get_last_sample()
    stored = np.asarray(last.log_prob, dtype=float)
    change = _log_posterior_change(np.asarray(problem.log_posterior(last.coords), dtype=float), stored)
    size = np.abs(np.where(np.isfinite(stored), stored, 0.0))
    allowed = RESUME_TOLERANCE_ABSOLUTE + RESUME_TOLERANCE_RELATIVE * size
    if not np.all(change <= allowed):  # also catches NaN
        raise PocketknifeError(
            f"the log posterior at the last saved walker positions of {path} differs from the stored values by up "
            f"to {np.max(change):.3g} nats (tolerance {RESUME_TOLERANCE_ABSOLUTE:g} + {RESUME_TOLERANCE_RELATIVE:g} x "
            "|log posterior|): the emulator, the data or the code changed since the chain was sampled, so it cannot "
            "be continued"
        )
    return {**saved, "log_posterior_max_abs_difference": float(np.max(change))}


def check_continuation(
    problem: Problem,
    backend_path: str | Path,
    nwalkers: int,
    nsteps: int,
    init_seed: int | None = None,
    sampler_seed: int | None = None,
    initialization: str = "optimized",
    optimization: OptimizedStart | None = None,
    moves: Sequence[tuple[str, float]] | None = None,
    **_: Any,
) -> dict[str, Any] | None:
    """The check ``run_emcee(..., resume=True)`` makes before continuing the chain in ``backend_path``.

    Raises PocketknifeError if the chain cannot be continued with these arguments (settings,
    shape, length, or a changed log posterior at the last saved walker positions); returns None
    if the file holds no step yet (the chain would start afresh), else what the file records.
    Other ``run_emcee`` arguments are accepted and ignored.
    """
    _, move_info = build_moves(moves)
    if initialization == "optimized":
        optimization = optimization or OptimizedStart()
    sampling = _sampling_record(problem, nwalkers, move_info, initialization, optimization, init_seed, sampler_seed)
    return _continuation(problem, Path(backend_path), sampling, nsteps)


def run_emcee(
    problem: Problem,
    nwalkers: int,
    nsteps: int,
    discard: int,
    thin: int = 1,
    init_seed: int | None = None,
    sampler_seed: int | None = None,
    backend_path: str | Path | None = None,
    progress: bool = False,
    initialization: str = "optimized",
    optimization: OptimizedStart | None = None,
    moves: Sequence[tuple[str, float]] | None = None,
    resume: bool = False,
    interruptible: bool = False,
) -> EmceeResult:
    """Sample ``problem.log_posterior`` with emcee.

    ``moves`` is a proposal mixture of ``(type, weight)`` pairs with type ``"de"`` (differential
    evolution) or ``"stretch"`` (emcee's stretch move); each step uses one move chosen with
    probability proportional to its weight, drawn from the sampler's random state.  The default is
    differential evolution alone.

    Walkers start near the best posterior optimum (``initialization="optimized"``, see
    :func:`optimized_start`) or from independent prior draws (``"prior"``); either way the starting
    positions come from ``init_seed``.  The sampler's own random state is set from
    ``sampler_seed``.  With ``backend_path`` the chain is stored in emcee's native HDF5 format
    (a new file is required, unless ``resume``).

    ``resume=True`` continues the chain in ``backend_path`` from its last saved step up to
    ``nsteps``; the result is identical to an uninterrupted run.  The sampling settings must
    match those in the file, and the log posterior recomputed at the last saved walker positions
    must match the stored values (:data:`RESUME_TOLERANCE_ABSOLUTE`, :data:`RESUME_TOLERANCE_RELATIVE`).  A missing file, or one
    with no saved step, starts the chain afresh.  ``interruptible=True`` (main thread only) makes
    SIGINT and SIGTERM stop the sampling at the end of the current step and raise
    :class:`~bayesian_pocketknife.errors.RunInterrupted`; a second signal stops at once.
    """
    ndim = problem.ndim
    for name, value in (("nwalkers", nwalkers), ("nsteps", nsteps), ("discard", discard), ("thin", thin)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise PocketknifeError(f"{name} = {value!r} must be a whole number (an int)")
    emcee_moves, move_info = build_moves(moves)
    needed = minimum_walkers(ndim, [m["type"] for m in move_info])
    if nwalkers < needed:
        rule = "2 x (n_parameter + 1) with DE moves" if needed > 2 * ndim else "2 x n_parameter"
        raise PocketknifeError(f"nwalkers = {nwalkers} must be at least {rule} = {needed}")
    if not 0 <= discard < nsteps:
        raise PocketknifeError("discard must satisfy 0 <= discard < nsteps")
    if not 1 <= thin <= nsteps - discard:
        raise PocketknifeError(f"thin = {thin} must be between 1 and the {nsteps - discard} steps after discard")
    if initialization not in ("prior", "optimized"):
        raise PocketknifeError(f"initialization must be 'prior' or 'optimized', not {initialization!r}")
    if initialization == "prior" and optimization is not None:
        raise PocketknifeError("optimization settings are only used with initialization='optimized'")
    if resume and backend_path is None:
        raise PocketknifeError("resume=True needs the chain file (backend_path)")
    optimization = (optimization or OptimizedStart()) if initialization == "optimized" else None
    sampling = _sampling_record(problem, nwalkers, move_info, initialization, optimization, init_seed, sampler_seed)
    saved = None
    if backend_path is not None:
        backend_path = Path(backend_path)
        if backend_path.exists():
            if not resume:
                raise PocketknifeError(f"refusing to overwrite existing chain file {backend_path}")
            saved = _continuation(problem, backend_path, sampling, nsteps)
            if saved is None:  # stopped before the first step was saved: start afresh
                backend_path.unlink()

    resumes: list[dict[str, Any]] = []
    if saved is None:
        init_rng = np.random.default_rng(init_seed)
        if initialization == "optimized":
            initial, init_info = optimized_start(problem, nwalkers, init_rng, optimization)
        else:
            initial, init_info = problem.prior.sample(init_rng, nwalkers), None
        backend = None
        if backend_path is not None:
            backend = _create_chain_file(backend_path, nwalkers, ndim, sampling=sampling, initialization=init_info,
                                         resumes=resumes)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, problem.log_posterior, vectorize=True, backend=backend,
                                        moves=emcee_moves)
        state = emcee.State(initial, random_state=np.random.RandomState(sampler_seed).get_state())
        _advance(sampler, state, nsteps, progress, interruptible, resumed=False)
    else:
        init_info, resumes = saved.get("initialization"), list(saved.get("resumes", []))
        backend = _ChainFile(str(backend_path))
        last = backend.get_last_sample()
        if saved["steps"] < nsteps:
            resumes.append({"from_step": saved["steps"], "to_step": nsteps,
                            "log_posterior_max_abs_difference": saved["log_posterior_max_abs_difference"]})
            _write_chain_attributes(backend_path, resumes=resumes)
        sampler = emcee.EnsembleSampler(nwalkers, ndim, problem.log_posterior, vectorize=True, backend=backend,
                                        moves=emcee_moves)
        _advance(sampler, last, nsteps - saved["steps"], progress, interruptible, resumed=True)

    chain = sampler.get_chain()
    log_prob = sampler.get_log_prob()
    acceptance = np.asarray(sampler.acceptance_fraction)
    settings = {
        "sampler": "emcee",
        "emcee_version": emcee.__version__,
        "moves": move_info,
        "vectorize": True,
        "nwalkers": sampling["nwalkers"],
        "nsteps": nsteps,
        "discard": discard,
        "thin": thin,
        "initialization": initialization,
        "optimization": sampling["optimization"],
        "init_seed": sampling["init_seed"],
        "sampler_seed": sampling["sampler_seed"],
        "parameter_names": sampling["parameter_names"],
        "backend": str(backend_path) if backend_path is not None else None,
    }
    settings = json.loads(json.dumps(settings, default=_json_default))  # plain values for settings.json
    if init_info:
        separate = separate_optima(problem, init_info, chain[discard:], log_prob[discard:])
        init_info = {**init_info, "separate_optima": separate}
    diagnostics = emcee_diagnostics(chain, log_prob, acceptance, discard, init_info, thin)
    diagnostics["resumes"] = resumes
    return EmceeResult(
        parameter_names=problem.parameter_names,
        chain=chain,
        log_prob=log_prob,
        acceptance_fraction=acceptance,
        settings=settings,
        diagnostics=diagnostics,
        backend_path=backend_path,
        log_prior=problem.prior.log_prob,
    )
