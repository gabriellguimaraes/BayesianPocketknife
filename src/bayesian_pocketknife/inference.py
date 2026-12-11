"""Direct emcee integration: sampling, native persistence and diagnostics.

The sampler sees only ``Problem.log_posterior`` and ``Problem.prior``.
Walkers start either from independent prior draws or, with ``initialization
= "optimized"``, in a small ball around the best optimum found by multi-start
L-BFGS-B (for posteriors with far-separated local optima, where prior draws
strand walkers).  Walkers in one ensemble are not independent chains, so no
Gelman-Rubin statistic is computed; diagnostics use the integrated
autocorrelation time, acceptance fractions and per-walker log-posterior levels,
with explicit heuristic thresholds.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import emcee
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from .errors import PocketknifeError
from .likelihood import Problem

#: Heuristic thresholds for flagging insufficient runs (recorded in outputs).
DIAGNOSTIC_THRESHOLDS = {
    "min_steps_per_tau_after_discard": 50,
    "min_discard_per_tau": 3,
    # The stretch move has no step size to tune; low-dimensional near-Gaussian posteriors
    # routinely give 0.6-0.7, so only clearly pathological values are flagged.
    "acceptance_range": [0.1, 0.9],
    "stuck_walker_relative_acceptance": 0.25,
    # A walker this many nats below the ensemble median at the same step sits in another region
    # (e.g. a local optimum the stretch move cannot leave); flagged if it happens at any retained step.
    # The limit is the (1 - tail probability) quantile of chi2(n_parameter) / 2, the log-posterior drop
    # of a Gaussian posterior: 27.6 nats for 2 parameters, 35.4 for 7, 50 for 20.  Healthy chains in
    # paired closure studies (2-7 parameters, 280 mock analyses) reached at most 18 nats; the
    # stranded walkers there sat 51-310 nats below the ensemble.
    "stranded_walker_chi2_tail_probability": 1.0e-12,
}

#: Optimized initialization: the initial ball is tried at initial_scale / 2**i, i = 0..INITIAL_SCALE_HALVINGS.
INITIAL_SCALE_HALVINGS = 6
#: Optimized initialization: a dip of more than this many nats along the straight segment between the
#: best optimum and another optimum marks them as separate modes.
MODE_SEPARATION_BARRIER = 3.0
#: Central finite-difference step for the L-BFGS-B gradient, in search coordinates (see optimized_start).
FINITE_DIFFERENCE_STEP = 1.0e-6
#: Points per log-posterior call when scoring many candidates.
EVALUATION_CHUNK = 256


@dataclass(frozen=True)
class OptimizedStart:
    """Settings of the optimized initialization (mirrors ``inference.settings.optimization``)."""

    candidates: int = 4096
    starts: int = 16
    window: float = 20.0
    initial_scale: float = 0.02


@dataclass(eq=False)
class EmceeResult:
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
        """Post-burn-in samples ``(n_sample, ndim)``, ordered step-major then walker."""
        return self.chain[self.discard :: self.thin].reshape(-1, self.chain.shape[-1])

    def samples_table(self) -> pd.DataFrame:
        kept = self.chain[self.discard :: self.thin]
        n_kept, nwalkers, _ = kept.shape
        steps = np.arange(self.discard, self.chain.shape[0], self.thin)
        table = pd.DataFrame(kept.reshape(-1, kept.shape[-1]), columns=list(self.parameter_names))
        table.insert(0, "step", np.repeat(steps, nwalkers))
        table.insert(1, "walker", np.tile(np.arange(nwalkers), n_kept))
        log_prob = self.log_prob[self.discard :: self.thin].reshape(-1)
        table["log_prob"] = log_prob
        if self.log_prior is not None:
            table["log_likelihood"] = log_prob - self.log_prior(kept.reshape(-1, kept.shape[-1]))
        return table

    def summary_table(self, truth: dict[str, float] | None = None) -> pd.DataFrame:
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
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "settings.json").write_text(json.dumps(self.settings, indent=2) + "\n")
        (directory / "diagnostics.json").write_text(json.dumps(self.diagnostics, indent=2) + "\n")
        self.samples_table().to_csv(directory / "posterior_samples.csv", index=False)


def truth_credible_level(problem: Problem, result: EmceeResult, truth: np.ndarray) -> dict[str, Any]:
    """Joint closure statistic: the highest-posterior-density level at which the truth is reached.

    It is the fraction of posterior samples with a higher log posterior density than the truth;
    values near 1 mean the truth lies in the posterior's tails.  Marginal intervals alone can
    mislead for correlated parameters.
    """
    log_post_truth = float(problem.log_posterior(np.atleast_2d(truth))[0])
    log_prob = result.log_prob[result.discard :: result.thin].ravel()
    level = float(np.mean(log_prob > log_post_truth))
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
    2. The best ``starts`` of them are refined by bounded L-BFGS-B, with batched central
       finite-difference gradients, in search coordinates: for a uniform prior the position as a
       fraction of the prior width; for normal and lognormal priors the standardized underlying
       normal, (theta - mean) / sd or (ln theta - ln median) / sigma (so a posterior in the prior's
       tail is not squeezed against a boundary).
    3. Walkers are drawn from a Gaussian ball (sd ``initial_scale`` prior widths, or
       ``initial_scale`` x sqrt(12) prior sds for normal and lognormal priors, halved when
       needed) around the best optimum and the optima connected to it (within ``window`` nats and
       with no log-posterior dip between them), and kept only within ``window`` nats of the best.

    Optima more than ``window`` nats below the best (such as emulator artifacts at the edge of
    the prior box) receive no walkers.  Optima inside the window but separated from the best by a
    dip are recorded and reported: emcee cannot weight separated modes reliably.  The truth is
    never used.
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
    best_candidates = finite[np.argsort(scores[finite])[::-1][: settings.starts]]

    eye = np.eye(ndim) * FINITE_DIFFERENCE_STEP

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        up, down = np.clip(x + eye, low, high), np.clip(x - eye, low, high)
        values = log_post(np.vstack([x[None, :], up, down]))
        if not np.isfinite(values[0]):
            return 1.0e300, np.zeros(ndim)
        step = np.diag(up - down)
        gradient = (values[1 : ndim + 1] - values[ndim + 1 :]) / step
        gradient[~np.isfinite(gradient)] = 0.0
        return -float(values[0]), -gradient

    optima = []
    for index in best_candidates:
        bounds = [(a if np.isfinite(a) else None, b if np.isfinite(b) else None) for a, b in zip(low, high)]
        result = minimize(objective, candidates[index], jac=True, method="L-BFGS-B", bounds=bounds)
        optima.append({"x": np.clip(result.x, low, high), "log_posterior": -float(result.fun),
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
    for halving in range(INITIAL_SCALE_HALVINGS + 1):
        scale = settings.initial_scale / 2**halving
        trial = centers[rng.integers(len(centers), size=n_trial)] + rng.normal(0.0, scale, size=(n_trial, ndim)) * spread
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
        "log_posterior_evaluations": int(evaluations),
        "mode_separation_barrier": MODE_SEPARATION_BARRIER,
        "truth_used": False,
    }
    return prior.from_search(positions), info


def stranded_walker_limit(ndim: int) -> float:
    """Log-posterior gap (nats) below the per-step ensemble median that marks a stranded walker."""
    tail = DIAGNOSTIC_THRESHOLDS["stranded_walker_chi2_tail_probability"]
    return float(0.5 * stats.chi2.isf(tail, ndim))


def emcee_diagnostics(
    chain: np.ndarray,
    log_prob: np.ndarray,
    acceptance: np.ndarray,
    discard: int,
    initialization: dict[str, Any] | None = None,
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
    # Gap of each walker below the ensemble median at the same step: a walker that is ever this far
    # below sits in a region of negligible posterior mass (another local optimum, or unfinished
    # burn-in), even if it escapes later and its median looks normal.
    post_log_prob = log_prob[discard:]
    gap = np.median(post_log_prob, axis=1, keepdims=True) - post_log_prob
    limit = stranded_walker_limit(ndim)
    fraction_below = np.mean(gap > limit, axis=0)
    stranded = np.flatnonzero(fraction_below > 0)
    if stranded.size:
        flags.append(
            f"walker(s) {stranded.tolist()} were stranded: more than {limit:g} nats below the ensemble median at the "
            f"same step for up to {fraction_below.max():.1%} of the post-burn-in steps (largest gap "
            f"{gap.max():.1f}); they sat in another region, typically a local optimum, so the posterior samples "
            "are not valid (consider initialization: optimized, or a longer burn-in)"
        )
    if initialization and initialization.get("optima_separated_within_window"):
        flags.append(
            f"optimized initialization found {initialization['optima_separated_within_window']} optimum/optima within "
            f"{initialization['settings']['window']:g} nats of the best but separated from it by a log-posterior dip: "
            "the posterior may have several modes; walkers started only around the best one, and emcee does not "
            "weight separated modes reliably"
        )
    return {
        "n_steps_after_discard": int(n_post),
        "autocorrelation_time": tau.tolist(),
        "autocorrelation_time_max": tau_max,
        "effective_sample_size": (nwalkers * n_post / tau).tolist(),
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
        "thresholds": thresholds,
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


def minimum_walkers(ndim: int, move_types: Sequence[str] = ("stretch",)) -> int:
    """Smallest ensemble for the moves: 2 ndim for the stretch move; 2 (ndim + 1) with DE, whose
    difference vectors of the other half-ensemble must span all ndim directions."""
    return 2 * (ndim + 1) if "de" in move_types else 2 * ndim

def build_moves(moves: Sequence[tuple[str, float]] | None) -> tuple[list, list[dict[str, Any]]]:
    """emcee move mixture and its description; the default is the stretch move alone."""
    moves = list(moves) if moves is not None else [("stretch", 1.0)]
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
    probabilities = weights / weights.sum()
    built = [(MOVES[t][1](), float(p)) for t, p in zip(types, probabilities)]
    info = [{"type": t, "probability": float(p), "emcee": MOVES[t][0]} for t, p in zip(types, probabilities)]
    return built, info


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
    initialization: str = "prior",
    optimization: OptimizedStart | None = None,
    moves: Sequence[tuple[str, float]] | None = None,
) -> EmceeResult:
    """Sample ``problem.log_posterior`` with emcee.

    ``moves`` is a proposal mixture of ``(type, weight)`` pairs with type ``"stretch"``,
    ``"de"`` (differential evolution) or ``"de_snooker"``; each step uses one move chosen
    with probability proportional to its weight, drawn from the sampler's random state.
    The default is emcee's stretch move alone.

    Walkers start from independent prior draws (``initialization="prior"``) or near the best
    posterior optimum (``"optimized"``, see :func:`optimized_start`); either way the starting
    positions come from ``init_seed``.  The sampler's own random state is set from
    ``sampler_seed``.  With ``backend_path`` the chain is stored in emcee's native HDF5 format
    (a new file is required).
    """
    ndim = problem.ndim
    emcee_moves, move_info = build_moves(moves)
    needed = minimum_walkers(ndim, [m["type"] for m in move_info])
    if nwalkers < needed:
        rule = "2 x (n_parameter + 1) with DE moves" if needed > 2 * ndim else "2 x n_parameter"
        raise PocketknifeError(f"nwalkers = {nwalkers} must be at least {rule} = {needed}")
    if not 0 <= discard < nsteps:
        raise PocketknifeError("discard must satisfy 0 <= discard < nsteps")
    if initialization not in ("prior", "optimized"):
        raise PocketknifeError(f"initialization must be 'prior' or 'optimized', not {initialization!r}")
    if initialization == "prior" and optimization is not None:
        raise PocketknifeError("optimization settings are only used with initialization='optimized'")
    optimization = (optimization or OptimizedStart()) if initialization == "optimized" else None
    backend = None
    if backend_path is not None:
        backend_path = Path(backend_path)
        if backend_path.exists():
            raise PocketknifeError(f"refusing to overwrite existing chain file {backend_path}")
    init_rng = np.random.default_rng(init_seed)
    if initialization == "optimized":
        initial, init_info = optimized_start(problem, nwalkers, init_rng, optimization)
    else:
        initial, init_info = problem.prior.sample(init_rng, nwalkers), None
    if backend_path is not None:
        backend = emcee.backends.HDFBackend(str(backend_path))
        backend.reset(nwalkers, ndim)
    sampler = emcee.EnsembleSampler(nwalkers, ndim, problem.log_posterior, vectorize=True, backend=backend,
                                    moves=emcee_moves)
    state = emcee.State(initial, random_state=np.random.RandomState(sampler_seed).get_state())
    sampler.run_mcmc(state, nsteps, progress=progress)

    chain = sampler.get_chain()
    log_prob = sampler.get_log_prob()
    acceptance = np.asarray(sampler.acceptance_fraction)
    settings = {
        "sampler": "emcee",
        "emcee_version": emcee.__version__,
        "moves": move_info,
        "vectorize": True,
        "nwalkers": nwalkers,
        "nsteps": nsteps,
        "discard": discard,
        "thin": thin,
        "initialization": initialization,
        "optimization": asdict(optimization) if optimization is not None else None,
        "init_seed": init_seed,
        "sampler_seed": sampler_seed,
        "parameter_names": list(problem.parameter_names),
        "backend": str(backend_path) if backend_path is not None else None,
    }
    return EmceeResult(
        parameter_names=problem.parameter_names,
        chain=chain,
        log_prob=log_prob,
        acceptance_fraction=acceptance,
        settings=settings,
        diagnostics=emcee_diagnostics(chain, log_prob, acceptance, discard, init_info),
        backend_path=backend_path,
        log_prior=problem.prior.log_prob,
    )
