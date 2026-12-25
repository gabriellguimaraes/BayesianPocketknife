"""Likelihood + emcee integration against analytically tractable posteriors."""

from __future__ import annotations

import warnings

import emcee
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.special import logsumexp

from bayesian_pocketknife.emulator import Prediction
from bayesian_pocketknife.errors import PocketknifeError
from bayesian_pocketknife.inference import (
    OptimizedStart,
    SamplerResult,
    _peaks,
    build_moves,
    emcee_diagnostics,
    optimized_start,
    run_emcee,
    separate_optima,
    stranded_walker_limit,
    truth_credible_level,
)
from bayesian_pocketknife.likelihood import Problem, UniformPrior
from bayesian_pocketknife.priors import Distribution, Prior


class LinearStub:
    """mu(theta) = A theta + b with constant emulator covariance."""

    def __init__(self, A, b, cov):
        self.A, self.b, self.cov = A, b, cov

    def predict(self, points):
        points = np.atleast_2d(points)
        n = points.shape[0]
        return Prediction(
            mean=points @ self.A.T + self.b,
            cov=np.broadcast_to(self.cov, (n, *self.cov.shape)).copy(),
            observable_ids=tuple(f"o{i}" for i in range(len(self.b))),
        )


@pytest.fixture(scope="module")
def linear_reference():
    """Posterior = product of truncated normals (A^T C^-1 A is diagonal by construction)."""
    rng = np.random.default_rng(42)
    m, p = 4, 2
    meas = np.diag([0.04, 0.09, 0.05, 0.07])
    root = rng.normal(size=(m, m)) * 0.1
    emu = root @ root.T
    total = meas + emu
    L = np.linalg.cholesky(total)
    Q, _ = np.linalg.qr(rng.normal(size=(m, p)))
    D = np.diag([4.0, 2.5])
    A = L @ Q @ D
    b = rng.normal(size=m)
    theta_star = np.array([0.3, 0.9])
    data = A @ theta_star + b + L @ rng.normal(size=m)
    precision = A.T @ np.linalg.solve(total, A)
    assert np.allclose(precision, np.diag(np.diag(precision)))
    center = np.linalg.solve(precision, A.T @ np.linalg.solve(total, data - b))
    scale = 1.0 / np.sqrt(np.diag(precision))
    lower = np.array([-1.0, center[1] - 0.5 * scale[1]])  # second parameter visibly truncated
    upper = np.array([2.0, 3.0])
    reference = [
        stats.truncnorm((lower[j] - center[j]) / scale[j], (upper[j] - center[j]) / scale[j], center[j], scale[j])
        for j in range(p)
    ]
    problem = Problem(UniformPrior(["a", "b"], lower, upper), LinearStub(A, b, emu), data, meas)
    result = run_emcee(problem, nwalkers=32, nsteps=3000, discard=500, init_seed=1, sampler_seed=2)
    return problem, result, reference


def test_linear_gaussian_posterior_matches_truncated_normals(linear_reference):
    _, result, reference = linear_reference
    samples = result.flat_samples()
    ess = np.array(result.diagnostics["effective_sample_size"])
    tau = result.diagnostics["autocorrelation_time_max"]
    for j, dist in enumerate(reference):
        x = samples[:, j]
        assert abs(x.mean() - dist.mean()) < 4 * dist.std() / np.sqrt(ess[j])
        assert x.std() == pytest.approx(dist.std(), rel=0.1)
        thinned = result.chain[result.discard :: int(np.ceil(tau)), :, j].ravel()
        assert stats.kstest(thinned, dist.cdf).pvalue > 1e-3
    assert result.diagnostics["flags"] == []


def test_samples_table_and_summary(linear_reference):
    problem, result, reference = linear_reference
    table = result.samples_table()
    assert list(table.columns) == ["step", "walker", "a", "b", "log_prob", "log_likelihood"]
    assert len(table) == 2500 * 32
    sub = table.iloc[:50]
    np.testing.assert_allclose(sub["log_likelihood"], problem.log_likelihood(sub[["a", "b"]].to_numpy()), rtol=1e-10)
    summary = result.summary_table(truth={"a": reference[0].mean(), "b": reference[1].mean()})
    assert summary["truth_in_68"].all()
    with pytest.raises(PocketknifeError, match=r"truth has no value for \['b'\]"):
        result.summary_table(truth={"a": 0.3, "B": 0.9})


def test_changing_a_result_does_not_change_the_checks(linear_reference):
    from bayesian_pocketknife.inference import DIAGNOSTIC_THRESHOLDS

    result = linear_reference[1]
    before = repr(DIAGNOSTIC_THRESHOLDS)
    diagnostics = emcee_diagnostics(result.chain, result.log_prob, result.acceptance_fraction, 500)
    diagnostics["thresholds"]["acceptance_range"] = None
    diagnostics["thresholds"].clear()
    assert repr(DIAGNOSTIC_THRESHOLDS) == before


class _Draws(SamplerResult):
    """A sampler that knows nothing of walkers or steps."""

    def __init__(self, problem, samples):
        self.parameter_names, self.log_prior = problem.parameter_names, problem.prior.log_prob
        self.samples, self.log_posterior = samples, problem.log_posterior(samples)
        self.settings = {"sampler": "independent draws"}
        self.diagnostics = {"flags": [], "effective_sample_size": [len(samples)] * problem.ndim}

    def flat_samples(self):
        return self.samples

    def flat_log_prob(self):
        return self.log_posterior


def test_a_result_needs_no_walkers(linear_reference, tmp_path):
    """The tables, files and truth check of any sampler's draws; emcee's result only adds to them."""
    problem, emcee_result, reference = linear_reference
    np.testing.assert_allclose(emcee_result.flat_log_prob(), problem.log_posterior(emcee_result.flat_samples()), rtol=1e-9)
    same = _Draws(problem, emcee_result.flat_samples())
    table, emcee_table = same.samples_table(), emcee_result.samples_table()
    assert list(table.columns) == ["a", "b", "log_prob", "log_likelihood"]
    np.testing.assert_allclose(table, emcee_table.drop(columns=["step", "walker"]), rtol=1e-9)
    assert same.summary_table().equals(emcee_result.summary_table())

    rng = np.random.default_rng(3)
    exact = _Draws(problem, np.column_stack([d.rvs(20000, random_state=rng) for d in reference]))
    truth = np.array([d.mean() + 0.8 * d.std() for d in reference])
    levels = [truth_credible_level(problem, r, truth)["hpd_level_of_truth"] for r in (exact, emcee_result)]
    assert levels[0] == pytest.approx(levels[1], abs=0.03) and 0.1 < levels[0] < 0.9
    exact.save(tmp_path / "inference")
    assert sorted(p.name for p in (tmp_path / "inference").iterdir()) == [
        "diagnostics.json", "posterior_samples.csv", "settings.json"]


def test_log_determinant_matters_in_one_dimension():
    """C(theta) = sigma^2 + (c theta)^2: dropping log det C would shift the posterior."""
    sigma, c, d = 0.3, 0.8, 1.2

    class Stub:
        def predict(self, points):
            t = np.atleast_2d(points)[:, 0]
            return Prediction(mean=t[:, None], cov=((c * t) ** 2)[:, None, None], observable_ids=("y",))

    lower, upper = 0.1, 3.0
    problem = Problem(UniformPrior(["t"], [lower], [upper]), Stub(), np.array([d]), np.array([[sigma**2]]))

    def density(t):
        return stats.norm.pdf(d, t, np.sqrt(sigma**2 + (c * t) ** 2))

    norm = integrate.quad(density, lower, upper)[0]
    mean = integrate.quad(lambda t: t * density(t), lower, upper)[0] / norm
    second = integrate.quad(lambda t: t**2 * density(t), lower, upper)[0] / norm
    sd = np.sqrt(second - mean**2)
    result = run_emcee(problem, nwalkers=16, nsteps=4000, discard=500, init_seed=3, sampler_seed=4)
    x = result.flat_samples()[:, 0]
    ess = result.diagnostics["effective_sample_size"][0]
    assert abs(x.mean() - mean) < 4 * sd / np.sqrt(ess)
    assert x.std() == pytest.approx(sd, rel=0.1)
    # Without the log-determinant the mean would differ by many standard errors.
    def no_logdet(t):
        return np.exp(-0.5 * (d - t) ** 2 / (sigma**2 + (c * t) ** 2))

    wrong = integrate.quad(lambda t: t * no_logdet(t), lower, upper)[0] / integrate.quad(no_logdet, lower, upper)[0]
    assert abs(wrong - mean) > 10 * sd / np.sqrt(ess)


def test_seeding_controls_the_chain(linear_reference, tmp_path):
    problem, _, _ = linear_reference
    a = run_emcee(problem, nwalkers=8, nsteps=50, discard=10, init_seed=5, sampler_seed=6)
    b = run_emcee(problem, nwalkers=8, nsteps=50, discard=10, init_seed=5, sampler_seed=6,
                  backend_path=tmp_path / "chain.h5")
    c = run_emcee(problem, nwalkers=8, nsteps=50, discard=10, init_seed=5, sampler_seed=7)
    np.testing.assert_array_equal(a.chain, b.chain)
    assert not np.array_equal(a.chain[1:], c.chain[1:])
    backend = emcee.backends.HDFBackend(str(tmp_path / "chain.h5"), read_only=True)
    np.testing.assert_array_equal(backend.get_chain(), b.chain)
    np.testing.assert_array_equal(backend.get_log_prob(), b.log_prob)
    with pytest.raises(PocketknifeError, match="refusing to overwrite"):
        run_emcee(problem, nwalkers=8, nsteps=5, discard=1, backend_path=tmp_path / "chain.h5")


def test_short_runs_are_flagged(linear_reference):
    problem, _, _ = linear_reference
    result = run_emcee(problem, nwalkers=8, nsteps=60, discard=5, init_seed=1, sampler_seed=1)
    assert any("autocorrelation times" in flag for flag in result.diagnostics["flags"])


class TrapProblem:
    """Sharp Gaussian mode plus a local optimum near a corner, DEPTH nats lower.

    Mimics emulator artifacts at the edge of the prior box: walkers drawn from the prior can
    fall into the corner basin, and moves towards the main mode are all rejected.
    """

    MU, SIGMA = np.array([0.7, 0.6]), 0.02
    CORNER, WIDTH, DEPTH = np.array([0.05, 0.05]), 0.05, 200.0

    def __init__(self):
        self.prior = UniformPrior(["a", "b"], [0.0, 0.0], [1.0, 1.0])
        self.parameter_names, self.ndim = ("a", "b"), 2

    def log_posterior(self, theta):
        theta = np.atleast_2d(theta)
        main = -0.5 * np.sum((theta - self.MU) ** 2, axis=1) / self.SIGMA**2
        trap = -self.DEPTH - 0.5 * np.sum((theta - self.CORNER) ** 2, axis=1) / self.WIDTH**2
        return np.where(self.prior.in_support(theta), logsumexp([main, trap], axis=0), -np.inf)


class TwoModeProblem:
    """Two Gaussian modes, ``distance`` standard deviations apart, the second with probability ``weight``: in the
    parameters for uniform priors, in their logarithms for lognormal ones."""

    SIGMA = 0.03

    def __init__(self, weight=0.5, distance=20.0, lognormal=False):
        kind = Distribution("lognormal", {"median": 1.0, "sigma": 0.3}, 0.0) if lognormal else Distribution.uniform(0, 1)
        self.parameter_names, self.ndim = ("a", "b"), 2
        self.prior, self.lognormal, self.weight = Prior(self.parameter_names, [kind, kind]), lognormal, weight
        first = np.full(2, -0.2 if lognormal else 0.25)
        self.modes = np.array([first, first + distance * self.SIGMA / np.sqrt(2)])

    def log_densities(self, theta):
        x = np.log(theta) if self.lognormal else theta
        return np.array([np.log(w) - 0.5 * np.sum((x - m) ** 2, axis=1) / self.SIGMA**2
                         for w, m in zip((1 - self.weight, self.weight), self.modes)])

    def log_posterior(self, theta):
        theta = np.atleast_2d(theta)
        inside = self.prior.in_support(theta) & np.all(theta > 0, axis=1)
        safe = np.where(inside[:, None], theta, 0.5)
        jacobian = np.log(safe).sum(axis=1) if self.lognormal else 0.0  # the density of theta, not of ln theta
        return np.where(inside, logsumexp(self.log_densities(safe), axis=0) - jacobian, -np.inf)

    def share_of_second(self, theta):
        first, second = self.log_densities(theta)
        return np.mean(second > first)


@pytest.mark.parametrize("move, stranded", [("stretch", 1), ("de", 10)])
def test_prior_start_can_strand_walkers_and_is_flagged(move, stranded):
    problem = TrapProblem()
    result = run_emcee(problem, nwalkers=16, nsteps=2000, discard=500, init_seed=0, sampler_seed=100,
                       initialization="prior", moves=[(move, 1.0)])
    # One walker spends part or all of the retained chain in the corner basin.
    assert result.diagnostics["walker_log_posterior_gap"]["stranded_walkers"] == [stranded]
    [flag] = [flag for flag in result.diagnostics["flags"] if "stranded" in flag]
    assert "consider initialization: optimized, or a longer burn-in" in flag
    # Not the advice to use the start that was used.
    optimized = emcee_diagnostics(result.chain, result.log_prob, result.acceptance_fraction, 0, {"method": "optimized"})
    [flag] = [flag for flag in optimized["flags"] if "stranded" in flag]
    assert "consider a longer burn-in, or more optimization.candidates and starts" in flag
    assert result.flat_samples().std(axis=0).max() > 2 * TrapProblem.SIGMA  # contaminated posterior


def test_optimized_start_avoids_the_trap():
    problem = TrapProblem()
    result = run_emcee(problem, nwalkers=16, nsteps=3000, discard=500, init_seed=0, sampler_seed=100,
                       initialization="optimized")
    diag = result.diagnostics
    assert diag["flags"] == []
    samples = result.flat_samples()
    ess = min(diag["effective_sample_size"])
    np.testing.assert_allclose(samples.mean(axis=0), TrapProblem.MU, atol=4 * TrapProblem.SIGMA / np.sqrt(ess))
    np.testing.assert_allclose(samples.std(axis=0), TrapProblem.SIGMA, rtol=0.1)
    info = diag["initialization"]
    assert info["method"] == "optimized" and info["truth_used"] is False
    assert info["best_log_posterior"] == pytest.approx(0.0, abs=1e-6)
    best = info["optima"][0]["position"]
    np.testing.assert_allclose([best["a"], best["b"]], TrapProblem.MU, atol=1e-4)
    assert result.settings["initialization"] == "optimized"
    assert result.settings["optimization"] == {"candidates": 4096, "starts": 16, "window": 20.0, "initial_scale": 0.02}


def test_optimized_start_skips_optima_far_below_the_best():
    problem = TrapProblem()
    settings = OptimizedStart(candidates=64, starts=64)  # every candidate is optimized, so some reach the corner
    positions, info = optimized_start(problem, 16, np.random.default_rng(0), settings)
    assert info["optima_far_below_window"] > 0
    far = [o for o in info["optima"] if not o["within_window"]]
    assert all(o["relative_to_best"] == pytest.approx(-TrapProblem.DEPTH, abs=1.0) for o in far)
    assert np.all(problem.log_posterior(positions) >= info["best_log_posterior"] - settings.window)
    assert np.all(np.linalg.norm(positions - TrapProblem.MU, axis=1) < 0.2)


class CornerProblem:
    """A posterior highest at the corner of the prior box, falling off over WIDTH in every parameter."""

    WIDTH = 0.05

    def __init__(self, ndim):
        self.parameter_names, self.ndim = tuple(f"p{j}" for j in range(ndim)), ndim
        self.prior = UniformPrior(list(self.parameter_names), [0.0] * ndim, [1.0] * ndim)

    def log_posterior(self, theta):
        theta = np.atleast_2d(theta)
        x = np.column_stack([theta[:, ::2], 1 - theta[:, 1::2]])  # lower bound of the even, upper of the odd parameters
        return np.where(self.prior.in_support(theta), -x.sum(axis=1) / self.WIDTH, -np.inf)


def test_optimized_start_at_a_corner_of_the_prior():
    """Of the trials around a corner in 8 dimensions 1 in 256 lie inside the prior, however small the ball: too few
    walkers.  They are then reflected at the bounds; an optimum at 2 bounds starts as before."""
    problem = CornerProblem(8)
    positions, info = optimized_start(problem, 24, np.random.default_rng(0))
    assert info["reflected_at_prior_bounds"] and positions.shape == (24, 8)
    assert np.all((positions > 0) & (positions < 1))
    assert np.all(problem.log_posterior(positions) >= info["best_log_posterior"] - 20)
    result = run_emcee(problem, nwalkers=24, nsteps=4000, discard=1000, init_seed=0, sampler_seed=1,
                       initialization="optimized", moves=[("de", 1.0)])
    mean = result.flat_samples().mean(axis=0)
    np.testing.assert_allclose(np.where(np.arange(8) % 2, 1 - mean, mean), CornerProblem.WIDTH, rtol=0.15)
    assert "reflected_at_prior_bounds" not in optimized_start(CornerProblem(2), 24, np.random.default_rng(0))[1]


def _missed(result):
    return [flag for flag in result.diagnostics["flags"] if "missed a mode" in flag]


@pytest.mark.parametrize("lognormal", [False, True])
@pytest.mark.parametrize("weight", [0.5, 0.05])
def test_a_missed_mode_is_reported(weight, lognormal):
    problem = TwoModeProblem(weight, lognormal=lognormal)
    positions, info = optimized_start(problem, 16, np.random.default_rng(3))
    assert info["optima_separated_within_window"] >= 1
    best = np.array(list(info["optima"][0]["position"].values()))
    assert np.all(np.linalg.norm(positions - best, axis=1) < 0.2)  # walkers start around the best mode only
    result = run_emcee(problem, nwalkers=16, nsteps=3000, discard=500, init_seed=3, sampler_seed=4)
    assert problem.share_of_second(result.flat_samples()) in (0.0, 1.0)  # and stay there
    (optimum,) = result.diagnostics["initialization"]["separate_optima"]  # one, however many runs reached it
    assert optimum["share_of_samples"] == 0
    # The surroundings counted hold 1 - exp(-1) of a Gaussian mode in 2 dimensions.
    missing = weight if problem.share_of_second(result.flat_samples()) == 0 else 1 - weight
    inside = (1 - np.exp(-1)) * missing / (1 - missing)
    assert optimum["expected_share_of_samples"] == pytest.approx(inside / (1 + inside), rel=0.15)
    (flag,) = _missed(result)
    assert f"about {optimum['expected_share_of_samples']:.1%} of the probability" in flag and "0.0% of the samples" in flag


def test_a_continued_chain_gives_the_same_check(tmp_path):
    kw = dict(nwalkers=16, discard=500, init_seed=3, sampler_seed=4)
    whole = run_emcee(TwoModeProblem(), nsteps=2000, **kw)
    run_emcee(TwoModeProblem(), nsteps=900, backend_path=tmp_path / "chain.h5", **kw)
    continued = run_emcee(TwoModeProblem(), nsteps=2000, backend_path=tmp_path / "chain.h5", resume=True, **kw)
    assert continued.diagnostics["initialization"] == whole.diagnostics["initialization"]
    assert _missed(continued) == _missed(whole) and len(_missed(whole)) == 1


def test_a_mode_that_does_not_matter_is_not_reported():
    result = run_emcee(TwoModeProblem(weight=0.001), nwalkers=16, nsteps=3000, discard=500, init_seed=3, sampler_seed=4)
    (optimum,) = result.diagnostics["initialization"]["separate_optima"]
    assert optimum["share_of_samples"] == 0 and 0 < optimum["expected_share_of_samples"] < 0.002
    assert result.diagnostics["flags"] == []


@pytest.mark.parametrize("lognormal", [False, True])
def test_a_mode_that_the_walkers_reach_is_not_reported(lognormal):
    """A dip between two optima need not stop the walkers: both modes are sampled, with the right weights."""
    problem = TwoModeProblem(weight=0.3, distance=6.0, lognormal=lognormal)
    result = run_emcee(problem, nwalkers=32, nsteps=6000, discard=1000, init_seed=3, sampler_seed=4,
                       moves=[("de", 1.0)])
    assert result.diagnostics["initialization"]["optima_separated_within_window"] >= 1
    assert problem.share_of_second(result.flat_samples()) == pytest.approx(0.3, abs=0.05)
    (optimum,) = result.diagnostics["initialization"]["separate_optima"]
    assert optimum["share_of_samples"] == pytest.approx(optimum["expected_share_of_samples"], rel=0.25)
    assert optimum["share_of_samples"] == pytest.approx(0.3 * (1 - np.exp(-1)), abs=0.04)
    assert result.diagnostics["flags"] == []


def test_the_optimizer_starts_in_every_mode():
    """The best candidates alone all lie around one mode."""
    points = np.random.default_rng(0).uniform(size=(2000, 1))
    value = np.logaddexp(-0.5 * ((points[:, 0] - 0.2) / 0.05) ** 2, np.log(0.1) - 0.5 * ((points[:, 0] - 0.8) / 0.05) ** 2)
    points = points[np.argsort(value)[::-1]]
    assert np.all(points[:16] < 0.5)
    chosen = _peaks(points, 16)
    assert chosen[0] == 0 and len(set(chosen)) == 16
    np.testing.assert_allclose(np.sort(points[chosen[:2], 0]), [0.2, 0.8], atol=0.01)
    np.testing.assert_array_equal(_peaks(points[:3], 3), [0, 1, 2])  # fewer points than neighbours
    np.testing.assert_array_equal(_peaks(points[:1], 1), [0])


@pytest.mark.parametrize("width", [1e-4, 1e-8])
def test_optimized_start_in_a_very_narrow_posterior(width):
    """Far narrower than the first ball: the ball shrinks until the walkers fit."""
    problem = TrapProblem()
    problem.log_posterior = lambda theta: np.where(
        problem.prior.in_support(theta),
        -0.5 * np.sum((np.atleast_2d(theta) - TrapProblem.MU) ** 2, axis=1) / width**2, -np.inf)
    result = run_emcee(problem, nwalkers=16, nsteps=3000, discard=500, init_seed=0, sampler_seed=1)
    assert result.diagnostics["flags"] == []
    assert result.diagnostics["initialization"]["initial_scale_used"] < 100 * width
    np.testing.assert_allclose(result.flat_samples().std(axis=0), width, rtol=0.1)


def test_optimized_start_is_reproducible():
    problem = TrapProblem()
    settings = OptimizedStart(candidates=128, starts=4)
    run = lambda seed: run_emcee(problem, nwalkers=8, nsteps=50, discard=10, init_seed=seed, sampler_seed=6,  # noqa: E731
                                 initialization="optimized", optimization=settings)
    a, b, c = run(5), run(5), run(7)
    np.testing.assert_array_equal(a.chain, b.chain)
    assert a.diagnostics["initialization"] == b.diagnostics["initialization"]
    assert not np.array_equal(a.chain[0], c.chain[0])


def test_initialization_arguments_are_checked(linear_reference):
    problem, _, _ = linear_reference
    with pytest.raises(PocketknifeError, match="initialization must be"):
        run_emcee(problem, nwalkers=8, nsteps=10, discard=1, initialization="ball")
    with pytest.raises(PocketknifeError, match="only used with initialization='optimized'"):
        run_emcee(problem, nwalkers=8, nsteps=10, discard=1, initialization="prior", optimization=OptimizedStart())
    default = run_emcee(problem, nwalkers=8, nsteps=10, discard=1)
    assert default.settings["initialization"] == "optimized" and default.settings["optimization"]["starts"] == 16


def _random_chain(rng, nsteps=400, nwalkers=8):
    chain = rng.normal(size=(nsteps, nwalkers, 2))
    return chain, -0.5 * np.sum(chain**2, axis=2), np.full(nwalkers, 0.5)


def test_stranded_check_uses_the_gap_at_each_step():
    chain, log_prob, acceptance = _random_chain(np.random.default_rng(0))
    healthy = emcee_diagnostics(chain, log_prob, acceptance, discard=0)
    assert healthy["walker_log_posterior_gap"]["stranded_walkers"] == []
    assert healthy["walker_log_posterior_gap"]["limit"] == pytest.approx(stranded_walker_limit(2))
    shallow = log_prob.copy()
    shallow[:, 5] -= 10.0  # consistently lower, but within the limit
    assert emcee_diagnostics(chain, shallow, acceptance, discard=0)["walker_log_posterior_gap"]["stranded_walkers"] == []
    stranded = log_prob.copy()
    stranded[100:150, 3] -= 200.0  # trapped for 1/8 of the run, then recovers: its median is unaffected
    diag = emcee_diagnostics(chain, stranded, acceptance, discard=0)
    assert diag["walker_log_posterior_gap"]["stranded_walkers"] == [3]
    assert diag["walker_log_posterior_gap"]["fraction_of_steps_stranded"] == {3: pytest.approx(50 / 400)}
    assert any("walker(s) [3] were stranded" in flag for flag in diag["flags"])
    assert emcee_diagnostics(chain, stranded, acceptance, discard=150)["walker_log_posterior_gap"]["stranded_walkers"] == []


def test_stranded_limit_grows_with_dimension():
    assert stranded_walker_limit(2) == pytest.approx(27.6, abs=0.1)
    assert stranded_walker_limit(7) == pytest.approx(35.4, abs=0.1)
    assert stranded_walker_limit(100) == pytest.approx(0.5 * stats.chi2.isf(1e-12, 100))
    assert stranded_walker_limit(100) > stranded_walker_limit(20) > stranded_walker_limit(2)


def test_a_39_nat_stranded_walker_is_flagged_in_two_dimensions():
    """The case the old 50-nat floor missed (a walker stuck near a prior edge, 39 nats down)."""
    chain, log_prob, acceptance = _random_chain(np.random.default_rng(1))
    stuck = log_prob.copy()
    stuck[:, 2] = np.median(log_prob, axis=1) - 39.0
    diag = emcee_diagnostics(chain, stuck, acceptance, discard=0)
    assert diag["walker_log_posterior_gap"]["stranded_walkers"] == [2]


def test_nonfinite_autocorrelation_time_is_flagged():
    chain, log_prob, acceptance = _random_chain(np.random.default_rng(1))
    chain[:, 0, :] = 0.25  # a walker that never moves gives emcee a NaN autocorrelation time
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        diag = emcee_diagnostics(chain, log_prob, acceptance, discard=0)
    assert not np.all(np.isfinite(diag["autocorrelation_time"]))
    assert any("could not be estimated" in flag for flag in diag["flags"])


def test_only_pathological_acceptance_is_flagged():
    """With 20 parameters that the data leave free, most jumps end outside the prior box: healthy walkers accept
    about 7 % of them."""

    class Free:
        ndim = 20
        parameter_names = tuple(f"p{i}" for i in range(20))
        prior = UniformPrior(parameter_names, np.zeros(20), np.ones(20))

        def log_posterior(self, x):
            return np.where(np.all((x >= 0) & (x <= 1), axis=1), 0.0, -np.inf)

    result = run_emcee(Free(), nwalkers=64, nsteps=2000, discard=500, init_seed=1, sampler_seed=2,
                       initialization="prior")
    assert 0.05 < result.diagnostics["acceptance_fraction"]["mean"] < 0.1
    assert not any("mean acceptance" in flag for flag in result.diagnostics["flags"])

    chain, log_prob, _ = _random_chain(np.random.default_rng(1))
    for acceptance in (0.01, 0.95):
        flags = emcee_diagnostics(chain, log_prob, np.full(8, acceptance), discard=10)["flags"]
        assert flags == [f"mean acceptance fraction {acceptance:.3f} outside [0.02, 0.9]"]


# ----------------------------------------------------------------------------- proposal moves


@pytest.mark.parametrize("moves", [[("stretch", 1.0)], [("stretch", 1.0), ("de", 1.0)]], ids=["stretch", "stretch + de"])
def test_move_mixtures_sample_the_same_posterior(linear_reference, moves):
    problem, _, reference = linear_reference
    result = run_emcee(problem, nwalkers=32, nsteps=3000, discard=500, init_seed=1, sampler_seed=2, moves=moves)
    samples = result.flat_samples()
    ess = np.array(result.diagnostics["effective_sample_size"])
    for j, dist in enumerate(reference):
        assert abs(samples[:, j].mean() - dist.mean()) < 4 * dist.std() / np.sqrt(ess[j])
        assert samples[:, j].std() == pytest.approx(dist.std(), rel=0.1)
    assert result.diagnostics["flags"] == []
    total = sum(w for _, w in moves)
    assert result.settings["moves"] == [
        {"type": t, "probability": w / total, "emcee": result.settings["moves"][k]["emcee"]}
        for k, (t, w) in enumerate(moves)]


def test_default_move_is_differential_evolution(linear_reference):
    problem, result, _ = linear_reference
    explicit = run_emcee(problem, nwalkers=32, nsteps=3000, discard=500, init_seed=1, sampler_seed=2,
                         moves=[("de", 3.0)])
    np.testing.assert_array_equal(explicit.chain, result.chain)
    assert [(m["type"], m["probability"]) for m in result.settings["moves"]] == [("de", 1.0)]


def test_move_mixture_is_reproducible(linear_reference):
    problem, _, _ = linear_reference
    runs = [run_emcee(problem, nwalkers=8, nsteps=200, discard=50, init_seed=4, sampler_seed=5,
                      moves=[("stretch", 0.5), ("de", 0.5)]) for _ in range(2)]
    np.testing.assert_array_equal(runs[0].chain, runs[1].chain)


def test_move_weights_are_relative_whatever_their_size():
    _, info = build_moves([("stretch", 1.5e308), ("de", 0.5e308)])  # their sum is beyond a float
    assert [m["probability"] for m in info] == [0.75, 0.25]


@pytest.mark.parametrize("moves, nwalkers, message", [
    ([("hmc", 1.0)], 8, "unknown move type"),
    ([("de_snooker", 1.0)], 8, "unknown move type"),
    ([("de", 1.0), ("de", 2.0)], 8, "appear once"),
    ([("de", 0.0)], 8, "finite and positive"),
    ([], 8, "must not be empty"),
    ([("de", 1.0)], 4, "2 x \\(n_parameter \\+ 1\\) with DE moves = 6"),
    (None, 5, "2 x \\(n_parameter \\+ 1\\) with DE moves = 6"),
    ([("stretch", 1.0)], 3, "2 x n_parameter = 4"),
])
def test_invalid_moves_rejected(linear_reference, moves, nwalkers, message):
    """The 2-parameter problem: the stretch move needs 4 walkers, DE needs 6."""
    problem, _, _ = linear_reference
    with pytest.raises(PocketknifeError, match=message):
        run_emcee(problem, nwalkers=nwalkers, nsteps=10, discard=1, moves=moves)


class FreeDirections:
    """Two modes in the first parameter, the second of weight ``weight``; ``free`` more parameters change nothing."""

    def __init__(self, free, weight=0.5, sigma=0.03):
        self.ndim, self.weight, self.sigma = 1 + free, weight, sigma
        self.parameter_names = tuple(f"p{j}" for j in range(self.ndim))
        self.prior = UniformPrior(list(self.parameter_names), [0.0] * self.ndim, [1.0] * self.ndim)

    def log_posterior(self, theta):
        theta = np.atleast_2d(theta)
        z = (theta[:, :1] - [[0.25, 0.75]]) / self.sigma
        value = logsumexp(np.log([1 - self.weight, self.weight]) - 0.5 * z**2, axis=1)
        return np.where(self.prior.in_support(theta), value, -np.inf)


@pytest.mark.parametrize("free", [0, 1, 3])
def test_a_missed_mode_is_one_mode_however_many_optimizer_runs_reach_it(free):
    """Along a parameter that the data leave free every optimizer run ends at another place of the same mode."""
    result = run_emcee(FreeDirections(free), nwalkers=16, nsteps=3000, discard=500, init_seed=1, sampler_seed=2)
    assert result.diagnostics["initialization"]["optima_separated_within_window"] >= (1 if free == 0 else 4)
    (flag,) = _missed(result)
    (optimum,) = result.diagnostics["initialization"]["separate_optima"]
    assert optimum["share_of_samples"] == 0 and optimum["expected_share_of_samples"] > 0.15
    assert f"{optimum['expected_share_of_samples']:.1%}" in flag


class ModeAtTheBound:
    """Half of the probability within ``width`` of a lower bound, half in a Gaussian mode at 0.7."""

    ndim, parameter_names = 2, ("a", "b")
    prior = UniformPrior(["a", "b"], [0.0, 0.0], [1.0, 1.0])

    def __init__(self, width):
        self.width = width

    def log_posterior(self, theta):
        a, b = np.atleast_2d(theta).T
        parts = [-a / self.width - np.log(self.width), -0.5 * ((a - 0.7) / 0.03) ** 2 - np.log(0.03 * np.sqrt(2 * np.pi))]
        value = logsumexp(parts, axis=0) - 0.5 * ((b - 0.5) / 0.03) ** 2
        return np.where(self.prior.in_support(np.column_stack([a, b])), value, -np.inf)


@pytest.mark.parametrize("width", [1e-2, 3e-4, 1e-5])
def test_a_mode_is_missed_beside_one_squeezed_against_a_prior_bound(width):
    """The curvature's step must follow a posterior that is thousands of times narrower than the prior."""
    result = run_emcee(ModeAtTheBound(width), nwalkers=16, nsteps=3000, discard=600, init_seed=1, sampler_seed=2)
    in_second = np.mean(result.flat_samples()[:, 0] > 0.4)
    assert in_second in (0.0, 1.0)
    (optimum,) = result.diagnostics["initialization"]["separate_optima"]
    assert optimum["expected_share_of_samples"] == pytest.approx(0.36, abs=0.07) and len(_missed(result)) == 1


@pytest.mark.parametrize("best_in_second", [False, True])
def test_a_partly_missed_mode_is_reported_wherever_the_best_sample_lies(best_in_second):
    problem = FreeDirections(0)
    _, info = optimized_start(problem, 16, np.random.default_rng(3))
    first, second = (0.25, 0.75) if info["optima"][0]["position"]["p0"] < 0.5 else (0.75, 0.25)
    rng = np.random.default_rng(4)
    x = np.where(rng.uniform(size=32000) < 0.1, second, first) + 0.03 * rng.normal(size=32000)
    x[0] = second if best_in_second else first  # exactly at an optimum
    (optimum,) = separate_optima(problem, info, x.reshape(-1, 16, 1), problem.log_posterior(x[:, None]).reshape(-1, 16))
    assert optimum["share_of_samples"] < optimum["expected_share_of_samples"] / 3


def test_modes_that_cannot_be_weighed_are_flagged():
    chain, log_prob, acceptance = _random_chain(np.random.default_rng(0))
    diag = emcee_diagnostics(chain, log_prob, acceptance, discard=100, initialization={"separate_optima": None})
    assert any("whether the walkers missed one could not be computed" in flag for flag in diag["flags"])


@pytest.mark.parametrize("stranded", [3, 5, 7])
def test_stranded_walkers_are_found_when_they_are_the_majority(stranded):
    chain, log_prob, acceptance = _random_chain(np.random.default_rng(0))
    log_prob[:, :stranded] -= 200.0
    diag = emcee_diagnostics(chain, log_prob, acceptance, discard=100)
    assert diag["walker_log_posterior_gap"]["stranded_walkers"] == list(range(stranded))
    assert any("were stranded" in flag for flag in diag["flags"])


def test_thinning_cannot_leave_more_independent_draws_than_draws():
    chain, log_prob, acceptance = _random_chain(np.random.default_rng(0), nsteps=4000)
    whole = emcee_diagnostics(chain, log_prob, acceptance, discard=100)
    assert min(whole["effective_sample_size"]) > 20000 and whole["flags"] == []
    some = emcee_diagnostics(chain, log_prob, acceptance, discard=100, thin=20)
    assert some["effective_sample_size"] == [8 * 195] * 2 and some["flags"] == []
    few = emcee_diagnostics(chain, log_prob, acceptance, discard=100, thin=3900)
    assert few["effective_sample_size"] == [8, 8]
    assert any("thin = 3900 keeps only 8 draws" in flag for flag in few["flags"])


@pytest.mark.parametrize("changes, message", [
    ({"thin": 0}, "between 1 and the 9 steps"), ({"thin": -1}, "between 1 and the 9 steps"), ({"thin": 10}, "between 1 and the 9 steps"),
    ({"thin": 1.5}, "thin = 1.5 must be a whole number"), ({"discard": 2.0}, "discard = 2.0 must be a whole number"),
    ({"nsteps": 10.0}, "nsteps = 10.0 must be a whole number"), ({"nwalkers": True}, "nwalkers = True must be a whole number"),
])
def test_chain_lengths_are_checked_before_the_sampling(linear_reference, tmp_path, changes, message):
    problem, _, _ = linear_reference
    path = tmp_path / "chain.h5"
    with pytest.raises(PocketknifeError, match=message):
        run_emcee(problem, **{"nwalkers": 8, "nsteps": 10, "discard": 1, "backend_path": path, **changes})
    assert not path.exists()


def test_changing_the_samples_does_not_change_the_result(linear_reference):
    problem, _, _ = linear_reference
    result = run_emcee(problem, nwalkers=8, nsteps=200, discard=20, init_seed=1, sampler_seed=2)
    before = result.summary_table()
    samples, values = result.flat_samples(), result.flat_log_prob()
    kept = values.copy()
    samples *= 1000
    values -= 5
    pd.testing.assert_frame_equal(result.summary_table(), before)
    np.testing.assert_array_equal(result.flat_log_prob(), kept)
