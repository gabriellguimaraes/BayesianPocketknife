"""Non-uniform priors: normal and lognormal, optionally truncated."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from bayesian_pocketknife.closure import _weighted_ks, calibration_summary, design_evenness, prior_weights
from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import Prediction
from bayesian_pocketknife.errors import PocketknifeError
from bayesian_pocketknife.inference import optimized_start, run_emcee
from bayesian_pocketknife.likelihood import Problem
from bayesian_pocketknife.priors import Distribution, Prior, UniformPrior

from .conftest import edit_yaml

LOGNORMAL_NARROW = Distribution("lognormal", {"median": 1.0, "sigma": 0.05}, 0.0, np.inf)
TRUNCATED_NORMAL = Distribution("normal", {"mean": 0.3, "sd": 0.2}, 0.0, 1.0)
LOGNORMAL = Distribution("lognormal", {"median": 1.0, "sigma": 0.1}, 0.0, np.inf)
TRUNCATED_LOGNORMAL = Distribution("lognormal", {"median": 0.8, "sigma": 0.5}, 0.5, 2.0)


LOWER_CUT_LOGNORMAL = Distribution("lognormal", {"median": 1.0, "sigma": 0.5}, 0.8, np.inf)
FAR_TAIL_NORMAL = Distribution("normal", {"mean": 0.0, "sd": 1.0}, 8.0, 10.0)
FAR_TAIL_LOGNORMAL = Distribution("lognormal", {"median": 1.0, "sigma": 0.1}, 3.0, 4.0)  # ln 3 = 11 sigma


@pytest.mark.parametrize("dist", [TRUNCATED_NORMAL, LOGNORMAL, TRUNCATED_LOGNORMAL, FAR_TAIL_NORMAL, FAR_TAIL_LOGNORMAL,
                                  LOWER_CUT_LOGNORMAL, Distribution("lognormal", {"median": 1.0, "sigma": 0.05}, 0.8, np.inf),
                                  Distribution("normal", {"mean": -1.0, "sd": 2.0}), Distribution.uniform(-1, 3)])
def test_distributions_are_normalized_and_invertible(dist):
    lo, hi = dist.lower, dist.upper
    density = lambda x: np.exp(dist.logpdf(x))  # noqa: E731
    if np.isfinite(lo) and np.isfinite(hi):
        mass = integrate.quad(density, lo, hi, points=[dist.mean])[0]
    else:  # split at the mean, so quad sees the peak on a finite piece
        mass = integrate.quad(density, lo, dist.mean)[0] + integrate.quad(density, dist.mean, hi)[0]
    assert mass == pytest.approx(1, abs=1e-6)
    u = np.linspace(0.01, 0.99, 21)
    x = dist.ppf(u)
    assert np.all((x >= dist.lower) & (x <= dist.upper)) and np.all(np.diff(x) > 0)
    np.testing.assert_allclose(dist.cdf(x), u, atol=1e-10)
    draws = dist.sample(np.random.default_rng(0), 200_000)
    assert draws.mean() == pytest.approx(dist.mean, abs=5 * dist.sd / np.sqrt(len(draws)))
    assert draws.std() == pytest.approx(dist.sd, rel=0.01)
    assert dist.logpdf(dist.lower - 1.0) == -np.inf
    assert np.all(np.isfinite(dist.ppf([0.0, 1.0])) | ~np.isfinite([dist.lower, dist.upper]))


def test_far_tail_truncation_is_accurate():
    """Differences of CDF values near 1 would lose the precision: normal(0, 1) on [8, 10]."""
    reference = stats.truncnorm(8, 10)
    assert FAR_TAIL_NORMAL.ppf(0.9) == pytest.approx(reference.ppf(0.9), rel=1e-10)  # 8.2788
    assert FAR_TAIL_NORMAL.logpdf(8.1) == pytest.approx(reference.logpdf(8.1), rel=1e-10)  # 1.289
    log_reference = stats.truncnorm(np.log(3) / 0.1, np.log(4) / 0.1, scale=0.1)
    assert FAR_TAIL_LOGNORMAL.ppf(0.5) == pytest.approx(np.exp(log_reference.ppf(0.5)), rel=1e-10)


def test_moments_of_truncated_normal_match_scipy():
    a, b = (0.0 - 0.3) / 0.2, (1.0 - 0.3) / 0.2
    mean, var = stats.truncnorm(a, b, 0.3, 0.2).stats("mv")
    assert TRUNCATED_NORMAL.mean == pytest.approx(float(mean)) and TRUNCATED_NORMAL.sd == pytest.approx(np.sqrt(var))
    assert Distribution.uniform(0, 2).sd == pytest.approx(2 / np.sqrt(12))
    assert LOGNORMAL.sd == pytest.approx(float(stats.lognorm(0.1).std()))


def test_uniform_prior_transform_is_the_affine_map():
    """Uniform priors keep the exact lower + u * width arithmetic (old results reproduce bit for bit)."""
    lower, upper = np.array([0.0, -1.0]), np.array([2.0, 3.0])
    prior = UniformPrior(["a", "b"], lower, upper)
    u = np.random.default_rng(0).uniform(size=(100, 2))
    assert np.array_equal(prior.prior_transform(u), lower + u * (upper - lower))
    assert np.array_equal(prior.sample(np.random.default_rng(1), 50),
                          np.random.default_rng(1).uniform(lower, upper, size=(50, 2)))


def test_prior_log_prob_is_the_sum_of_the_marginals():
    prior = Prior(["a", "b", "c"], [TRUNCATED_NORMAL, LOGNORMAL, Distribution.uniform(0, 2)])
    theta = prior.sample(np.random.default_rng(2), 30)
    expected = TRUNCATED_NORMAL.logpdf(theta[:, 0]) + LOGNORMAL.logpdf(theta[:, 1]) - np.log(2)
    np.testing.assert_allclose(prior.log_prob(theta), expected)
    np.testing.assert_allclose(prior.prior_transform(prior.to_unit(theta)), theta, rtol=1e-9)
    assert prior.log_prob([[1.5, 1.0, 1.0]])[0] == -np.inf  # outside the truncation
    assert prior.describe()["a"] == "normal(mean 0.3, sd 0.2) truncated to [0, 1]"
    assert prior.describe()["b"] == "lognormal(median 1, sigma 0.1)"


@pytest.mark.parametrize("kwargs, message", [
    ({"kind": "normal", "params": {"mean": 0, "sd": -1}}, "sd > 0"),
    ({"kind": "lognormal", "params": {"median": 1, "sigma": 0.1}, "lower": -1.0}, "positive values"),
    ({"kind": "uniform", "params": {}, "lower": 0.0}, "finite"),
    ({"kind": "normal", "params": {"mean": 50, "sd": 0.1}, "lower": 0.0, "upper": 1.0}, "no probability mass"),
])
def test_invalid_distributions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Distribution(**kwargs)


# ----------------------------------------------------------------------------- inputs


def _non_uniform(example_dir, scale=True):
    def change(c):
        c["parameters"][0]["prior"] = {"distribution": "normal", "mean": 0.4, "sd": 0.15, "minimum": 0, "maximum": 1}
        c["parameters"][1]["prior"] = {"distribution": "lognormal", "median": 0.8, "sigma": 0.4,
                                       "minimum": 0, "maximum": 2}
        if scale:
            c["parameters"].append({"name": "norm", "label": "Normalization",
                                    "prior": {"distribution": "lognormal", "median": 1.0, "sigma": 0.05},
                                    "scales": [{"group": "curve"}]})

    edit_yaml(example_dir / "parameters.yaml", change)
    if scale:
        edit_yaml(example_dir / "truth.yaml", lambda c: c["parameters"].update(norm=1.0))
    return example_dir / "config.yaml"


def test_parameters_yaml_accepts_normal_and_lognormal(example_dir):
    data = load_dataset(load_config(_non_uniform(example_dir)))
    theta_1, theta_2, norm = data.parameters
    assert (theta_1.prior.kind, theta_1.lower, theta_1.upper) == ("normal", 0.0, 1.0)
    assert theta_2.prior.params == {"median": 0.8, "sigma": 0.4}
    assert (norm.prior.kind, norm.lower, norm.upper, norm.is_scale) == ("lognormal", 0.0, np.inf, True)
    with pytest.raises(ValueError, match="use Prior.from_parameters"):
        UniformPrior.from_parameters(data.parameters)


def test_a_lognormal_scale_prior_with_only_a_minimum_loads(example_dir):
    _non_uniform(example_dir)
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][2]["prior"].update(minimum=0.8))
    norm = load_dataset(load_config(example_dir / "config.yaml")).parameters[2]
    assert (norm.lower, norm.upper) == (0.8, np.inf) and norm.prior.sd > 0


def test_a_normal_scale_prior_must_be_positive(example_dir):
    _non_uniform(example_dir)
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][2].update(
        prior={"distribution": "normal", "mean": 1.0, "sd": 0.05}))
    from bayesian_pocketknife.errors import InputError

    with pytest.raises(InputError, match="the prior must be positive"):
        load_dataset(load_config(example_dir / "config.yaml"))
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][2]["prior"].update(minimum=0.5))
    assert load_dataset(load_config(example_dir / "config.yaml")).parameters[2].lower == 0.5


# ----------------------------------------------------------------------------- inference


class Identity:
    def predict(self, points):
        t = np.atleast_2d(points)
        return Prediction(mean=t[:, :1].copy(), cov=np.zeros((len(t), 1, 1)), observable_ids=("y",))


def test_gaussian_prior_and_likelihood_give_the_conjugate_posterior():
    """y = t, prior N(m0, s0) (truncated 8 sd away), measurement d +- s: posterior is Gaussian."""
    m0, s0, d, s = 0.2, 0.3, 0.9, 0.2
    prior = Prior(["t"], [Distribution("normal", {"mean": m0, "sd": s0}, m0 - 8 * s0, m0 + 8 * s0)])
    problem = Problem(prior, Identity(), np.array([d]), np.array([[s**2]]))
    var = 1 / (1 / s0**2 + 1 / s**2)
    mean = var * (m0 / s0**2 + d / s**2)
    for initialization in ("prior", "optimized"):
        result = run_emcee(problem, nwalkers=16, nsteps=3000, discard=500, init_seed=1, sampler_seed=2,
                           initialization=initialization)
        x = result.flat_samples()[:, 0]
        ess = result.diagnostics["effective_sample_size"][0]
        assert abs(x.mean() - mean) < 4 * np.sqrt(var / ess)
        assert x.std() == pytest.approx(np.sqrt(var), rel=0.08)
        assert result.diagnostics["flags"] == []
    table = result.samples_table()
    np.testing.assert_allclose(table["log_likelihood"], problem.log_likelihood(table[["t"]].to_numpy()), rtol=1e-10)


@pytest.mark.parametrize("target", [1.15, 1.3, 1.6])
def test_optimized_start_reaches_a_posterior_in_the_prior_tail(target):
    """Data pull a lognormal(1, 0.05) normalization 3-12 prior sds out: the start must still work."""
    prior = Prior(["t", "lam"], [Distribution.uniform(0, 2), LOGNORMAL_NARROW])

    class Scaled:
        def predict(self, points):
            t = np.atleast_2d(points)
            return Prediction(mean=t[:, :1].repeat(2, axis=1), cov=np.zeros((len(t), 2, 2)), observable_ids=("a", "b"))

    problem = Problem(prior, Scaled(), np.array([1.0, target]), np.eye(2) * 0.005**2,
                      scale_powers={"lam": np.array([0.0, 1.0])})
    positions, info = optimized_start(problem, 8, np.random.default_rng(0))
    assert info["optima"][0]["position"]["lam"] == pytest.approx(target, rel=0.02)
    assert np.all(np.isfinite(problem.log_posterior(positions)))


def test_start_ball_follows_a_narrow_truncation():
    """normal(0, 10) cut to [0, 1] behaves like uniform [0, 1]: the ball is a small fraction of the width."""
    narrow = Distribution("normal", {"mean": 0.0, "sd": 10.0}, 0.0, 1.0)
    a, b = narrow.search_bounds
    assert narrow.search_spread == pytest.approx(b - a, rel=0.01)
    assert Distribution("normal", {"mean": 0.0, "sd": 1.0}).search_spread == pytest.approx(np.sqrt(12))
    problem = Problem(Prior(["t"], [narrow]), Identity(), np.array([0.4]), np.array([[0.05**2]]))
    positions, info = optimized_start(problem, 16, np.random.default_rng(0))
    assert info["initial_scale_used"] == 0.02  # no halving needed
    assert positions[:, 0].std() < 0.05  # 2% of the width, not most of it


def test_optimized_start_works_with_an_unbounded_prior():
    prior = Prior(["t", "lam"], [Distribution.uniform(0, 2), LOGNORMAL])

    class Scaled:
        def predict(self, points):
            t = np.atleast_2d(points)
            return Prediction(mean=t[:, :1].repeat(2, axis=1), cov=np.zeros((len(t), 2, 2)), observable_ids=("a", "b"))

    problem = Problem(prior, Scaled(), np.array([1.0, 1.1]), np.eye(2) * 0.01,
                      scale_powers={"lam": np.array([0.0, 1.0])})
    positions, info = optimized_start(problem, 12, np.random.default_rng(0))
    assert np.all(np.isfinite(problem.log_posterior(positions)))
    # Data favour lam = 1.1 (b / a); the prior (median 1, sigma 0.1) pulls it towards 1.
    assert positions[:, 1].min() > 0 and 1.0 < info["optima"][0]["position"]["lam"] < 1.1


# ----------------------------------------------------------------------------- sensitivity


def test_sobol_indices_and_responses_use_the_prior_variances(example_dir):
    """Linear model: S1_j = B_lj^2 Var_j / sum_k B_lk^2 Var_k with the non-uniform prior variances."""
    from bayesian_pocketknife.config import SensitivityConfig
    from bayesian_pocketknife.sensitivity import _jacobian, response_profiles, sobol_analysis

    from .test_sensitivity import _indices, _linear

    data = load_dataset(load_config(_non_uniform(example_dir, scale=False)))
    emulator = _linear(data)
    result = sobol_analysis(data, emulator, SensitivityConfig(samples=4096, bootstrap=20), seed=3)
    var = np.array([p.prior.sd for p in data.parameters]) ** 2
    part = emulator.B**2 * var
    analytic = part / part.sum(axis=1, keepdims=True)
    for l, oid in enumerate(data.observable_ids):
        np.testing.assert_allclose(_indices(result, "observable", oid)["S1"], analytic[l], atol=0.03)
    sigma = np.sqrt(np.diag(data.measurement_cov))
    np.testing.assert_allclose(result.outputs["prior_sd_over_measurement_sd"], np.sqrt(part.sum(axis=1)) / sigma,
                               rtol=0.05)
    points = data.design[:5]
    table = response_profiles(data, _jacobian(data, emulator, points))
    got = table.pivot(index="observable_id", columns="parameter", values="response").loc[
        list(data.observable_ids), list(data.parameter_names)]
    np.testing.assert_allclose(got.to_numpy(), emulator.B * np.sqrt(var)[None, :] / sigma[:, None], rtol=1e-6)


def test_derivatives_stay_finite_near_zero_for_negative_powers(example_dir):
    """A wide lognormal scale prior with power -1: the step must not reach 0 (0 ** -1 = inf)."""
    from bayesian_pocketknife.sensitivity import _jacobian, observable_groups

    from .test_sensitivity import _linear

    _non_uniform(example_dir)
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][2].update(
        prior={"distribution": "lognormal", "median": 1.0, "sigma": 2.0}, scales=[{"group": "curve", "power": -1}]))
    data = load_dataset(load_config(example_dir / "config.yaml"))
    lam = np.array([1e-3, 0.01, 1.0, 50.0])
    points = np.column_stack([data.design[:4], lam])
    emulator = _linear(data)
    J = _jacobian(data, emulator, points)
    assert np.isfinite(J).all()
    # d(y / lam)/d lam = -y / lam^2 for the curve observables
    curve = np.array([g == "curve" for g in observable_groups(data)])
    y, _ = emulator.predict_marginal(data.design[:4])
    np.testing.assert_allclose(J[:, curve, 2], -y[:, curve] / lam[:, None] ** 2, rtol=1e-6)


# ----------------------------------------------------------------------------- closure weighting


def test_prior_weights(example_dir):
    data = load_dataset(load_config(_non_uniform(example_dir)))
    truths = np.column_stack([data.design, np.ones(data.n_design)])
    w = prior_weights(data, truths)
    expected = np.exp(data.parameters[0].prior.logpdf(data.design[:, 0]) + data.parameters[1].prior.logpdf(data.design[:, 1]))
    np.testing.assert_allclose(w, expected / expected.mean())


def test_uniform_priors_give_equal_weights(example_dir):
    data = load_dataset(load_config(example_dir / "config.yaml"))
    assert np.array_equal(prior_weights(data, data.design), np.ones(data.n_design))


def _mocks(rng, n, quantile_draw):
    q = quantile_draw(rng, n)
    return pd.DataFrame({"quantile_a": q, "truth_a": 0.0, "mean_a": rng.normal(size=n), "sd_a": 1.0,
                         "hpd_level": quantile_draw(rng, n), "n_flags": 0})


def test_weighted_calibration_equals_replicated_mocks():
    rng = np.random.default_rng(0)
    mocks = _mocks(rng, 40, lambda r, n: r.uniform(size=n))
    counts = rng.integers(1, 4, size=40)
    weighted = calibration_summary(mocks.assign(prior_weight=counts.astype(float)), ("a",))
    replicated = calibration_summary(mocks.loc[mocks.index.repeat(counts)].reset_index(drop=True), ("a",))
    for key in ("coverage",):
        assert weighted["quantities"]["a"][key] == pytest.approx(replicated["quantities"]["a"][key])
        assert weighted["quantities"]["joint"][key] == pytest.approx(replicated["quantities"]["joint"][key])
    assert weighted["quantities"]["a"]["mean_standardized_bias"] == pytest.approx(
        replicated["quantities"]["a"]["mean_standardized_bias"])
    assert weighted["effective_mocks"] == pytest.approx(counts.sum() ** 2 / np.sum(counts**2))
    assert weighted["weighting"] is not None and replicated["weighting"] is None


def test_a_design_drawn_from_the_prior_is_flagged(example_dir):
    """The weights assume an evenly spread design: a Latin hypercube passes, prior draws do not."""
    import dataclasses

    data = load_dataset(load_config(_non_uniform(example_dir, scale=False)))
    assert min(design_evenness(data).values()) > 1e-3  # the example's Latin hypercube
    drawn = Prior.from_parameters(data.parameters).sample(np.random.default_rng(0), 200)
    from_prior = dataclasses.replace(data, design=drawn, design_ids=tuple(f"p{i}" for i in range(200)))
    p_values = design_evenness(from_prior)
    assert p_values["theta_1"] < 1e-3
    rng = np.random.default_rng(1)
    mocks = _mocks(rng, 40, lambda r, n: r.uniform(size=n)).assign(prior_weight=rng.uniform(0.5, 2, 40))
    flags = calibration_summary(mocks, ("a",), p_values)["flags"]
    assert any("not spread evenly" in f and "theta_1" in f for f in flags)
    unweighted = calibration_summary(mocks.drop(columns="prior_weight"), ("a",), p_values)
    assert not any("not spread evenly" in f for f in unweighted["flags"])  # uniform priors: no assumption


def test_grid_designs_count_as_even(example_dir):
    """Repeated levels of a grid are tested once (a continuous KS test would reject the ties)."""
    import dataclasses

    data = load_dataset(load_config(_non_uniform(example_dir, scale=False)))
    levels = np.linspace(0.05, 0.95, 8)
    grid = np.array([(a, 2 * b) for a in levels for b in levels])
    gridded = dataclasses.replace(data, design=grid, design_ids=tuple(f"g{i}" for i in range(len(grid))))
    assert min(design_evenness(gridded).values()) > 0.5


def test_weighted_ks_corrects_a_non_uniform_sample():
    rng = np.random.default_rng(1)
    x = rng.beta(3, 3, size=400)  # not uniform...
    w = 1 / stats.beta(3, 3).pdf(x)  # ...but uniform after importance weighting
    assert stats.kstest(x, "uniform").pvalue < 1e-6
    assert _weighted_ks(x, w, w.sum() ** 2 / np.sum(w**2)) > 0.01
    same = rng.uniform(size=50)
    assert _weighted_ks(same, np.ones(50), 50) == pytest.approx(stats.kstest(same, "uniform").pvalue, rel=1e-6)


# ----------------------------------------------------------------------------- end to end


def test_run_and_closure_with_non_uniform_priors(example_dir, tmp_path):
    """A full run and a small closure study; the summary describes the priors and the weighting."""
    from bayesian_pocketknife.closure import run_closure
    from bayesian_pocketknife.runner import run_analysis

    path = _non_uniform(example_dir)

    def change(c):
        c["run"]["output_root"] = str(tmp_path / "results")
        c["emulator"]["settings"]["optimizer_restarts"] = 1
        c["inference"]["settings"].update(nwalkers=16, nsteps=600, discard=200, initialization="optimized",
                                          moves=[{"type": "de"}])
        c["predictions"] = {"posterior_draws": 50}
        c["sensitivity"] = {"samples": 512, "bootstrap": 20, "constraint_points": 50}
        c["closure"] = {"mocks": 8, "inference": {"nwalkers": 12, "nsteps": 800, "discard": 300}}

    edit_yaml(path, change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(path)
        closure = run_closure(path)
    assert record.status == "completed"
    samples = record.inference.flat_samples()
    assert samples[:, 2].min() > 0
    summary = (record.run_dir / "summary.md").read_text()
    assert "normal(mean 0.4, sd 0.15) truncated to [0, 1]" in summary
    assert "lognormal(median 1, sigma 0.05)" in summary
    bounds = pd.read_csv(record.run_dir / "sensitivity" / "sobol_bounds.csv")
    assert np.isfinite(bounds[["unit_lower", "unit_upper"]].to_numpy()).all()
    assert bounds.set_index("parameter").loc["norm", "upper"] == np.inf  # unbounded scale prior
    assert closure.status == "completed"
    mocks = pd.read_csv(closure.run_dir / "closure" / "mocks.csv")
    assert mocks["prior_weight"].std() > 0 and mocks["prior_weight"].mean() == pytest.approx(1)
    calibration = json.loads((closure.run_dir / "closure" / "calibration.json").read_text())
    assert calibration["effective_mocks"] < 8 and calibration["weighting"] is not None
    assert calibration["weighting"]["uneven_parameters"] == []
    assert "spread evenly over the prior's range" in (closure.run_dir / "summary.md").read_text()


@pytest.mark.parametrize("mean, sd", [(0.5, 1e3), (0.5, 1e6), (0.0, 1e5), (0.0, 1e6), (3e5, 1e6), (0.5, 1e9)])
def test_an_almost_flat_normal_prior_is_uniform(mean, sd):
    """scipy's variance of such a prior is a difference of nearly equal numbers: 8.9 instead of 0.29, or not a number."""
    flat, uniform = Distribution("normal", {"mean": mean, "sd": sd}, 0.0, 1.0), Distribution.uniform(0, 1)
    assert flat.sd == pytest.approx(uniform.sd, rel=1e-3) and flat.mean == pytest.approx(0.5, abs=1e-3)
    a, b = flat.search_bounds
    assert flat.search_spread == pytest.approx(b - a, rel=1e-3)
    problem = Problem(Prior(["t"], [flat]), Identity(), np.array([0.4]), np.array([[0.05**2]]))
    positions, info = optimized_start(problem, 16, np.random.default_rng(0))
    assert info["optima"][0]["position"]["t"] == pytest.approx(0.4, abs=1e-4)
    assert all(optimum["converged"] for optimum in info["optima"])
    assert positions[:, 0].std() < 0.05


def test_the_moments_agree_where_the_two_formulas_meet():
    for lower in (-1.0, 0.0, 2.0, 30.0):
        below, above = (Distribution("normal", {"mean": 0.0, "sd": 1.0}, lower, lower + width) for width in (0.00999, 0.01001))
        assert above.sd / below.sd == pytest.approx(0.01001 / 0.00999, rel=1e-4)
        assert above.mean - lower == pytest.approx((below.mean - lower) * 0.01001 / 0.00999, rel=1e-3)


def test_a_lognormal_prior_needs_no_bound():
    free = Distribution("lognormal", {"median": 1.0, "sigma": 0.1})
    assert free == LOGNORMAL and free.lower == 0.0 and not free.truncated


@pytest.mark.parametrize("kind, params", [
    ("normal", {"mean": 0, "sd": 1, "maximum": 2}), ("normal", {"mean": 0}), ("normal", {"mu": 0, "sigma": 1}),
    ("lognormal", {"mean": 1, "sd": 0.1}), ("uniform", {"minimum": 0, "maximum": 1}),
])
def test_unknown_or_missing_prior_parameters_are_refused(kind, params):
    with pytest.raises(ValueError, match="its bounds are the arguments lower and upper"):
        Distribution(kind, params, 0.0, 1.0)


def test_priors_do_not_share_the_callers_dict():
    settings = {"median": 1.0, "sigma": 0.05}
    first = Distribution("lognormal", settings)
    expected = first.logpdf(1.1)
    settings["median"] = 0.6
    second = Distribution("lognormal", settings)
    assert first.logpdf(1.1) == expected and first.describe() == "lognormal(median 1, sigma 0.05)"
    assert second.params["median"] == 0.6


def test_points_are_read_by_name_from_a_table():
    prior = Prior(["a", "b"], [TRUNCATED_NORMAL, LOGNORMAL])
    points = prior.sample(np.random.default_rng(3), 5)
    table = pd.DataFrame({"step": 1.0, "b": points[:, 1], "a": points[:, 0]})
    np.testing.assert_array_equal(prior.as_points(table), points)
    np.testing.assert_array_equal(prior.log_prob(table), prior.log_prob(points))
    with pytest.raises(PocketknifeError, match=r"lack parameter column\(s\) \['b'\]"):
        prior.log_prob(table[["a"]])
    for wrong in (np.zeros((5, 3)), np.zeros(3), np.zeros((2, 2, 2))):
        with pytest.raises(PocketknifeError, match=r"must have shape \(n_point, 2\)"):
            prior.log_prob(wrong)
    with pytest.raises(PocketknifeError, match=r"must have shape \(n_point, 1\)"):  # five points, not one
        Prior(["t"], [LOGNORMAL]).log_prob(np.linspace(0.8, 1.2, 5))
