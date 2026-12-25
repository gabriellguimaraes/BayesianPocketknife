from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bayesian_pocketknife.emulator import Prediction
from bayesian_pocketknife.errors import PocketknifeError
from bayesian_pocketknife.likelihood import Problem, UniformPrior, gaussian_loglike
from bayesian_pocketknife.predictive import _psd_sqrt, posterior_predictive


class QuadraticCovarianceStub:
    """mu(theta) = M theta + b with theta-dependent covariance; raises outside the allowed box."""

    def __init__(self, rng, m=4, p=2, box=(0.0, 1.0)):
        self.M = rng.normal(size=(m, p))
        self.b = rng.normal(size=m)
        self.B = rng.normal(size=(m, m)) * 0.1
        self.box = box
        self.calls = 0

    def predict(self, points):
        points = np.atleast_2d(points)
        if np.any(points < self.box[0]) or np.any(points > self.box[1]):
            raise AssertionError("emulator called outside the prior support")
        self.calls += 1
        mean = points @ self.M.T + self.b
        scale = 1.0 + (points**2).sum(axis=1)
        cov = scale[:, None, None] * (self.B @ self.B.T)[None]
        return Prediction(mean=mean, cov=cov, observable_ids=tuple(f"o{i}" for i in range(len(self.b))))


def test_gaussian_loglike_matches_scipy():
    rng = np.random.default_rng(0)
    n, m = 6, 5
    mean = rng.normal(size=(n, m))
    factors = rng.normal(size=(n, m, m))
    cov = factors @ np.swapaxes(factors, 1, 2) + 0.1 * np.eye(m)
    data = rng.normal(size=m)
    expected = [stats.multivariate_normal(mean[i], cov[i]).logpdf(data) for i in range(n)]
    np.testing.assert_allclose(gaussian_loglike(data, mean, cov), expected, rtol=1e-10)


def test_problem_combines_measurement_and_emulator_covariance():
    rng = np.random.default_rng(1)
    stub = QuadraticCovarianceStub(rng)
    prior = UniformPrior(["a", "b"], [0.0, 0.0], [1.0, 1.0])
    meas = np.diag(rng.uniform(0.1, 0.3, size=4) ** 2)
    data = rng.normal(size=4)
    problem = Problem(prior, stub, data, meas)
    theta = rng.uniform(size=(5, 2))
    pred = stub.predict(theta)
    expected = [stats.multivariate_normal(pred.mean[i], meas + pred.cov[i]).logpdf(data) for i in range(5)]
    np.testing.assert_allclose(problem.log_likelihood(theta), expected, rtol=1e-10)
    no_emu = Problem(prior, stub, data, meas, emulator_uncertainty=False)
    expected = [stats.multivariate_normal(pred.mean[i], meas).logpdf(data) for i in range(5)]
    np.testing.assert_allclose(no_emu.log_likelihood(theta), expected, rtol=1e-10)
    # Batch evaluation equals one-at-a-time evaluation.
    single = np.array([problem.log_likelihood(t)[0] for t in theta])
    np.testing.assert_allclose(problem.log_likelihood(theta), single, rtol=1e-12)


def test_out_of_support_points_skip_the_emulator():
    rng = np.random.default_rng(2)
    stub = QuadraticCovarianceStub(rng)
    prior = UniformPrior(["a", "b"], [0.0, 0.0], [1.0, 1.0])
    problem = Problem(prior, stub, rng.normal(size=4), np.eye(4))
    theta = np.array([[0.5, 0.5], [1.5, 0.5], [0.2, -0.1]])
    result = problem.log_posterior(theta)
    assert np.isfinite(result[0]) and np.all(result[1:] == -np.inf)
    assert problem.log_posterior(np.array([[2.0, 2.0]]))[0] == -np.inf
    assert stub.calls == 1


def test_uniform_prior_is_normalized():
    prior = UniformPrior(["a", "b"], [0.0, -1.0], [2.0, 3.0])
    assert prior.log_density == pytest.approx(-np.log(8.0))
    np.testing.assert_array_equal(prior.log_prob([[1.0, 0.0], [2.5, 0.0]]), [-np.log(8.0), -np.inf])
    samples = prior.sample(np.random.default_rng(0), 1000)
    assert prior.in_support(samples).all()
    np.testing.assert_allclose(prior.prior_transform([[0.5, 0.25]]), [[1.0, 0.0]])


def test_non_positive_definite_total_covariance_is_an_error():
    class Broken:
        def predict(self, points):
            n = np.atleast_2d(points).shape[0]
            return Prediction(mean=np.zeros((n, 2)), cov=np.tile(-10 * np.eye(2), (n, 1, 1)), observable_ids=("x", "y"))

    problem = Problem(UniformPrior(["a"], [0.0], [1.0]), Broken(), np.zeros(2), np.eye(2))
    with pytest.raises(PocketknifeError, match="not positive definite at theta"):
        problem.log_likelihood([[0.5]])


class Line:
    """y = a + b x at x = 0, 1, 2, as an emulator that knows its names."""

    parameter_names = ("a", "b")
    observable_ids = ("y0", "y1", "y2")

    def __init__(self, unit=(1.0, 1.0, 1.0)):
        self.unit = np.array(unit)

    def check_compatible(self, parameter_names, observable_ids):
        if tuple(parameter_names) != self.parameter_names or tuple(observable_ids) != self.observable_ids:
            raise PocketknifeError(f"not trained on {list(parameter_names)}, {list(observable_ids)}")

    def predict(self, points):
        points = np.atleast_2d(points)
        mean = points @ np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]) * self.unit
        cov = np.tile(np.diag((0.01 * self.unit) ** 2), (len(points), 1, 1))
        return Prediction(mean=mean, cov=cov, observable_ids=self.observable_ids)


AB = UniformPrior(["a", "b"], [0.0, 0.0], [1.0, 1.0])
DATA = np.array([0.1, 0.6, 1.2])


def test_the_emulators_names_are_always_compared():
    with pytest.raises(PocketknifeError, match=r"not trained on \['b', 'a'\]"):
        Problem(UniformPrior(["b", "a"], [0.0, 0.0], [1.0, 1.0]), Line(), DATA, 0.01 * np.eye(3))
    with pytest.raises(PocketknifeError, match="not trained on"):
        Problem(AB, Line(), DATA, 0.01 * np.eye(3), observable_ids=["y1", "y0", "y2"])
    Problem(AB, Line(), DATA, 0.01 * np.eye(3), observable_ids=["y0", "y1", "y2"])
    with pytest.raises(PocketknifeError, match="3 values for 2 observable_ids"):
        Problem(AB, Line(), DATA, 0.01 * np.eye(3), observable_ids=["y0", "y1"])


def test_the_number_of_observables_must_agree():
    """NumPy would compare one value with every prediction."""
    problem = Problem(AB, Line(), DATA[:1], np.array([[0.01]]))
    with pytest.raises(PocketknifeError, match="1 measured values"):
        problem.log_posterior([[0.5, 0.5]])


@pytest.mark.parametrize("cov, message", [
    (np.triu(0.01 * (np.eye(3) + 0.5)), "not symmetric"),
    (0.01 * np.ones((3, 3)), "not positive definite"),
    (np.diag([0.01, 0.01, np.nan]), "not finite"),
    (np.diag([0.01, 0.01, 0.0]), "must be positive"),
    (0.01 * np.eye(2), r"shape \(2, 2\), expected \(3, 3\)"),
])
def test_a_measurement_covariance_from_python_is_checked(cov, message):
    with pytest.raises(PocketknifeError, match=message):
        Problem(AB, Line(), DATA, cov)


def test_changing_the_callers_arrays_does_not_change_the_problem():
    data, cov = DATA.copy(), 0.01 * np.eye(3)
    problem = Problem(AB, Line(), data, cov)
    before = problem.log_posterior([[0.2, 0.5]])
    data += 1.0
    cov *= 4.0
    np.testing.assert_array_equal(problem.log_posterior([[0.2, 0.5]]), before)


def test_points_from_a_table_go_by_name():
    problem = Problem(AB, Line(), DATA, 0.01 * np.eye(3))
    table = pd.DataFrame({"step": [7.0, 8.0], "b": [0.5, 0.4], "a": [0.1, 0.2]})
    points = table[["a", "b"]].to_numpy()
    np.testing.assert_array_equal(problem.predict(table).mean, problem.predict(points).mean)
    np.testing.assert_array_equal(problem.log_posterior(table), problem.log_posterior(points))
    np.testing.assert_array_equal(problem.log_likelihood(table), problem.log_likelihood(points))


def test_the_units_of_the_observables_do_not_matter():
    """Cross sections in cm^2 beside yields: the solver's pivots must not depend on the size of the numbers."""
    corr = 0.7 * np.eye(3) + 0.3
    theta = np.random.default_rng(0).uniform(size=(6, 2))
    same = Problem(AB, Line(), DATA, 0.01 * corr).log_likelihood(theta)
    for unit in ([1e-26, 1.0, 1.0], [1e-26, 1.0, 1e12], [1e20, 1e-20, 1.0]):
        unit = np.array(unit)
        problem = Problem(AB, Line(unit), DATA * unit, 0.01 * corr * np.outer(unit, unit))
        np.testing.assert_allclose(problem.log_likelihood(theta), same - np.log(unit).sum(), rtol=1e-9)


def test_the_predictive_is_accurate_for_every_observable():
    """An observable that is many decades larger must not widen the bands of the others."""
    problem = Problem(AB, Line([1.0, 1e12, 1.0]), DATA * [1.0, 1e12, 1.0], 0.01 * np.diag([1.0, 1e24, 1.0]))
    samples = np.tile([[0.1, 0.5]], (4000, 1))
    predictive = posterior_predictive(problem, samples, 4000, np.random.default_rng(1), Line.observable_ids)
    for ids in (Line.observable_ids[1:], (*Line.observable_ids, "z")):  # the draws would go to the wrong observables
        with pytest.raises(PocketknifeError, match="must name all of them"):
            posterior_predictive(problem, samples, 10, np.random.default_rng(1), ids)
    np.testing.assert_allclose(predictive.draws["latent"].std(axis=0), 0.01 * np.array([1.0, 1e12, 1.0]), rtol=0.05)
    table = pd.DataFrame(samples, columns=["a", "b"])
    again = posterior_predictive(problem, table, 4000, np.random.default_rng(1), Line.observable_ids)
    np.testing.assert_array_equal(again.draws["replicate"], predictive.draws["replicate"])


def test_a_square_root_reproduces_the_covariance():
    rng = np.random.default_rng(2)
    factor = rng.normal(size=(5, 6, 2)) * np.array([1.0, 1e-8, 1e6, 1.0, 1e3, 0.0])[None, :, None]  # rank 2, one row zero
    cov = factor @ np.swapaxes(factor, 1, 2)
    root = _psd_sqrt(cov)
    size = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    np.testing.assert_allclose(root @ np.swapaxes(root, 1, 2) / np.where(size > 0, size, 1)[:, :, None]
                               / np.where(size > 0, size, 1)[:, None, :],
                               cov / np.where(size > 0, size, 1)[:, :, None] / np.where(size > 0, size, 1)[:, None, :],
                               atol=1e-12)
