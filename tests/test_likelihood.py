from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bayesian_pocketknife.emulator import Prediction
from bayesian_pocketknife.errors import PocketknifeError
from bayesian_pocketknife.likelihood import Problem, UniformPrior, gaussian_loglike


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
