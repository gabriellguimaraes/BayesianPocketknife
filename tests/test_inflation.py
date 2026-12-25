"""Emulator-covariance inflation measured along the parameter directions."""

from __future__ import annotations

import dataclasses
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import block_diag

from bayesian_pocketknife.closure import LEVELS, linear_check, run_closure
from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import load_dataset, read_saved_table
from bayesian_pocketknife.emulator import PCAGPEmulator
from bayesian_pocketknife.errors import ConfigError, PocketknifeWarning
from bayesian_pocketknife.likelihood import Problem, UniformPrior, gaussian_loglike
from bayesian_pocketknife.runner import _restore, run_analysis
from bayesian_pocketknife.sensitivity import linearized_constraints
from bayesian_pocketknife.validation import (
    DirectionTerms,
    _inflation_metrics,
    _prediction_jacobian,
    applied_emulator_inflation,
    cross_validate,
    direction_chi2,
    factor_interval,
    inflation_limit,
    inflation_text,
    interval_text,
    solve_inflation,
    whitened_svd,
)

from .conftest import EXAMPLE, edit_yaml
from .test_closure import FAST
from .test_design_noise import CRN
from .test_pipeline import _small_budget
from .test_scale_parameters import COV, MEAS, Stub


def _terms(rng, n, factor, m=6, p=2, noise=False):
    """Points whose residuals have covariance factor * S + N: the emulator understates its error by ``factor``."""
    C = np.diag(rng.uniform(0.5, 1.5, m))
    terms = []
    for _ in range(n):
        B = rng.standard_normal((m, m)) / np.sqrt(m)
        S = B @ B.T + 0.05 * np.eye(m)
        N = np.diag(rng.uniform(0.1, 0.3, m)) if noise else None
        cov = factor * S + (0.0 if N is None else N)
        residual = np.linalg.cholesky(cov) @ rng.standard_normal(m)
        terms.append(DirectionTerms(residual=residual, emulator_cov=S, other_cov=N,
                                    jacobian=rng.standard_normal((m, p))))
    return terms, C


# ----------------------------------------------------------------------------- the statistic


def test_direction_chi2_is_the_projection_on_the_parameter_directions():
    terms, C = _terms(np.random.default_rng(0), 1, 1.0, noise=True)
    t, a = terms[0], 1.7
    Si = np.linalg.inv(C + a * t.emulator_cov + t.other_cov)
    J = t.jacobian
    Pi = Si @ J @ np.linalg.inv(J.T @ Si @ J) @ J.T @ Si
    out = direction_chi2(t, C, a)
    assert out["observed"] == pytest.approx(t.residual @ Pi @ t.residual, rel=1e-10)
    assert out["expected"] == pytest.approx(np.trace(Pi @ (a * t.emulator_cov + t.other_cov)), rel=1e-10)
    assert out["expected_emulator"] == pytest.approx(np.trace(Pi @ (a * t.emulator_cov)), rel=1e-10)
    assert out["rank"] == 2


def test_parameters_the_prediction_ignores_add_no_direction():
    terms, C = _terms(np.random.default_rng(1), 1, 1.0, p=3)
    t = terms[0]
    J = t.jacobian.copy()
    J[:, 1] = 0.0
    assert direction_chi2(DirectionTerms(t.residual, t.emulator_cov, None, J), C, 1.0)["rank"] == 2
    none = direction_chi2(DirectionTerms(t.residual, t.emulator_cov, None, np.zeros_like(J)), C, 1.0)
    assert none["rank"] == 0 and none["observed"] == 0.0 and none["expected"] == 0.0


@pytest.mark.parametrize("factor, noise", [(1.0, False), (2.0, False), (0.5, True), (3.0, True)])
def test_a_known_factor_is_recovered(factor, noise):
    terms, C = _terms(np.random.default_rng(int(10 * factor) + noise), 800, factor, noise=noise)
    assert solve_inflation(terms, C) == pytest.approx(factor, rel=0.15)


def test_no_emulator_covariance_no_factor():
    terms, C = _terms(np.random.default_rng(2), 20, 1.0)
    flat = [DirectionTerms(t.residual, np.zeros_like(t.emulator_cov), None, t.jacobian) for t in terms]
    assert solve_inflation(flat, C) is None and solve_inflation([], C) is None


def test_applied_factor():
    assert applied_emulator_inflation("none", None) == 1.0
    assert applied_emulator_inflation(1.5, None) == 1.5
    for estimate, applied in ((0.8, 1.0), (1.3, 1.3), (None, 1.0)):
        assert applied_emulator_inflation("cross_validated", {"emulator_inflation": {"factor": estimate}}) == applied
    with pytest.raises(ConfigError, match="no cross-validation"):
        applied_emulator_inflation("cross_validated", None)


def test_an_understated_emulator_error_warns_unless_inflated():
    terms, C = _terms(np.random.default_rng(3), 300, 3.0)
    folds = np.arange(300) % 5
    warned = _inflation_metrics(terms, folds, C, 5, True, "none", 100, 2)
    assert warned["factor"] > 2 and warned["excess_z"] > 3 and "warning" in warned and warned["applied"] == 1.0
    assert len(warned["per_fold"]) == 5 and 0 < warned["factor_se"] < 1
    applied = _inflation_metrics(terms, folds, C, 5, True, "cross_validated", 100, 2)
    assert "warning" not in applied and applied["applied"] == pytest.approx(applied["factor"])
    off = _inflation_metrics(terms, folds, C, 5, False, "none", 100, 2)
    assert off["factor"] is None and off["applied"] == 1.0 and "not estimated" in off["note"]


def test_a_factor_from_few_runs_per_parameter_is_called_rough():
    terms, C = _terms(np.random.default_rng(3), 300, 3.0)
    folds = np.arange(300) % 5
    for n_runs, few in ((19, True), (20, False)):  # 10 per parameter
        result = _inflation_metrics(terms, folds, C, 5, True, "none", n_runs, 2)
        assert ("rough estimate" in result["note"]) == few and ("rough estimate" in result["warning"]) == few
        assert result["runs_per_parameter"] == n_runs / 2


# ----------------------------------------------------------------------------- cross-validation


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(load_config(EXAMPLE / "config.yaml"))


def _cv(dataset, config_path=EXAMPLE / "config.yaml", **kwargs):
    settings = load_config(config_path).emulator.settings.model_copy(update={"optimizer_restarts": 1})
    args = dict(folds=5, split_seed=3, fit_seed=4, measurement_cov=dataset.measurement_cov)
    args.update(kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics, _ = cross_validate(dataset.training_data(), settings, **args)
    return metrics, [str(w.message) for w in caught if issubclass(w.category, PocketknifeWarning)]


def test_cross_validation_estimates_the_factor(dataset):
    metrics, caught = _cv(dataset)
    inflation = metrics["emulator_inflation"]
    assert inflation["n_points"] == 50 and inflation["directions_per_point"] == 2
    assert len(inflation["per_fold"]) == 5 and inflation["factor_se"] > 0
    assert 0.3 < inflation["factor"] < 3 and inflation["applied"] == 1.0 and inflation["setting"] == "none"
    assert "shared_noise" not in inflation
    assert not caught
    scaled, _ = _cv(dataset, scale_powers={"norm": np.ones(dataset.n_observable)})
    assert scaled["emulator_inflation"]["directions_per_point"] == 3
    again, _ = _cv(dataset, inflation="cross_validated")
    assert again["emulator_inflation"]["factor"] == inflation["factor"]
    assert again["emulator_inflation"]["applied"] == max(1.0, inflation["factor"])


def test_the_jacobian_is_the_derivative_of_the_emulator_mean(dataset):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = PCAGPEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=1), seed=1)
        emulator.fit(dataset.training_data())
    X = dataset.design[:4]
    mean = emulator.predict(X).mean
    powers = np.linspace(0.5, 2.0, dataset.n_observable)
    J = _prediction_jacobian(emulator, X, None, mean, {"norm": powers})
    assert J.shape == (4, dataset.n_observable, 3)
    lower, upper = emulator.training_bounds
    for j in range(2):
        h = np.zeros(2)
        h[j] = 1e-3 * (upper[j] - lower[j])
        slope = (emulator.predict(X + h).mean - emulator.predict(X - h).mean) / 2e-3  # per training range
        np.testing.assert_allclose(J[:, :, j], slope, rtol=1e-4, atol=1e-6 * np.abs(slope).max())
    np.testing.assert_allclose(J[:, :, 2], powers * mean)


def test_shared_noise_cross_validation_inflates_the_noisy_value_prediction():
    """With training noise correlated between design points the prediction is of the noisy value,
    and its whole covariance is inflated; the Jacobian is taken with the noise factor fixed."""
    crn = load_dataset(load_config(CRN / "config.yaml"))
    metrics, _ = _cv(crn, CRN / "config.yaml")
    inflation = metrics["emulator_inflation"]
    assert inflation["factor"] is not None and inflation["directions_per_point"] == crn.n_parameter
    split = inflation["shared_noise"]
    for key in ("noise_model_share_targets", "noise_model_share_latent"):
        assert 0 < split[key] < 1
    a = split["factor_if_noise_model_exact"]
    assert a is not None and split["factor_se_if_noise_model_exact"] > 0
    assert split["effective_latent_factor_if_noise_model_exact"] == pytest.approx(
        1 + (a - 1) * (1 - split["noise_model_share_latent"]))
    data = crn.training_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = PCAGPEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=1,
                                               training_noise="design_correlated_standard_errors"), seed=1)
        emulator.fit(data.subset(list(data.design_ids[5:])))
    factor = np.asarray(data.output_noise_factor[:3])
    prediction = emulator.predict(data.design[:3], noise_factor=factor)
    u, _ = emulator.predict_components(data.design[:3], factor)
    np.testing.assert_allclose(emulator.outputs_from_components(u), prediction.mean, rtol=1e-10, atol=1e-12)


# ----------------------------------------------------------------------------- likelihood, configuration


def test_problem_multiplies_the_emulator_covariance():
    stub = Stub(COV)
    prior = UniformPrior(["lam", "a", "mu"], (0.5, 0.0, 0.5), (2.0, 1.0, 2.0))
    powers = {"lam": np.array([0.0, 1.0, -1.0]), "mu": np.array([2.0, 0.0, 0.0])}
    data = np.array([0.5, 1.2, 0.4])
    plain = Problem(prior, stub, data, MEAS, scale_powers=powers)
    inflated = Problem(prior, stub, data, MEAS, scale_powers=powers, emulator_inflation=2.5)
    theta = np.array([[1.3, 0.4, 0.9], [0.7, 0.2, 1.5]])
    np.testing.assert_allclose(inflated.predict(theta).cov, 2.5 * plain.predict(theta).cov)
    np.testing.assert_allclose(inflated.predict(theta).mean, plain.predict(theta).mean)
    prediction = inflated.predict(theta)
    np.testing.assert_allclose(inflated.log_likelihood(theta),
                               gaussian_loglike(data, prediction.mean, MEAS + prediction.cov))
    with pytest.raises(ValueError, match="needs the emulator uncertainty"):
        Problem(prior, stub, data, MEAS, scale_powers=powers, emulator_uncertainty=False, emulator_inflation=2.0)
    with pytest.raises(ValueError, match="positive finite"):
        Problem(prior, stub, data, MEAS, scale_powers=powers, emulator_inflation=0.0)


@pytest.mark.parametrize("change, message", [
    (lambda c: c["likelihood"].update(emulator_inflation=0.9), "greater than or equal to 1"),
    (lambda c: c["likelihood"].update(emulator_inflation="auto"), "emulator_inflation"),
    (lambda c: c["likelihood"].update(emulator_inflation=1.5, emulator_uncertainty=False),
     "emulator_uncertainty: false leaves out"),
    (lambda c: (c["likelihood"].update(emulator_inflation="cross_validated"),
                c["validation"].update(cross_validation_folds=None)), "cross_validation_folds is null"),
])
def test_invalid_settings_are_rejected(example_dir, change, message):
    edit_yaml(example_dir / "config.yaml", change)
    with pytest.raises(ConfigError, match=message):
        load_config(example_dir / "config.yaml")


def test_linearized_constraints_use_the_factor(dataset):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = PCAGPEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=1), seed=1)
        emulator.fit(dataset.training_data())
    points = dataset.design[:12]

    def sd(factor):
        table = linearized_constraints(dataset, emulator, points, True, False, emulator_inflation=factor)
        return table[(table["kind"] == "all")].set_index("parameter")["sd"]

    assert (sd(4.0) > sd(1.0)).all()


# ----------------------------------------------------------------------------- runs and closure


def test_run_applies_and_resumes_with_the_cross_validated_factor(example_dir, tmp_path):
    path = _small_budget(example_dir / "config.yaml", tmp_path / "results")
    edit_yaml(path, lambda c: c["likelihood"].update(emulator_inflation="cross_validated"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(path)
    estimate = record.validation.metrics["cross_validation"]["emulator_inflation"]
    assert record.problem.emulator_inflation == max(1.0, estimate["factor"]) == estimate["applied"]
    saved = json.loads((record.run_dir / "validation" / "metrics.json").read_text())
    assert saved["cross_validation"]["emulator_inflation"]["applied"] == estimate["applied"]
    summary = (record.run_dir / "summary.md").read_text()
    assert "Applied in the likelihood" in summary and "likelihood.emulator_inflation" in summary
    info = json.loads((record.run_dir / "sensitivity" / "info.json").read_text())
    assert info["emulator_inflation"] == estimate["applied"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        provenance = json.loads((record.run_dir / "provenance.json").read_text())
        restored = _restore(record.run_dir, provenance, "now")
    from bayesian_pocketknife.runner import _build_problem

    assert _build_problem(restored).emulator_inflation == record.problem.emulator_inflation


def test_a_fixed_factor_widens_the_likelihood(example_dir, tmp_path):
    path = _small_budget(example_dir / "config.yaml", tmp_path / "results")
    edit_yaml(path, lambda c: c["likelihood"].update(emulator_inflation=3.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(path)
    assert record.problem.emulator_inflation == 3.0
    assert "multiplies the emulator covariance by 3" in (record.run_dir / "summary.md").read_text()


def test_closure_estimates_each_mock_emulators_own_factor(example_dir, tmp_path):
    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["closure"] = {"mocks": 5, "inference": dict(FAST)}
        config["likelihood"]["emulator_inflation"] = "cross_validated"

    edit_yaml(example_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_closure(example_dir / "config.yaml")
    info = json.loads((record.run_dir / "closure" / "emulator_inflation.json").read_text())
    assert info["setting"] == "cross_validated" and len(info["emulators"]) == 5
    estimates = {e["fold"]: e for e in info["emulators"]}
    assert all(e["applied"] == max(1.0, e["estimate"]) for e in estimates.values())
    assert len({e["estimate"] for e in estimates.values()}) == 5  # one nested cross-validation per fold
    mocks = read_saved_table(record.run_dir / "closure" / "mocks.csv")
    assert (mocks["emulator_inflation"] == mocks["fold"].map(lambda k: estimates[k]["applied"])).all()
    summary = (record.run_dir / "summary.md").read_text()
    assert "cross-validated factor" in summary and "## Linear check" in summary
    linear = json.loads((record.run_dir / "closure" / "calibration.json").read_text())["linear"]
    assert set(linear["parameters"]) == {"theta_1", "theta_2"}
    assert set(linear["joint"]["coverage_linear_measurement_averaged"]) == {str(level) for level in LEVELS}


def test_closure_with_too_few_points_for_the_nested_cross_validation(example_dir, tmp_path):
    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["closure"] = {"mocks": 5, "folds": 5, "inference": dict(FAST)}
        config["likelihood"]["emulator_inflation"] = "cross_validated"
        config["validation"]["cross_validation_folds"] = 45

    edit_yaml(example_dir / "config.yaml", change)
    with pytest.raises(ConfigError, match="each mock emulator estimates its factor"):
        run_closure(example_dir / "config.yaml")


# ----------------------------------------------------------------------------- the closure's linear check


def _linear_setup(cov, error, truth=(1.3, 0.4, 0.9)):
    """The scale-parameter stub problem at a truth, its simulated values off the prediction by ``error``."""
    stub = Stub(cov)
    prior = UniformPrior(["lam", "a", "mu"], (0.5, 0.0, 0.5), (2.0, 1.0, 2.0))
    powers = {"lam": np.array([0.0, 1.0, -1.0]), "mu": np.array([2.0, 0.0, 0.0])}
    dataset = SimpleNamespace(parameter_names=prior.names, measurement_cov=MEAS,
                              parameters=[SimpleNamespace(prior=d) for d in prior.distributions])
    truth = np.array(truth, dtype=float)
    lam, a, mu = truth
    factors = np.array([mu**2, lam, 1 / lam])
    simulated = stub.predict([[a]]).mean[0] + error / factors
    draw = np.linalg.cholesky(MEAS) @ np.random.default_rng(5).standard_normal(3)
    problem = Problem(prior, stub, factors * simulated + draw, MEAS, scale_powers=powers)
    J = np.array([[0.0, mu**2, 2 * a * mu], [2 * a, 2 * lam, 0.0], [-(1 - a) / lam**2, -1 / lam, 0.0]])
    return problem, dataset, truth, simulated, draw, factors, J


def test_linear_check_steps_a_scale_parameter_inside_its_support():
    """A wide scale prior (lognormal, sigma 3: central 95 % width ~360) and a truth below the width-based
    step: the step stays positive and the Jacobian is the exact one."""
    from scipy import stats

    from bayesian_pocketknife.closure import _linearized

    problem, dataset, truth, _, _, _, J = _linear_setup(COV, np.zeros(3), truth=(0.02, 0.4, 0.9))
    dataset.parameters[0] = SimpleNamespace(prior=stats.lognorm(s=3.0))
    lin = _linearized(problem, dataset, truth)
    assert np.all(np.isfinite(lin.fisher)) and np.all(np.isfinite(lin.estimator))
    np.testing.assert_allclose(lin.fisher, J.T @ np.linalg.inv(lin.sigma) @ J, rtol=1e-6)


def test_linear_check_algebra():
    error = np.array([0.03, -0.05, 0.02])
    problem, dataset, truth, simulated, draw, factors, J = _linear_setup(COV, error)
    out = linear_check(problem, dataset, truth, simulated, np.random.default_rng(0))
    S = problem.predict(truth[None]).cov[0]
    Si = np.linalg.inv(MEAS + S)
    P = np.linalg.inv(J.T @ Si @ J)
    A = P @ J.T @ Si
    d_model, d_meas = A @ error, A @ draw
    v_model = np.diag(A @ S @ A.T)
    for j, name in enumerate(("lam", "a", "mu")):
        assert out[f"linear_z_{name}"] == pytest.approx((d_model[j] + d_meas[j]) / np.sqrt(P[j, j]), rel=1e-5)
        assert out[f"linear_model_z_{name}"] == pytest.approx(d_model[j] / np.sqrt(v_model[j]), rel=1e-5)
        assert out[f"linear_model_share_{name}"] == pytest.approx(v_model[j] / P[j, j], rel=1e-5)
        assert out[f"linear_z2_averaged_{name}"] == pytest.approx(1 - v_model[j] / P[j, j] + d_model[j] ** 2 / P[j, j],
                                                                 rel=1e-5)
    total = d_model + d_meas
    assert out["linear_rank"] == 3
    assert out["linear_joint_chi2"] == pytest.approx(total @ np.linalg.inv(P) @ total, rel=1e-5)


def test_with_an_exact_emulator_only_the_measurement_draw_is_left():
    problem, dataset, truth, simulated, _, _, _ = _linear_setup(np.zeros((3, 3)), np.zeros(3))
    out = linear_check(problem, dataset, truth, simulated, np.random.default_rng(1))
    for name in ("lam", "a", "mu"):
        assert out[f"linear_model_share_{name}"] == pytest.approx(0.0, abs=1e-12)
        assert out[f"linear_z2_averaged_{name}"] == pytest.approx(1.0)
        assert np.isnan(out[f"linear_model_z_{name}"])
    for level in LEVELS:
        assert out[f"linear_joint_coverage_{level}"] == pytest.approx(level, abs=0.035)


# ----------------------------------------------------------------------------- limits, units, names


def test_a_factor_beyond_the_search_is_reported_as_a_limit():
    C = 0.01 * np.eye(3)
    big = [DirectionTerms(np.full(3, 5.0), 1e-3 * np.eye(3), None, np.eye(3)) for _ in range(10)]
    small = [DirectionTerms(np.zeros(3), np.eye(3), None, np.eye(3)) for _ in range(10)]
    folds = np.arange(10) % 5
    assert inflation_limit(solve_inflation(big, C)) == "upper" and inflation_limit(solve_inflation(small, C)) == "lower"
    assert inflation_text(100.0) == "at least 100" and inflation_text(0.01, ".2f") == "at most 0.01"
    assert inflation_text(1.234, ".2f") == "1.23" and inflation_text(None) == inflation_text(np.nan) == "no estimate"
    assert interval_text(0.01, 3.456) == "<0.01 to 3.46" and interval_text(2.0, 100.0) == "2.00 to >100"
    for setting in ("none", "cross_validated"):
        result = _inflation_metrics(big, folds, C, 5, True, setting, 100, 2)
        assert result["factor_at_limit"] == "upper" and result["factor_se"] is None
        assert "at least 100" in result["warning"]
    result = _inflation_metrics(small, folds, C, 5, True, "cross_validated", 100, 2)
    assert result["factor_at_limit"] == "lower" and result["applied"] == 1.0 and "warning" not in result
    ordinary, C = _terms(np.random.default_rng(3), 100, 3.0)
    assert "factor_at_limit" not in _inflation_metrics(ordinary, np.arange(100) % 5, C, 5, True, "none", 100, 2)


def test_the_factor_does_not_depend_on_the_parameters_units(dataset):
    training = dataset.training_data().subset(list(dataset.design_ids)[:15])
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=0)
    results = []
    for unit in (1.0, 1e9):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics, _ = cross_validate(dataclasses.replace(training, design=training.design * [unit, 1.0]), settings,
                                        folds=3, split_seed=1, fit_seed=2, measurement_cov=dataset.measurement_cov)
        results.append(metrics["emulator_inflation"])
    assert results[0]["directions_per_point"] == results[1]["directions_per_point"] == 2
    assert results[1]["factor"] == pytest.approx(results[0]["factor"], rel=1e-3)


def test_whitened_svd_of_many_rank_deficient_blocks():
    """Fewer components than parameters at many points at once: NumPy's SVD (gesdd) can fail to converge here."""
    from scipy.linalg import block_diag

    rng = np.random.default_rng(0)
    J = block_diag(*[rng.normal(size=(12, 3)) @ rng.normal(size=(3, 4)) for _ in range(20)])
    L = np.diag(rng.uniform(0.5, 2.0, 240))
    U, s, Vt = whitened_svd(L, J)
    assert len(s) == 60
    np.testing.assert_allclose((U * s) @ Vt, np.linalg.solve(L, J), atol=1e-10)
    assert whitened_svd(L, np.zeros_like(J))[0].shape == (240, 0)


class _LinearProblem:
    """A linear prediction in parameters of any units, with a constant emulator covariance."""

    def __init__(self, J, units, S, C, data):
        self.J, self.S, self.measurement_cov, self.data = J / units, S, C, data
        self.scale_index = np.array([], dtype=int)

    def predict(self, theta):
        mean = np.atleast_2d(theta) @ self.J.T
        return SimpleNamespace(mean=mean, cov=np.repeat(self.S[None], len(mean), axis=0))

    def scale_factors(self, theta):
        return np.ones((len(theta), len(self.data)))


def test_the_linear_check_does_not_depend_on_units_and_keeps_similar_names_apart():
    """Parameters `x` and `model_x` once shared the column linear_z_model_x; two units 1e9 apart once left one
    direction of two."""
    rng = np.random.default_rng(1)
    J, truth, C = rng.normal(size=(5, 2)), np.array([0.3, 0.6]), 0.01 * np.eye(5)
    names, simulated = ("x", "model_x"), J @ truth + 0.05 * rng.normal(size=5)
    results = []
    for units in (np.ones(2), np.array([1e9, 1.0])):
        problem = _LinearProblem(J, units, 0.002 * np.eye(5), C, simulated + 0.05)
        parameters = [SimpleNamespace(prior=SimpleNamespace(ppf=lambda q, u=u: q * u)) for u in units]
        data = SimpleNamespace(parameters=parameters, parameter_names=names, measurement_cov=C)
        results.append(linear_check(problem, data, truth * units, simulated, np.random.default_rng(0)))
    assert results[0]["linear_rank"] == results[1]["linear_rank"] == 2
    columns = {f"linear_{kind}_{name}" for kind in ("z", "model_z", "model_share", "z2_averaged") for name in names}
    assert len(columns) == 8 and columns <= set(results[0])
    for key in columns:
        assert results[1][key] == pytest.approx(results[0][key], rel=1e-6)
    assert results[0]["linear_model_z_x"] != pytest.approx(results[0]["linear_z_model_x"], rel=1e-3)


def _few_noisy_terms(seed, n):
    """``n`` points with the emulator covariance along one direction and noise in all: what lies outside it (as a scale
    parameter's direction can) does not shrink with the factor, and can bend the excess up again."""
    rng = np.random.default_rng(seed)
    C, terms = np.diag(rng.uniform(0.05, 0.2, 4)), []
    for _ in range(n):
        B = rng.standard_normal((4, 1))
        S, N = B @ B.T, np.diag(rng.uniform(0.1, 0.5, 4))
        terms.append(DirectionTerms(np.linalg.cholesky(S + N) @ rng.standard_normal(4), S, N, rng.standard_normal((4, 2))))
    return terms, C


def _excess_curve(terms, C, factors):
    parts = [[direction_chi2(t, C, a) for t in terms] for a in factors]
    excess = np.array([sum(p["observed"] - p["expected"] for p in row) for row in parts])
    return excess, excess / np.sqrt([sum(p["variance"] for p in row) for row in parts])


@pytest.mark.parametrize("seed, factor", [(0, 0.185), (41, 0.357), (132, 0.045)])
def test_the_factor_is_the_solution_on_the_side_that_the_excess_at_1_points_to(seed, factor):
    """The excess is positive at both ends of the range here: a search between them ends at 100."""
    terms, C = _few_noisy_terms(seed, 3)
    excess, _ = _excess_curve(terms, C, [0.01, 1.0, 100.0])
    assert excess[0] > 0 > excess[1] and excess[2] > 0
    assert solve_inflation(terms, C) == pytest.approx(factor, abs=0.001)
    near, _ = _excess_curve(terms, C, [0.98 * factor, 1.02 * factor])
    assert near[0] > 0 > near[1]


def test_an_excess_that_no_factor_removes_is_no_estimate_unless_significant():
    terms, C = _few_noisy_terms(56, 3)
    assert solve_inflation(terms, C) == 100.0
    result = _inflation_metrics(terms, np.arange(3), C, 3, True, "cross_validated", 100, 2)
    assert 0 < result["excess_z"] < 1
    assert result["factor"] is None and result["factor_se"] is None and result["applied"] == 1.0
    assert "factor_at_limit" not in result and "warning" not in result
    assert "no factor up to 100 makes the errors as large as expected" in result["note"]
    larger = [dataclasses.replace(t, residual=20 * t.residual) for t in terms]
    result = _inflation_metrics(larger, np.arange(3), C, 3, True, "cross_validated", 100, 2)
    assert result["factor"] == result["applied"] == 100.0 and "at least 100" in result["warning"]


@pytest.mark.parametrize("n", [1, 3, 10])
def test_the_factor_interval_holds_the_factors_consistent_with_the_errors(n):
    factors = np.geomspace(0.01, 100, 41)
    for seed in range(12):
        terms, C = _few_noisy_terms(seed, n)
        joint = DirectionTerms(np.concatenate([t.residual for t in terms]), block_diag(*[t.emulator_cov for t in terms]),
                               block_diag(*[t.other_cov for t in terms]), block_diag(*[t.jacobian for t in terms]))
        interval = factor_interval(joint, np.kron(np.eye(n), C))
        _, z = _excess_curve(terms, C, factors)
        inside = (factors >= interval["lower"]) & (factors <= interval["upper"])
        if np.any(np.abs(z) < 1.96):
            assert np.all(np.abs(z[inside]) < 1.97), seed
            for name, step in (("lower", 1 / 1.05), ("upper", 1.05)):
                if not interval[f"{name}_at_bracket_edge"]:
                    assert abs(_excess_curve(terms, C, [step * interval[name]])[1][0]) > 1.95, (seed, name)
        else:
            assert interval["lower"] == interval["upper"]


def test_the_factor_s_error_is_null_without_the_emulator_covariance():
    result = _inflation_metrics([], np.array([]), np.eye(2), 5, False, "none", 100, 2)
    assert result["factor"] is None and result["factor_se"] is None and result["applied"] == 1.0
