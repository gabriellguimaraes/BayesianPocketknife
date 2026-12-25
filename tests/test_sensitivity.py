"""Sensitivity analysis: Sobol indices (SALib) and observable constraints."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from bayesian_pocketknife.cli import main
from bayesian_pocketknife.config import SensitivityConfig, load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator, Prediction
from bayesian_pocketknife.sensitivity import (
    analyse,
    linearized_constraints,
    observable_groups,
    run_sensitivity,
    sobol_analysis,
)

from .conftest import EXAMPLE, edit_yaml
from .test_scale_parameters import _add_scale


class LinearEmulator:
    """y = x B^T + c with negligible variance; components = the inputs."""

    def __init__(self, B, lower, upper, var=1e-12):
        self.B, self.lower, self.upper, self.var = np.asarray(B, float), np.asarray(lower), np.asarray(upper), var
        self.c = np.linspace(1.0, 2.0, self.B.shape[0])

    @property
    def training_bounds(self):
        return self.lower, self.upper

    def predict_components(self, x):
        x = np.atleast_2d(x)
        return x.copy(), np.zeros_like(x)

    def predict_marginal(self, x):
        mean = np.atleast_2d(x) @ self.B.T + self.c
        return mean, np.full_like(mean, self.var)

    def predict(self, x):
        mean, var = self.predict_marginal(x)
        cov = np.zeros(mean.shape + (mean.shape[1],))
        cov[:, np.arange(mean.shape[1]), np.arange(mean.shape[1])] = var
        return Prediction(mean=mean, cov=cov, observable_ids=tuple(f"o{i}" for i in range(mean.shape[1])))


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(load_config(EXAMPLE / "config.yaml"))


def _settings(**kwargs):
    return SensitivityConfig(**{"samples": 2048, "bootstrap": 50, **kwargs})


def _linear(dataset, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    B = rng.normal(size=(dataset.n_observable, 2))
    lower = np.array([p.lower for p in dataset.parameters])
    upper = np.array([p.upper for p in dataset.parameters])
    return LinearEmulator(B, lower, upper)


def _indices(result, kind, output):
    part = result.indices[(result.indices["kind"] == kind) & (result.indices["output"] == output)]
    return part.set_index("parameter")


def test_sobol_indices_of_a_linear_model(dataset):
    """Uniform inputs: S1 = ST = B_lj^2 w_j^2 / sum_j B_lj^2 w_j^2; groups weight by Var / sigma^2."""
    emulator = _linear(dataset)
    result = sobol_analysis(dataset, emulator, _settings(), seed=1)
    widths2 = (emulator.upper - emulator.lower) ** 2
    part = emulator.B**2 * widths2
    analytic = part / part.sum(axis=1, keepdims=True)
    for l, oid in enumerate(dataset.observable_ids):
        got = _indices(result, "observable", oid)
        np.testing.assert_allclose(got["S1"], analytic[l], atol=0.03)
        np.testing.assert_allclose(got["ST"], analytic[l], atol=0.03)
        assert (got["S1_conf"] > 0).all()
    sigma2 = np.diag(dataset.measurement_cov)
    variance = part.sum(axis=1) / 12
    groups = np.array(observable_groups(dataset))
    for group in ("curve", "scalar", "all"):
        members = np.ones(len(groups), bool) if group == "all" else groups == group
        w = variance[members] / sigma2[members]
        expected = (w[:, None] * analytic[members]).sum(axis=0) / w.sum()
        np.testing.assert_allclose(_indices(result, "group", group)["ST"], expected, atol=0.03)
    np.testing.assert_allclose(result.outputs["prior_sd_over_measurement_sd"], np.sqrt(variance / sigma2), rtol=0.05)
    # Components are the inputs themselves: each depends on one parameter only.
    np.testing.assert_allclose(_indices(result, "component", "PC1")["ST"], [1, 0], atol=0.02)


def test_interactions_and_scale_parameters(example_dir):
    """A scale parameter multiplying the curve group: its index is zero for the scalar observable."""
    _add_scale(example_dir, [{"group": "curve"}])
    data = load_dataset(load_config(example_dir / "config.yaml"))
    emulator = _linear(data)
    result = sobol_analysis(data, emulator, _settings(second_order=True), seed=2)
    scalar = _indices(result, "observable", "scalar_a")
    assert scalar.loc["norm", "ST"] == pytest.approx(0, abs=0.02)
    curve = _indices(result, "observable", "curve_03")
    assert curve.loc["norm", "ST"] > 0.01
    # y = lambda * (linear in theta): lambda interacts with theta, so ST > S1 for it.
    assert curve.loc["norm", "ST"] - curve.loc["norm", "S1"] > -0.02
    assert result.second_order is not None and {"parameter_1", "parameter_2", "S2"} <= set(result.second_order)
    assert result.bounds.set_index("parameter").loc["norm", "kind"] == "scale"


def test_sobol_is_clipped_to_the_training_bounds(dataset):
    emulator = _linear(dataset)
    emulator.upper = emulator.upper.copy()
    emulator.upper[0] = emulator.lower[0] + 0.5 * (emulator.upper[0] - emulator.lower[0])
    bounds = sobol_analysis(dataset, emulator, _settings(samples=64), seed=1).bounds.set_index("parameter")
    assert bounds.loc["theta_1", "upper"] == pytest.approx(emulator.upper[0])
    assert bounds.loc["theta_1", "clipped_fraction"] == pytest.approx(0.5)
    assert bounds.loc["theta_2", "clipped_fraction"] == pytest.approx(0)


def test_linearized_constraints_of_a_linear_model(dataset):
    """Linear model, constant covariance: the Gaussian posterior covariance is exact."""
    emulator = _linear(dataset)
    points = np.random.default_rng(0).uniform(emulator.lower, emulator.upper, size=(20, 2))
    table = linearized_constraints(dataset, emulator, points, emulator_uncertainty=False, by_observable=True)
    C = np.asarray(dataset.measurement_cov)
    prior_sd = (emulator.upper - emulator.lower) / np.sqrt(12)
    P = np.diag(1 / prior_sd**2)

    def sd(index):
        A = emulator.B[index]
        info = A.T @ np.linalg.solve(C[np.ix_(index, index)], A) if len(index) else 0
        return np.sqrt(np.diag(np.linalg.inv(info + P)))

    groups = np.array(observable_groups(dataset))
    sd_all = sd(np.arange(len(groups)))
    get = lambda unit, subset: table[(table["unit"] == unit) & (table["subset"] == subset)]["sd"].to_numpy()  # noqa: E731
    np.testing.assert_allclose(get("all", "all"), sd_all, rtol=1e-5)
    for group in ("curve", "scalar"):
        np.testing.assert_allclose(get(group, "only"), sd(np.flatnonzero(groups == group)), rtol=1e-5)
        np.testing.assert_allclose(get(group, "without"), sd(np.flatnonzero(groups != group)), rtol=1e-5)
    one = table[(table["unit"] == "curve_02") & (table["subset"] == "without")]
    np.testing.assert_allclose(one["sd_over_sd_all"], sd(np.flatnonzero(np.array(dataset.observable_ids) != "curve_02"))
                               / sd_all, rtol=1e-5)


def test_responses_of_a_linear_model(dataset):
    """Response = dy_l/dtheta_j x prior sd_j / measurement sd_l, exactly B_lj w_j / sqrt(12) / sigma_l."""
    from bayesian_pocketknife.sensitivity import _jacobian, response_profiles

    emulator = _linear(dataset)
    points = np.random.default_rng(1).uniform(emulator.lower, emulator.upper, size=(15, 2))
    table = response_profiles(dataset, _jacobian(dataset, emulator, points))
    sigma = np.sqrt(np.diag(dataset.measurement_cov))
    expected = emulator.B * ((emulator.upper - emulator.lower) / np.sqrt(12))[None, :] / sigma[:, None]
    got = table.pivot(index="observable_id", columns="parameter", values="response").loc[
        list(dataset.observable_ids), list(dataset.parameter_names)]
    np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-6)
    assert np.allclose(table["response_spread"], 0, atol=1e-6)  # linear: the same at every point
    assert table.set_index("observable_id").loc["scalar_a", "group"].iloc[0] == "scalar"


@pytest.mark.parametrize("value", [1000, 48])
def test_sample_sizes_must_be_powers_of_two(value):
    with pytest.raises(ValueError, match="power of 2"):
        SensitivityConfig(samples=value)


# ----------------------------------------------------------------------------- with a fitted emulator


@pytest.fixture(scope="module")
def fitted(dataset):
    config = load_config(EXAMPLE / "config.yaml")
    emulator = PCAGPEmulator(config.emulator.settings, seed=0).fit(dataset.training_data())
    return config, emulator


def test_gp_draw_bands(dataset, fitted):
    config, emulator = fitted
    result = sobol_analysis(dataset, emulator, _settings(samples=512, emulator_draws=5, draw_samples=64), seed=3)
    table = result.indices
    assert {"ST_draws_low", "ST_draws_high"} <= set(table.columns)
    assert table[["ST_draws_low", "ST_draws_high"]].notna().all().all()
    assert (table["ST_draws_low"] <= table["ST_draws_high"]).all()
    # This emulator is accurate: the draws scatter around the mean-function indices (MC error at 64 samples).
    group = table[table["kind"] == "group"]
    assert ((group["ST"] > group["ST_draws_low"] - 0.15) & (group["ST"] < group["ST_draws_high"] + 0.15)).all()


def test_emulator_variance_share_and_bands_use_the_inflation(dataset, fitted):
    _, emulator = fitted
    settings = _settings(samples=256, emulator_draws=8, draw_samples=64)
    plain, inflated = (sobol_analysis(dataset, emulator, settings, seed=3, emulator_inflation=a) for a in (1.0, 9.0))
    share = plain.outputs["emulator_variance_share"]
    np.testing.assert_allclose(inflated.outputs["emulator_variance_share"], 9 * share / (1 + 8 * share), rtol=1e-10)
    np.testing.assert_array_equal(inflated.indices["ST"], plain.indices["ST"])  # indices of the emulator mean

    def width(result):
        return (result.indices["ST_draws_high"] - result.indices["ST_draws_low"]).mean()

    assert 2 < width(inflated) / width(plain) < 4.5  # about sqrt(9)


@pytest.mark.slow
def test_exact_constraints_agree_with_the_linearization(dataset, fitted):
    config, emulator = fitted
    edited = config.model_copy(deep=True)
    edited.inference.settings.nsteps, edited.inference.settings.discard = 2000, 500
    edited.inference.settings.initialization = "optimized"
    from bayesian_pocketknife.config import OptimizationSettings
    from bayesian_pocketknife.inference import run_emcee
    from bayesian_pocketknife.likelihood import Problem, UniformPrior

    problem = Problem(UniformPrior.from_parameters(dataset.parameters), emulator, dataset.measurement,
                      dataset.measurement_cov, observable_ids=dataset.observable_ids)
    edited.inference.settings.optimization = OptimizationSettings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        posterior = run_emcee(problem, nwalkers=16, nsteps=2000, discard=500, init_seed=1, sampler_seed=2,
                              initialization="optimized").flat_samples()
        result = analyse(edited.model_copy(update={"sensitivity": SensitivityConfig(samples=256, constraints="both")}),
                         dataset, emulator, seed=4, samples=posterior)
    c = result.constraints.set_index(["method", "unit", "subset", "parameter"])
    for group in ("curve", "scalar"):
        for parameter in ("theta_1", "theta_2"):
            lin = c.loc[("linearized", group, "without", parameter), "sd_over_sd_all"]
            mcmc = c.loc[("mcmc", group, "without", parameter), "sd_over_sd_all"]
            assert lin == pytest.approx(mcmc, rel=0.25), (group, parameter, lin, mcmc)
    assert all(0.85 < v < 1.15 for v in result.info["linearized_sd_over_posterior_sd"].values())


def test_exact_constraints_need_a_posterior(dataset, fitted):
    config, emulator = fitted
    from bayesian_pocketknife.errors import ConfigError

    with pytest.raises(ConfigError, match="need a posterior"):
        analyse(config, dataset, emulator, seed=1, samples=None, exact=True)
    # exact constraints asked for by the configuration (for `bpk run`): a prior analysis falls back
    both = config.model_copy(update={"sensitivity": config.sensitivity.model_copy(
        update={"constraints": "both", "samples": 256, "bootstrap": 20, "constraint_points": 20})})
    with pytest.warns(Warning, match="linearized constraints only"):
        result = analyse(both, dataset, emulator, seed=1, samples=None)
    assert set(result.constraints["method"]) == {"linearized"}


def _direct_ratios(dataset, J, C, subset):
    """Posterior over prior variance, in the parameters' own units, point by point."""
    prior_variance = np.array([p.prior.sd**2 for p in dataset.parameters])
    ratios = []
    for Jp, Cp in zip(J[:, subset], C[:, subset][:, :, subset]):
        information = Jp.T @ np.linalg.solve(Cp, Jp) + np.diag(1 / prior_variance)
        ratios.append(np.diag(np.linalg.inv(information)) / prior_variance)
    return np.mean(ratios, axis=0)


def test_leave_out_information_matches_direct_solves(dataset, fitted):
    """Schur-complement leave-outs (chunked over points) equal solving each remaining subset."""
    from bayesian_pocketknife.sensitivity import (
        POINT_CHUNK,
        _jacobian,
        _likelihood_covariances,
        _variance_ratios,
        constraint_units,
    )

    _, emulator = fitted
    points = np.random.default_rng(3).uniform([0, 0], [1, 2], size=(2 * POINT_CHUNK + 3, 2))
    J = _jacobian(dataset, emulator, points)
    units = constraint_units(dataset, by_observable=True)
    total, only, without = _variance_ratios(dataset, emulator, points, J, True, units)
    C = _likelihood_covariances(dataset, emulator, points, True)
    everything = np.arange(dataset.n_observable)
    np.testing.assert_allclose(total, _direct_ratios(dataset, J, C, everything), rtol=1e-8)
    for u, (_, _, idx) in enumerate(units):
        np.testing.assert_allclose(only[u], _direct_ratios(dataset, J, C, idx), rtol=1e-8)
        np.testing.assert_allclose(without[u], _direct_ratios(dataset, J, C, np.setdiff1d(everything, idx)), rtol=1e-6)


def test_leave_out_of_a_dominant_observable_stays_accurate(dataset):
    """One observable 1e8 times more precise (1e16 in information): the Schur subtraction would cancel."""
    import dataclasses

    from bayesian_pocketknife.sensitivity import _jacobian, _variance_ratios, constraint_units

    cov = np.array(dataset.measurement_cov, copy=True)
    cov[0, :] *= 1e-8
    cov[:, 0] *= 1e-8
    precise = dataclasses.replace(dataset, measurement_cov=cov)
    emulator = _linear(precise)
    points = np.random.default_rng(4).uniform([0, 0], [1, 2], size=(5, 2))
    J = _jacobian(precise, emulator, points)
    units = [u for u in constraint_units(precise, by_observable=True) if u[0] == "observable"][:1]
    assert list(units[0][2]) == [0]
    total, _, without = _variance_ratios(precise, emulator, points, J, False, units)
    expected = _direct_ratios(precise, J, np.broadcast_to(cov, (5, *cov.shape)), np.arange(1, precise.n_observable))
    np.testing.assert_allclose(without[0], expected, rtol=1e-8)
    # With all of them: one direction fixed exactly, along the other the constraint of the remaining observables.
    prior = np.array([p.prior.sd for p in precise.parameters])
    fixed, information = J[0, 0], J[0, 1:].T @ np.linalg.solve(cov[1:, 1:], J[0, 1:]) + np.diag(prior**-2.0)
    free = np.array([-fixed[1], fixed[0]])
    np.testing.assert_allclose(total, free**2 / (free @ information @ free) / prior**2, rtol=1e-5)


class ProductEmulator(LinearEmulator):
    """The last observable is theta_1 theta_2; the others do not respond."""

    def predict_marginal(self, x):
        x = np.atleast_2d(x)
        mean = np.ones((len(x), self.B.shape[0]))
        mean[:, -1] = x[:, 0] * x[:, 1]
        return mean, np.full_like(mean, self.var)


def _with_error(dataset, sd):
    import dataclasses

    cov = np.diag(np.full(dataset.n_observable, sd**2))
    return dataclasses.replace(dataset, measurement_cov=cov)


def test_one_observable_does_not_constrain_two_parameters(dataset):
    """A product fixes one direction at every point, and another one at the next.  Averaged over the points, the
    information fixed both: 0.18 of the prior sd for each, where the average posterior has 0.74."""
    precise = _with_error(dataset, 0.02)
    emulator = ProductEmulator(np.zeros((9, 2)), [0.0, 0.0], [1.0, 2.0])
    rng = np.random.default_rng(0)
    points = rng.uniform([0, 0], [1, 2], size=(200, 2))
    table = linearized_constraints(precise, emulator, points, True, True)
    alone = table[(table["unit"] == "scalar") & (table["subset"] == "only")].set_index("parameter")["sd_over_prior_sd"]

    a, b = np.linspace(0, 1, 201), np.linspace(0, 2, 201)
    y = np.outer(a, b)
    variances = []
    for truth in points:
        weight = np.exp(-0.5 * ((y - truth[0] * truth[1]) / 0.02) ** 2)
        weight /= weight.sum()
        for axis, x in enumerate((a, b)):
            marginal = weight.sum(axis=1 - axis)
            variances.append(marginal @ x**2 - (marginal @ x) ** 2)
    exact = np.sqrt(np.mean(np.reshape(variances, (-1, 2)), axis=0) / np.array([1 / 12, 4 / 12]))
    np.testing.assert_allclose(alone, exact, atol=0.06)
    assert (exact > 0.65).all()
    for (_, _), part in table[table["subset"] == "only"].groupby(["kind", "unit"]):
        members = 8 if part["unit"].iloc[0] == "curve" else 1
        assert (1 - part["sd_over_prior_sd"] ** 2).sum() <= members + 1e-9


@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e9])
def test_constraints_do_not_depend_on_the_units(dataset, scale):
    """Observables of 1e-9 or 1e9 in their units, beside one of order 1."""
    import dataclasses

    factors = np.where(np.arange(9) < 4, scale, 1.0)
    cov = np.asarray(dataset.measurement_cov)
    other = dataclasses.replace(dataset, measurement_cov=cov * np.outer(factors, factors))
    B = np.random.default_rng(1).normal(size=(9, 2))
    points = np.random.default_rng(2).uniform([0, 0], [1, 2], size=(20, 2))
    tables = []
    for d, f in ((dataset, np.ones(9)), (other, factors)):
        emulator = LinearEmulator(B * f[:, None], [0, 0], [1, 2], var=0.0)
        emulator.c = emulator.c * f
        tables.append(linearized_constraints(d, emulator, points, False, True))
    for column in ("sd_over_prior_sd", "sd_over_sd_all"):
        np.testing.assert_allclose(tables[1][column], tables[0][column], rtol=1e-6)


def test_sobol_indices_do_not_depend_on_the_output_units(dataset):
    """Observables in small units (1e-13) are not mistaken for constant outputs."""
    from bayesian_pocketknife.sensitivity import _analyze, _salib_problem, sobol_bounds
    from SALib.sample import sobol as sobol_sample

    problem = _salib_problem(sobol_bounds(dataset, _linear(dataset)))
    X = sobol_sample.sample(problem, 1024, calc_second_order=False, seed=1)
    Y = (X[:, 0] + 0.5 * X[:, 1])[:, None]
    unit = _analyze(problem, Y, False, 10, 1)["ST"]
    tiny = _analyze(problem, Y * 1e-13, False, 10, 1)["ST"]
    assert unit[0, 0] > 0.5
    np.testing.assert_allclose(tiny, unit, rtol=1e-6)
    assert np.all(_analyze(problem, np.full_like(Y, 3.0), False, 10, 1)["ST"] == 0)  # truly constant


def test_summary_without_exact_leave_outs(dataset, fitted):
    """Exact constraints with a single group produce only the 'all' rows: the summary must not fail."""
    from bayesian_pocketknife.sensitivity import SensitivityResult, summary_lines

    config, emulator = fitted
    small = config.model_copy(update={"sensitivity": config.sensitivity.model_copy(
        update={"samples": 256, "bootstrap": 20, "constraint_points": 20})})
    result = analyse(small, dataset, emulator, seed=1, samples=None)
    mcmc_all = result.constraints[result.constraints["kind"] == "all"].assign(method="mcmc")
    result = SensitivityResult(mode=result.mode, sobol=result.sobol, info=result.info,
                               constraints=pd.concat([result.constraints, mcmc_all], ignore_index=True))
    assert "Exact (MCMC) check" not in "\n".join(summary_lines(result))


# ----------------------------------------------------------------------------- command line


def _small(path, tmp_path):
    def change(c):
        c["run"]["output_root"] = str(tmp_path / "results")
        c["emulator"]["settings"]["optimizer_restarts"] = 1
        c["inference"]["settings"].update(nsteps=1200, discard=300)
        c["sensitivity"] = {"samples": 256, "bootstrap": 20, "constraint_points": 20}

    edit_yaml(path, change)


def test_prior_based_command(example_dir, tmp_path, capsys):
    path = example_dir / "config.yaml"
    _small(path, tmp_path)
    assert main(["sensitivity", str(path)]) == 0
    assert "sensitivity analysis completed (prior points)" in capsys.readouterr().out
    out = next((tmp_path / "results").glob("synthetic_example-sensitivity/*/"))
    for name in ("summary.md", "sensitivity/sobol_indices.csv", "sensitivity/constraints.csv",
                 "sensitivity/observables.csv", "sensitivity/info.json", "sensitivity/derivatives.csv",
                 "figures/sensitivity_sobol.png", "figures/sensitivity_sobol_observables.png",
                 "figures/sensitivity_constraints.png", "figures/sensitivity_constraints_observables.png",
                 "figures/sensitivity_derivatives.png", "emulator/model.joblib", "provenance.json"):
        assert (out / name).is_file(), name
    constraints = pd.read_csv(out / "sensitivity" / "constraints.csv")
    assert set(constraints["kind"]) == {"all", "group", "observable"}  # by_observable is on by default
    info = json.loads((out / "sensitivity" / "info.json").read_text())
    assert info["mode"] == "prior" and info["constraint_methods"] == ["linearized"] and info["source_run"] is None
    summary = (out / "summary.md").read_text()
    assert "After ±: the half-width of the 95% bootstrap interval" in summary and "in brackets" not in summary
    assert json.loads((out / "status.json").read_text())["status"] == "completed"
    before = set(out.parent.iterdir())
    assert main(["sensitivity", str(path), "--exact"]) == 2
    assert "need a posterior" in capsys.readouterr().err
    assert set(out.parent.iterdir()) == before  # refused before fitting an emulator, and nothing left behind
    assert main(["sensitivity"]) == 2


@pytest.mark.slow
def test_the_validation_metrics_are_read_only_for_the_cross_validated_factor(example_dir, tmp_path):
    from bayesian_pocketknife.errors import ConfigError
    from bayesian_pocketknife.sensitivity import _sensitivity_inflation

    for setting, factor in (("none", 1.0), (2.5, 2.5)):
        edit_yaml(example_dir / "config.yaml", lambda c: c["likelihood"].update(emulator_inflation=setting))
        assert _sensitivity_inflation(load_config(example_dir / "config.yaml"), tmp_path) == factor
    edit_yaml(example_dir / "config.yaml", lambda c: c["likelihood"].update(emulator_inflation="cross_validated"))
    with pytest.raises(ConfigError, match="metrics.json is missing"):
        _sensitivity_inflation(load_config(example_dir / "config.yaml"), tmp_path)


def test_run_stage_and_run_based_command(example_dir, tmp_path, monkeypatch):
    from bayesian_pocketknife.runner import run_analysis

    path = example_dir / "config.yaml"
    _small(path, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(path)
    assert "sensitivity" in record.timings
    summary = (record.run_dir / "summary.md").read_text()
    assert "## Sensitivity" in summary and "Total Sobol indices by observable group" in summary
    stage = pd.read_csv(record.run_dir / "sensitivity" / "constraints.csv")
    monkeypatch.chdir(record.run_dir.parent)
    assert main(["sensitivity", "--run", record.run_dir.name]) == 0
    out = next((tmp_path / "results").glob("synthetic_example-sensitivity/*/"))
    assert json.loads((out / "sensitivity" / "info.json").read_text())["source_run"] == str(record.run_dir)
    again = pd.read_csv(out / "sensitivity" / "constraints.csv")
    # Same emulator, posterior and seed: the standalone analysis reproduces the run stage.
    pd.testing.assert_frame_equal(stage, again)
    edit_yaml(path, lambda c: c["sensitivity"].update(enabled=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "sensitivity" not in run_analysis(path).timings

    # --run refuses runs whose posterior is missing or invalid
    import shutil

    from bayesian_pocketknife.errors import ConfigError

    broken = tmp_path / "broken"
    shutil.copytree(record.run_dir, broken)
    status = json.loads((broken / "status.json").read_text())
    (broken / "status.json").write_text(json.dumps({**status, "status": "failed", "failed_stage": "inference",
                                                    "error": "sampler checks failed"}))
    with pytest.raises(ConfigError, match="failed in its 'inference' stage"):
        run_sensitivity(run_dir=broken, output_root=tmp_path / "results")
    # killed after its inference (e.g. out of memory in the sensitivity stage): usable, with a warning
    (broken / "status.json").write_text(json.dumps({**status, "status": "running", "failed_stage": None}))
    retried = run_sensitivity(run_dir=broken, output_root=tmp_path / "results")
    assert retried.status == "completed" and retried.emulator is not None
    # Not with inputs that changed since: the posterior would be combined with other errors.
    with open(broken / "inputs" / "measurements.csv", "a") as handle:
        handle.write("\n")
    with pytest.raises(ConfigError, match="measurements.csv is missing or differs"):
        run_sensitivity(run_dir=broken, output_root=tmp_path / "results")
    assert any("interrupted after its inference" in w["message"] for w in retried.warnings)
    (broken / "inference" / "extrapolation.json").unlink()
    with pytest.raises(ConfigError, match="inference stage did not finish"):
        run_sensitivity(run_dir=broken, output_root=tmp_path / "results")
    (broken / "status.json").write_text(json.dumps({**status, "status": "failed", "failed_stage": "sensitivity"}))
    (broken / "inference" / "posterior_samples.csv").unlink()
    with pytest.raises(ConfigError, match="no inference/posterior_samples.csv"):
        run_sensitivity(run_dir=broken, output_root=tmp_path / "results")


def test_a_failing_sensitivity_stage_does_not_fail_the_run(example_dir, tmp_path, monkeypatch):
    import bayesian_pocketknife.sensitivity as sensitivity
    from bayesian_pocketknife.runner import run_analysis

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("not positive definite")

    monkeypatch.setattr(sensitivity, "analyse", broken)
    path = example_dir / "config.yaml"
    _small(path, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(path)
    assert record.status == "completed" and record.sensitivity is None
    assert any("sensitivity analysis failed (LinAlgError" in w["message"] for w in record.warnings)
    assert (record.run_dir / "figures" / "corner.png").is_file()
    assert "## Sensitivity" not in (record.run_dir / "summary.md").read_text()


def test_constraint_figure_is_skipped_without_group_rows(tmp_path):
    """Exact constraints with one observable group: nothing to leave out, so no group heatmap."""
    from bayesian_pocketknife.sensitivity import SensitivityResult, plot_constraints

    table = pd.DataFrame([{"method": "mcmc", "kind": "all", "unit": "all", "subset": "all", "parameter": "a",
                           "sd": 0.1, "sd_over_prior_sd": 0.3, "sd_over_sd_all": 1.0}])
    result = SensitivityResult(mode="posterior", sobol=None, constraints=table, info={})
    assert plot_constraints(result, tmp_path / "c.png") is None


def test_exact_reruns_always_start_optimized(dataset, fitted, monkeypatch):
    """Even with initialization: prior in the configuration (prior starts can strand walkers)."""
    import bayesian_pocketknife.inference as inference

    config, emulator = fitted
    config = config.model_copy(deep=True)
    config.inference.settings.initialization, config.inference.settings.optimization = "prior", None
    calls = []

    def fake(problem, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(inference, "run_emcee", fake)
    from bayesian_pocketknife.sensitivity import exact_constraints

    with pytest.raises(RuntimeError, match="stop"):
        exact_constraints(config, dataset, emulator, np.zeros((10, 2)), seed=1)
    assert calls[0]["initialization"] == "optimized" and calls[0]["optimization"] is not None


# --------------------------------------------------------------------------- derivatives, bands, priors, flags


def _priors(dataset, *distributions):
    import dataclasses

    parameters = tuple(dataclasses.replace(p, lower=d.lower, upper=d.upper, prior=d)
                       for p, d in zip(dataset.parameters, distributions))
    return dataclasses.replace(dataset, parameters=parameters)


@pytest.mark.parametrize("limit", [2.0, 1e4, 1e6, 1e8])
def test_derivatives_do_not_depend_on_how_far_out_the_limits_are(dataset, limit):
    """The step was a fraction of maximum - minimum: with limits of 1e6 every derivative came out as 0."""
    from bayesian_pocketknife.priors import Distribution
    from bayesian_pocketknife.sensitivity import _jacobian

    class Curved(LinearEmulator):
        def predict_marginal(self, x):
            mean = np.sin(3 * np.atleast_2d(x)) @ self.B.T
            return mean, np.zeros_like(mean)

    wide = _priors(dataset, Distribution("normal", {"mean": 0.5, "sd": 0.1}, -limit, limit),
                   Distribution("normal", {"mean": 0.5, "sd": 0.1}, -limit, limit))
    B = np.random.default_rng(1).normal(size=(9, 2))
    points = np.random.default_rng(2).normal(0.5, 0.1, size=(10, 2))
    J = _jacobian(wide, Curved(B, [0, 0], [1, 1]), points)
    np.testing.assert_allclose(J, B[None] * 3 * np.cos(3 * points)[:, None, :], rtol=1e-5)


def test_derivatives_of_a_scale_parameter_with_wide_limits(example_dir):
    """lambda^-1 near lambda = 1, with limits up to 1e4: the step may not pass the value itself."""
    from bayesian_pocketknife.sensitivity import _jacobian

    _add_scale(example_dir, [{"group": "scalar", "power": -1}], minimum=0.001, maximum=1e4)
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][-1]["prior"].update(
        distribution="lognormal", median=1.0, sigma=0.1))
    scaled = load_dataset(load_config(example_dir / "config.yaml"))
    emulator = LinearEmulator(np.zeros((9, 2)), [0, 0], [1, 2])
    values = np.array([0.8, 1.0, 1.3])
    J = _jacobian(scaled, emulator, np.column_stack([np.full(3, 0.5), np.full(3, 1.0), values]))
    np.testing.assert_allclose(J[:, -1, 2], -emulator.c[-1] / values**2, rtol=1e-6)


def test_the_bands_of_the_draws_contain_the_index_beside_them(dataset, fitted):
    """They came from another, smaller sample, whose own sampling error looked like that of the emulator."""
    _, emulator = fitted
    table = sobol_analysis(dataset, emulator, _settings(samples=4096, emulator_draws=30, draw_samples=64), seed=3).indices
    for key in ("S1", "ST"):
        inside = (table[f"{key}_draws_low"] - 1e-6 <= table[key]) & (table[key] <= table[f"{key}_draws_high"] + 1e-6)
        assert inside.mean() > 0.9, (key, inside.mean())
        assert (table[f"{key}_draws_high"] - table[f"{key}_draws_low"]).max() < 0.1  # as narrow as this emulator is good


def test_a_prior_outside_the_design_is_named(dataset, example_dir, tmp_path, capsys):
    """Mostly a mistake in the units; SALib said only "Bounds are not legal", after the emulator fit."""
    path = example_dir / "config.yaml"
    _small(path, tmp_path)
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][0]["prior"].update(minimum=1.2, maximum=2.0))
    (example_dir / "truth.yaml").unlink()
    edit_yaml(path, lambda c: c["inputs"].pop("truth"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["sensitivity", str(path)]) == 2
    error = capsys.readouterr().err
    assert "the prior of theta_1, uniform [1.2, 2]" in error and "the range of the design's runs, [0." in error


def test_exact_constraints_of_a_failed_chain_are_marked(dataset, fitted, tmp_path):
    """The flags stood in constraints.csv only: the summary showed the ratios like the others."""
    from bayesian_pocketknife.sensitivity import make_figures, summary_lines

    config, emulator = fitted
    small = config.model_copy(update={
        "sensitivity": config.sensitivity.model_copy(update={"samples": 256, "bootstrap": 20, "constraint_points": 20}),
        "inference": config.inference.model_copy(update={"settings": config.inference.settings.model_copy(
            update={"nwalkers": 8, "nsteps": 60, "discard": 10})})})  # far too short
    samples = np.random.default_rng(1).normal([0.35, 1.2], [0.02, 0.05], size=(500, 2))
    for constraints in ("exact", "both"):
        chosen = small.model_copy(update={"sensitivity": small.sensitivity.model_copy(update={"constraints": constraints})})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyse(chosen, dataset, emulator, seed=1, samples=samples)
        said = [str(w.message) for w in caught if "exact constraints: the MCMC without the group" in str(w.message)]
        assert len(said) == 2 and "'curve'" in said[0] and "autocorrelation times" in said[0]
        text = "\n".join(summary_lines(result))
        assert "| curve (!) |" in text and "| scalar (!) |" in text and text.count("(!) The MCMC without this group") == 1
        assert ("each group alone" in text) == (constraints == "both")
        assert "sensitivity_constraints.png" in make_figures(result, tmp_path / constraints)
