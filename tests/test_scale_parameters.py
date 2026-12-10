"""Scale parameters: sampled, not emulated; they multiply selected observables by value ** power."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from bayesian_pocketknife.cli import main
from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import Prediction
from bayesian_pocketknife.errors import InputError
from bayesian_pocketknife.inference import run_emcee
from bayesian_pocketknife.likelihood import Problem, UniformPrior, gaussian_loglike
from bayesian_pocketknife.predictive import posterior_predictive
from bayesian_pocketknife.runner import run_analysis

from .conftest import edit_text, edit_yaml

NORM = 1.1


def _add_scale(example_dir, scales, minimum=0.8, maximum=1.2, truth=NORM):
    """Add a scale parameter `norm` to the synthetic example (and its truth value)."""
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"].append({
        "name": "norm", "label": "Normalization", "unit": "",
        "prior": {"distribution": "uniform", "minimum": minimum, "maximum": maximum}, "scales": scales}))
    edit_yaml(example_dir / "truth.yaml", lambda c: c["parameters"].update(norm=truth))


def _load(example_dir):
    return load_dataset(load_config(example_dir / "config.yaml"))


def test_scale_powers_are_resolved_from_groups_and_ids(example_dir, toy):
    _add_scale(example_dir, [{"group": "curve"}, {"observables": ["scalar_a"], "power": 2}])
    data = _load(example_dir)
    assert data.parameter_names == ("theta_1", "theta_2", "norm")
    assert data.emulated_names == ("theta_1", "theta_2")
    np.testing.assert_array_equal(data.emulated_index, [0, 1])
    assert data.design.shape == (50, 2)
    assert data.training_data().parameter_names == ("theta_1", "theta_2")
    expected = [1.0 if o.startswith("curve") else 2.0 for o in toy.OBSERVABLE_IDS]
    np.testing.assert_array_equal(data.scale_powers["norm"], expected)
    assert data.ordering()["scale_parameters"] == ["norm"]
    assert data.truth_vector().tolist() == [0.35, 1.2, NORM]


def test_observables_not_selected_have_power_zero(example_dir, toy):
    _add_scale(example_dir, [{"observables": ["curve_00", "curve_03"], "power": -0.5}])
    powers = _load(example_dir).scale_powers["norm"]
    assert powers[toy.OBSERVABLE_IDS.index("curve_03")] == -0.5
    assert np.count_nonzero(powers) == 2


SCALE_REJECTIONS = [
    ("non-positive prior", dict(scales=[{"group": "curve"}], minimum=0.0), "the prior must be positive"),
    ("unknown group", dict(scales=[{"group": "nope"}]), "unknown observable group 'nope'"),
    ("unknown observable", dict(scales=[{"observables": ["nope"]}]), "unknown observable(s) 'nope'"),
    ("both selectors", dict(scales=[{"group": "curve", "observables": ["scalar_a"]}]),
     "exactly one of 'group' or 'observables'"),
    ("no selector", dict(scales=[{"power": 2}]), "exactly one of 'group' or 'observables'"),
    ("zero power", dict(scales=[{"group": "curve", "power": 0}]), "power must be finite and non-zero"),
    ("selected twice", dict(scales=[{"group": "curve"}, {"observables": ["curve_02"], "power": 2}]),
     "'curve_02' is selected by both"),
    ("repeated id", dict(scales=[{"observables": ["scalar_a", "scalar_a"]}]), "duplicate observable(s)"),
    ("empty scales", dict(scales=[]), "scales"),
    ("unknown key", dict(scales=[{"group": "curve", "exponent": 2}]), "exponent"),
]


@pytest.mark.parametrize("label, change, message", SCALE_REJECTIONS, ids=[r[0] for r in SCALE_REJECTIONS])
def test_invalid_scale_parameters_are_rejected(example_dir, label, change, message):
    _add_scale(example_dir, **change)
    with pytest.raises(InputError) as error:
        _load(example_dir)
    assert message in str(error.value)


def test_scale_parameter_must_not_be_a_design_column(example_dir):
    _add_scale(example_dir, [{"group": "curve"}])
    edit_text(example_dir / "design.csv",
              lambda lines: [lines[0] + ",norm"] + [line + ",1.0" for line in lines[1:]])
    with pytest.raises(InputError, match="scale parameters, those with a 'scales' entry, are not part of the design"):
        _load(example_dir)


def test_at_least_one_parameter_is_emulated(example_dir):
    edit_yaml(example_dir / "parameters.yaml", lambda c: [p.update(scales=[{"group": "curve"}]) for p in c["parameters"]])
    edit_yaml(example_dir / "parameters.yaml",
              lambda c: [p["prior"].update(minimum=0.5) for p in c["parameters"]])
    with pytest.raises(InputError, match="at least one parameter must be emulated"):
        _load(example_dir)


class Stub:
    """Linear emulator of one input: mean (a, 2a, 1 - a), constant covariance; records what it receives."""

    observable_ids = ("o0", "o1", "o2")

    def __init__(self, cov):
        self.cov, self.calls = cov, []

    def predict(self, points):
        points = np.atleast_2d(points)
        self.calls.append(points.shape)
        a = points[:, 0]
        mean = np.column_stack([a, 2 * a, 1 - a])
        return Prediction(mean=mean, cov=np.broadcast_to(self.cov, (len(a), 3, 3)).copy(),
                          observable_ids=self.observable_ids)


COV = np.array([[0.02, 0.005, 0.0], [0.005, 0.03, 0.0], [0.0, 0.0, 0.01]])
MEAS = np.diag([0.01, 0.02, 0.015])


def _problem(stub, lower, upper=(2.0, 1.0, 2.0), data=(0.5, 1.2, 0.4)):
    """Parameters: lam (scales o1 with power 1 and o2 with power -1), a (emulated), mu (scales o0, power 2)."""
    prior = UniformPrior(["lam", "a", "mu"], lower, upper)
    return Problem(prior, stub, np.array(data), MEAS,
                   scale_powers={"lam": np.array([0.0, 1.0, -1.0]), "mu": np.array([2.0, 0.0, 0.0])})


def test_problem_scales_mean_and_emulator_covariance():
    stub = Stub(COV)
    problem = _problem(stub, lower=(0.5, 0.0, 0.5))
    assert problem.emulated_names == ("a",) and problem.scale_names == ("lam", "mu")
    theta = np.array([[1.3, 0.4, 0.9], [0.7, 0.2, 1.5]])
    prediction = problem.predict(theta)
    assert stub.calls[-1] == (2, 1)  # the emulator sees only the emulated column
    factors = np.column_stack([theta[:, 2] ** 2, theta[:, 0], 1 / theta[:, 0]])
    base = stub.predict(theta[:, [1]])
    np.testing.assert_allclose(prediction.mean, base.mean * factors)
    np.testing.assert_allclose(prediction.cov, base.cov * factors[:, :, None] * factors[:, None, :])
    expected = gaussian_loglike(problem.data, prediction.mean, MEAS + prediction.cov)
    np.testing.assert_allclose(problem.log_likelihood(theta), expected)


def test_unit_scale_equals_the_plain_problem():
    stub = Stub(COV)
    scaled = _problem(stub, lower=(0.5, 0.0, 0.5))
    plain = Problem(UniformPrior(["a"], [0.0], [1.0]), stub, scaled.data, MEAS)
    a = np.linspace(0.05, 0.95, 7)
    theta = np.column_stack([np.ones_like(a), a, np.ones_like(a)])
    np.testing.assert_allclose(scaled.log_likelihood(theta), plain.log_likelihood(a[:, None]))


def test_scale_parameters_need_positive_support():
    with pytest.raises(ValueError, match="positive prior support"):
        _problem(Stub(COV), lower=(0.0, 0.0, 0.5))


def test_posterior_with_scale_parameter_matches_grid():
    """emcee on (a, lam) against a dense grid of the same posterior."""
    stub = Stub(COV)
    prior = UniformPrior(["a", "lam"], [0.0, 0.5], [1.0, 2.0])
    problem = Problem(prior, stub, np.array([0.45, 1.25, 0.5]), MEAS, scale_powers={"lam": np.array([0.0, 1.0, 1.0])})
    a, lam = np.meshgrid(np.linspace(0, 1, 301), np.linspace(0.5, 2.0, 301), indexing="ij")
    grid = np.column_stack([a.ravel(), lam.ravel()])
    log_post = problem.log_posterior(grid)
    weights = np.exp(log_post - logsumexp(log_post))
    mean = weights @ grid
    sd = np.sqrt(weights @ (grid - mean) ** 2)
    result = run_emcee(problem, nwalkers=16, nsteps=3000, discard=500, init_seed=1, sampler_seed=2)
    samples = result.flat_samples()
    ess = min(result.diagnostics["effective_sample_size"])
    np.testing.assert_allclose(samples.mean(axis=0), mean, atol=4 * sd.max() / np.sqrt(ess))
    np.testing.assert_allclose(samples.std(axis=0), sd, rtol=0.1)


def test_predictive_levels_include_the_scale_factors():
    stub = Stub(np.zeros((3, 3)))
    problem = Problem(UniformPrior(["a", "lam"], [0.0, 0.5], [1.0, 2.0]), stub, np.array([0.4, 1.0, 0.5]), MEAS,
                      scale_powers={"lam": np.array([0.0, 1.0, 0.0])})
    samples = np.column_stack([np.full(50, 0.4), np.full(50, 1.5)])
    predictive = posterior_predictive(problem, samples, 50, np.random.default_rng(0), stub.observable_ids)
    np.testing.assert_allclose(predictive.draws["emulator_mean"][0], [0.4, 1.2, 0.6])
    np.testing.assert_allclose(predictive.draws["latent"], predictive.draws["emulator_mean"])


def test_run_with_a_scale_parameter(example_dir, tmp_path, capsys):
    """Closure on the synthetic example with the curve observables measured 10% high."""
    _add_scale(example_dir, [{"group": "curve"}])
    measurements = pd.read_csv(example_dir / "measurements.csv", dtype={"observable_id": str})
    curve = measurements["observable_id"].str.startswith("curve")
    measurements.loc[curve, ["value", "standard_error"]] *= NORM
    measurements.to_csv(example_dir / "measurements.csv", index=False, float_format="%.10g")

    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=16, nsteps=1500, discard=500, initialization="optimized")
        config["predictions"] = {"posterior_draws": 100}

    edit_yaml(example_dir / "config.yaml", change)
    assert main(["validate", str(example_dir / "config.yaml")]) == 0
    assert "scale parameter norm (not emulated): multiplies group 'curve' ^ 1" in capsys.readouterr().out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(example_dir / "config.yaml")
    run = record.run_dir
    samples = pd.read_csv(run / "inference" / "posterior_samples.csv")
    assert {"theta_1", "theta_2", "norm"} <= set(samples.columns)
    summary = pd.read_csv(run / "inference" / "posterior_summary.csv").set_index("parameter")
    assert abs(summary.loc["norm", "mean"] - NORM) < 4 * summary.loc["norm", "sd"]
    assert summary.loc["norm", "sd"] < 0.05
    coverage = json.loads((run / "coverage.json").read_text())
    assert set(coverage["per_parameter"]) == {"theta_1", "theta_2"}
    extrapolation = json.loads((run / "inference" / "extrapolation.json").read_text())
    assert set(extrapolation["fraction_outside_by_parameter"]) == {"theta_1", "theta_2"}
    text = (run / "summary.md").read_text()
    assert "Scale parameters (sampled, not emulated" in text and "`norm` on group 'curve' ^ 1" in text
    assert "Scale parameters multiply selected observables" in text
    assert (run / "figures" / "corner.png").is_file() and (run / "figures" / "design_coverage.png").is_file()
