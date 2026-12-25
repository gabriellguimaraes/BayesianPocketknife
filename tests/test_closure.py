"""Closure (calibration) study: held-out design points as mock truths."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import bayesian_pocketknife.closure as closure_module
from bayesian_pocketknife.cli import main
from bayesian_pocketknife.closure import (
    LEVELS,
    _linear_lines,
    _target_noise_cov,
    binomial_band,
    calibration_summary,
    closure_preflight,
    linear_summary,
    mock_problem,
    plan_folds,
    run_closure,
)
from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.errors import CalibrationCheckError, ConfigError

from .conftest import edit_yaml
from .test_training_noise import _add_se_column, _ar1, _set_correlated, _write_correlation

FAST = {"nwalkers": 12, "nsteps": 800, "discard": 300, "moves": [{"type": "de"}], "initialization": "optimized",
        "optimization": {"candidates": 256, "starts": 4}}


def _setup(example_dir, tmp_path, mocks=20, **closure):
    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["closure"] = {"mocks": mocks, "inference": dict(FAST), **closure}

    edit_yaml(example_dir / "config.yaml", change)
    return example_dir / "config.yaml"


def _run(path, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_closure(path, **kwargs)


def _dataset(path):
    return load_dataset(load_config(path))


# ----------------------------------------------------------------------------- planning


def test_folds_cover_every_point_and_spread_the_mocks(example_dir, tmp_path):
    data = _dataset(_setup(example_dir, tmp_path))
    plan = plan_folds(data, n_mocks=20, folds=5, seed=3)
    assert plan["design_id"].tolist() == list(data.design_ids)
    assert sorted(plan["fold"].value_counts()) == [10] * 5
    mocks = plan[plan["mock"] >= 0]
    assert sorted(mocks["mock"]) == list(range(20))
    assert sorted(mocks["fold"].value_counts()) == [4] * 5
    pd.testing.assert_frame_equal(plan, plan_folds(data, 20, 5, seed=3))
    assert not plan.equals(plan_folds(data, 20, 5, seed=4))


@pytest.mark.filterwarnings("ignore:.*design points outside the prior support")
@pytest.mark.filterwarnings("ignore:truth value")
def test_points_outside_the_prior_are_never_mocks(example_dir, tmp_path):
    path = _setup(example_dir, tmp_path)
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"][0]["prior"].update(minimum=0.5))
    data = _dataset(path)
    plan = plan_folds(data, n_mocks=5, folds=5, seed=0)
    inside = data.design[:, 0] >= 0.5
    assert plan["inside_prior"].tolist() == inside.tolist()
    assert set(plan.loc[plan["mock"] >= 0, "design_id"]) <= set(np.array(data.design_ids)[inside])
    with pytest.raises(ConfigError, match=f"only {inside.sum()} design points lie inside the prior"):
        closure_preflight(load_config(path), data, mocks=inside.sum() + 1)


@pytest.mark.parametrize("closure, message", [
    ({"folds": 60}, "closure.folds = 60 exceeds the 50 design points"),
    ({"inference": {"nwalkers": 4, "moves": [{"type": "de"}]}}, "at least 6 are needed"),
])
def test_infeasible_studies_are_rejected(example_dir, tmp_path, closure, message):
    path = _setup(example_dir, tmp_path)
    edit_yaml(path, lambda c: c["closure"].update(closure))
    with pytest.raises(ConfigError, match=message):
        closure_preflight(load_config(path), _dataset(path), None)


def test_closure_overrides_are_validated(example_dir, tmp_path):
    path = _setup(example_dir, tmp_path)
    edit_yaml(path, lambda c: c["closure"].update(inference={"nsteps": 100}))
    with pytest.raises(ConfigError, match="closure.inference .* is invalid"):
        load_config(path)
    edit_yaml(path, lambda c: c["closure"].update(inference={"walkerz": 3}))
    with pytest.raises(ConfigError, match="walkerz: unknown key"):
        load_config(path)


# ----------------------------------------------------------------------------- one mock


def test_mock_data_and_truth(example_dir, tmp_path):
    data = _dataset(_setup(example_dir, tmp_path))
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(4000):
        problem, truth = mock_problem(data, None, 7, rng)
        draws.append(problem.data)
    draws = np.array(draws)
    np.testing.assert_array_equal(truth, data.design[7])
    np.testing.assert_allclose(problem.measurement_cov, data.measurement_cov)  # deterministic training data
    sd = np.sqrt(np.diag(data.measurement_cov))
    assert np.all(np.abs(draws.mean(axis=0) - data.simulations[7]) < 5 * sd / np.sqrt(len(draws)))
    np.testing.assert_allclose(draws.std(axis=0), sd, rtol=0.05)


def test_noisy_targets_add_their_noise_to_the_mock_covariance(example_dir, tmp_path, toy):
    path = _setup(example_dir, tmp_path)
    _add_se_column(example_dir, toy)
    _write_correlation(example_dir, _ar1(9, 0.5))
    edit_yaml(path, _set_correlated)
    data = _dataset(path)
    problem, _ = mock_problem(data, None, 3, np.random.default_rng(1))
    se = data.simulation_se[3]
    np.testing.assert_allclose(problem.measurement_cov - data.measurement_cov, np.outer(se, se) * _ar1(9, 0.5))
    np.testing.assert_allclose(_target_noise_cov(data, 3), np.outer(se, se) * _ar1(9, 0.5))


def test_scale_parameter_truths_come_from_the_prior(example_dir, tmp_path):
    from .test_scale_parameters import _add_scale

    path = _setup(example_dir, tmp_path)
    _add_scale(example_dir, [{"group": "curve"}])
    data = _dataset(path)
    rng = np.random.default_rng(2)
    norms, curve = [], np.array([o.startswith("curve") for o in data.observable_ids])
    for _ in range(300):
        problem, truth = mock_problem(data, None, 5, rng)
        norms.append(truth[2])
    np.testing.assert_array_equal(truth[:2], data.design[5])
    assert 0.8 <= min(norms) and max(norms) <= 1.2 and np.std(norms) > 0.1
    # The noise-free mock signal is the simulation scaled by norm on the curve group only.
    assert problem.scale_powers[0, curve].tolist() == [1.0] * curve.sum()


# ----------------------------------------------------------------------------- calibration statistics


def _fake_mocks(quantiles, hpd):
    n = len(hpd)
    frame = {"mock": range(n), "hpd_level": hpd, "n_flags": np.zeros(n, dtype=int)}
    for name, q in quantiles.items():
        frame.update({f"quantile_{name}": q, f"truth_{name}": np.zeros(n), f"mean_{name}": np.zeros(n),
                      f"sd_{name}": np.ones(n)})
    return pd.DataFrame(frame)


def test_calibration_verdicts():
    rng = np.random.default_rng(0)
    n = 200
    calibrated = calibration_summary(_fake_mocks({"a": rng.uniform(size=n)}, rng.uniform(size=n)), ("a",))
    assert calibrated["flags"] == []
    tails = np.where(rng.uniform(size=n) < 0.5, rng.uniform(0, 0.1, n), rng.uniform(0.9, 1, n))
    over = calibration_summary(_fake_mocks({"a": tails}, rng.uniform(0.8, 1, n)), ("a",))
    assert over["quantities"]["a"]["verdict"].startswith("overconfident")
    assert over["quantities"]["joint"]["verdict"].startswith("overconfident")
    centre = calibration_summary(_fake_mocks({"a": rng.uniform(0.4, 0.6, n)}, rng.uniform(0, 0.3, n)), ("a",))
    assert centre["quantities"]["a"]["verdict"].startswith("underconfident")
    assert len(centre["flags"]) == 2


def test_binomial_band():
    low, high = binomial_band(100, 0.68)
    assert 0.55 < low < 0.6 and 0.76 < high < 0.8


# ----------------------------------------------------------------------------- end to end


@pytest.mark.slow
def test_closure_study_end_to_end(example_dir, tmp_path, capsys):
    path = _setup(example_dir, tmp_path)
    assert main(["closure", str(path), "--mocks", "16"]) == 0
    out = capsys.readouterr().out
    assert "closure study completed: 16 mocks" in out and "consistent with calibration" in out
    run = next((tmp_path / "results").glob("synthetic_example-closure/*/"))
    mocks = pd.read_csv(run / "closure" / "mocks.csv")
    folds = pd.read_csv(run / "closure" / "folds.csv")
    assert len(mocks) == 16 and (mocks["n_flags"] == 0).all()
    assert mocks["design_id"].tolist() == folds.loc[folds["mock"] >= 0].sort_values("mock")["design_id"].tolist()
    calibration = json.loads((run / "closure" / "calibration.json").read_text())
    assert calibration["flags"] == [] and calibration["n_mocks"] == 16
    assert json.loads((run / "status.json").read_text())["status"] == "completed"
    for name in ("summary.md", "figures/closure_coverage.png", "figures/closure_ranks.png", "provenance.json",
                 "config/resolved.yaml"):
        assert (run / name).is_file(), name
    summary = (run / "summary.md").read_text()
    assert "## Calibration" in summary and "No calibration flags." in summary


@pytest.mark.slow
def test_results_do_not_depend_on_jobs(example_dir, tmp_path):
    path = _setup(example_dir, tmp_path, mocks=6)
    one = _run(path, jobs=1).mocks.drop(columns="seconds")
    two = _run(path, jobs=2).mocks.drop(columns="seconds")
    pd.testing.assert_frame_equal(one, two)


@pytest.mark.slow
def test_ignoring_dominant_emulator_error_is_detected(example_dir, tmp_path, capsys):
    """Measurement errors 10x smaller and likelihood.emulator_uncertainty false: overconfident."""
    path = _setup(example_dir, tmp_path, on_diagnostic_flags="fail")
    table = pd.read_csv(example_dir / "measurements.csv", dtype={"observable_id": str})
    table["standard_error"] *= 0.1
    table.to_csv(example_dir / "measurements.csv", index=False, float_format="%.10g")
    edit_yaml(path, lambda c: c["likelihood"].update(emulator_uncertainty=False))
    assert main(["closure", str(path)]) == 3
    err = capsys.readouterr().err
    assert "calibration checks failed" in err and "joint: overconfident" in err
    run = next((tmp_path / "results").glob("synthetic_example-closure/*/"))
    calibration = json.loads((run / "closure" / "calibration.json").read_text())
    assert calibration["quantities"]["joint"]["coverage"]["0.95"] < 0.5
    assert json.loads((run / "status.json").read_text())["status"] == "failed"


def test_closure_keeps_the_users_optimization_block(example_dir, tmp_path):
    path = _setup(example_dir, tmp_path)

    def change(c):
        c["inference"]["settings"].update(initialization="optimized", optimization={"starts": 7, "candidates": 300})
        c["closure"]["inference"] = {"initialization": "optimized", "nsteps": 1500}

    edit_yaml(path, change)
    settings = load_config(path).closure_inference_settings()
    assert (settings.optimization.starts, settings.optimization.candidates, settings.nsteps) == (7, 300, 1500)
    edit_yaml(path, lambda c: c["closure"].update(inference={"initialization": "prior"}))
    assert load_config(path).closure_inference_settings().optimization is None


def test_a_single_mock_completes(example_dir, tmp_path):
    record = _run(_setup(example_dir, tmp_path, mocks=1))
    assert record.status == "completed" and len(record.mocks) == 1
    assert record.calibration["quantities"]["theta_1"]["bias_standard_error"] is None
    assert "## Calibration" in (record.run_dir / "summary.md").read_text()


def test_a_study_that_fails_keeps_the_mocks_it_has_finished(example_dir, tmp_path, monkeypatch):
    import bayesian_pocketknife.closure as closure

    run_mock, done = closure._run_mock, []

    def second_fails(*args):
        if done:
            raise RuntimeError("no more memory")
        done.append(run_mock(*args))
        return done[-1]

    monkeypatch.setattr(closure, "_run_mock", second_fails)
    with pytest.raises(RuntimeError, match="no more memory"):
        _run(_setup(example_dir, tmp_path, mocks=3))
    run = next((tmp_path / "results").glob("synthetic_example-closure/*/"))
    kept = pd.read_csv(run / "closure" / "mocks.csv")
    assert kept["mock"].tolist() == [0] and kept["mean_theta_1"][0] == pytest.approx(done[0]["mean_theta_1"])
    status = json.loads((run / "status.json").read_text())
    assert status["status"] == "failed" and status["failed_stage"] == "mocks"


def test_a_study_failed_by_its_flags_names_the_stage(example_dir, tmp_path, monkeypatch):
    import bayesian_pocketknife.closure as closure

    real = closure.calibration_summary
    monkeypatch.setattr(closure, "calibration_summary", lambda *a, **k: {**real(*a, **k), "flags": ["joint: a flag"]})
    with pytest.raises(CalibrationCheckError, match="joint: a flag"):
        _run(_setup(example_dir, tmp_path, mocks=1, on_diagnostic_flags="fail"))
    run = next((tmp_path / "results").glob("synthetic_example-closure/*/"))
    status = json.loads((run / "status.json").read_text())
    assert status["status"] == "failed" and status["failed_stage"] == "calibration"
    assert "failed in stage calibration" in (run / "run.log").read_text()
    assert (run / "summary.md").is_file()


def test_the_sampled_rms_z_is_weighted_as_the_calibration_is():
    """Two mocks far out in the prior's tail, with large errors, count little; the linear columns count all equally."""
    z = np.array([0.5, -1.0, 1.0, 6.0, -6.0])
    weights = np.array([2.0, 1.5, 1.5, 0.0, 0.0])
    mocks = pd.DataFrame({"mean_a": z, "truth_a": 0.0, "sd_a": 1.0, "linear_z_a": z, "linear_z2_averaged_a": z**2,
                          "linear_model_share_a": 0.5, "linear_model_z_a": z, "linear_rank": 1, "linear_joint_chi2": z**2,
                          **{f"linear_joint_coverage_{level}": 0.5 for level in LEVELS}})
    plain = linear_summary(mocks, ("a",))
    weighted = linear_summary(mocks.assign(prior_weight=weights), ("a",))
    rms = np.sqrt(np.mean(z**2))
    assert plain["parameters"]["a"]["rms_z_sampled"] == pytest.approx(rms)
    assert weighted["parameters"]["a"]["rms_z_sampled"] == pytest.approx(np.sqrt(np.average(z**2, weights=weights)))
    assert weighted["parameters"]["a"]["rms_z_linear"] == pytest.approx(rms)
    assert "except in rms_z_sampled" in weighted["note"] and "except" not in plain["note"]
    assert any("weighted with the prior" in line for line in _linear_lines(weighted, True, True))
    assert not any("weighted with the prior" in line for line in _linear_lines(plain, True))


def _parallel(order, stop_after=None):
    """joblib's Parallel in this process: the results come back in another order, as from workers of unequal speed."""
    def parallel(n_jobs, backend, return_as=None):
        def run(calls):
            calls = list(calls)
            if return_as is None:  # the emulators' fits
                return [function(*args, **kwargs) for function, args, kwargs in calls]
            assert (n_jobs, backend, return_as) == (2, "loky", "generator_unordered")
            return mocks(calls)

        def mocks(calls):
            for i, k in enumerate(order(len(calls))):
                if i == stop_after:
                    raise RuntimeError("a worker died")
                function, args, kwargs = calls[k]
                yield function(*args, **kwargs)

        return run

    return parallel


def test_mocks_in_parallel_are_kept_as_they_finish(example_dir, tmp_path, monkeypatch):
    """The workers returned several mocks at once and in order: a study that was stopped lost those done."""
    config = example_dir / "config.yaml"
    edit_yaml(config, lambda c: (c["inference"]["settings"].update(nwalkers=8, nsteps=60, discard=20),
                                 c["emulator"]["settings"].update(optimizer_restarts=0)))

    def study(name, jobs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_closure(config, output_root=tmp_path / name, mocks=6, jobs=jobs)

    one = study("one", 1).mocks.drop(columns="seconds")
    monkeypatch.setattr(closure_module, "Parallel", _parallel(lambda n: [4, 0, 5, 2, 3, 1]))
    pd.testing.assert_frame_equal(study("two", 2).mocks.drop(columns="seconds"), one)
    monkeypatch.setattr(closure_module, "Parallel", _parallel(lambda n: [4, 0, 5, 2, 3, 1], stop_after=3))
    with pytest.raises(RuntimeError, match="a worker died"):
        study("stopped", 2)
    [table] = (tmp_path / "stopped").glob("*/*/closure/mocks.csv")
    assert pd.read_csv(table)["mock"].tolist() == [0, 4, 5]
