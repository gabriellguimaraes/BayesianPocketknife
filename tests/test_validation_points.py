"""Closure at validation points: points simulated apart from the design, with random
numbers of their own, as mock truths for the full-design emulator, and the joint check of that
emulator at all of them (``closure.truths: validation_points``)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import block_diag

from bayesian_pocketknife.cli import main
from bayesian_pocketknife.closure import (
    _linearized,
    _mock_seeds,
    calibration_summary,
    linear_check,
    mock_problem,
    plan_validation_points,
    run_closure,
    shared_error_correlation,
    shared_error_tests,
)
import bayesian_pocketknife.closure as closure_module
import bayesian_pocketknife.validation as validation_module
from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator, output_scale_for
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeWarning
from bayesian_pocketknife.runner import derive_seeds
from bayesian_pocketknife.validation import (
    DirectionTerms,
    _excess_z,
    direction_chi2,
    factor_interval,
    joint_factor,
    solve_inflation,
    validation_point_check,
    validation_point_terms,
)

from .conftest import ROOT, edit_yaml

CRN = ROOT / "examples" / "synthetic_crn"
SHARED = "design_correlated_standard_errors"
FAST = {"nwalkers": 12, "nsteps": 600, "discard": 200, "moves": [{"type": "de"}], "initialization": "optimized",
        "optimization": {"candidates": 256, "starts": 4}}
N_POINTS = 10
N_REPLICATES = 40


@pytest.fixture(scope="module")
def crn():
    spec = importlib.util.spec_from_file_location("crn_generate_validation", CRN / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_h5(path, ids, observables, replicates, kind="banks"):
    with h5py.File(path, "w") as handle:
        handle.create_dataset("design_id", data=np.array(ids, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("observable_id", data=np.array(observables, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("replicates", data=replicates)
        if kind is not None:
            handle.attrs["kind"] = kind


def validation_banks(crn, points, replicates: int = N_REPLICATES, seed: int = 4242, shared: bool = False):
    """Banks at the validation points, (n, m, R): each point with random numbers of its own (seeded apart
    from the design's and from each other's), or with ``shared`` the same ones at every point, as the
    design's common random numbers."""
    if shared:
        return crn.simulate_replicates(points, replicates, seed=seed)
    return np.concatenate([crn.simulate_replicates(points[i:i + 1], replicates, seed=[seed, i])
                           for i in range(len(points))])


def write_validation_points(crn, out: Path, n: int = N_POINTS, replicates: int = N_REPLICATES, seed: int = 4242,
                            shared: bool = False):
    """Validation points of the CRN example: their own Latin hypercube and their own random numbers,
    written next to the example's files."""
    points = crn.design_points(n, seed=77)
    banks = validation_banks(crn, points, replicates, seed, shared)
    ids = [f"v{i:02d}" for i in range(n)]
    rows = ["design_id," + ",".join(p[0] for p in crn.PARAMETERS)]
    rows += [f"{d}," + ",".join(repr(float(v)) for v in x) for d, x in zip(ids, points)]
    (out / "validation_design.csv").write_text("\n".join(rows) + "\n")
    rows = ["design_id,observable_id,value"]
    rows += [f"{d},{o},{float(v)!r}" for d, y in zip(ids, banks.mean(axis=2)) for o, v in zip(crn.OBSERVABLE_IDS, y)]
    (out / "validation_simulations.csv").write_text("\n".join(rows) + "\n")
    _write_h5(out / "validation_replicates.h5", ids, crn.OBSERVABLE_IDS, banks)
    return ids, points, banks


def _use_validation_points(config):
    config["closure"] = {**config.get("closure", {}), "truths": "validation_points"}
    config["inputs"].update(validation_design="validation_design.csv",
                            validation_simulations="validation_simulations.csv",
                            validation_replicates="validation_replicates.h5")


@pytest.fixture
def val_dir(crn, tmp_path: Path) -> Path:
    """The CRN example as 120 banks, with 10 validation points."""
    out = tmp_path / "validation"
    crn.write_example(out, replicates=120)
    write_validation_points(crn, out)

    def change(config):
        _use_validation_points(config)
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["closure"].update(mocks=4, inference=dict(FAST))

    edit_yaml(out / "config.yaml", change)
    return out


def _dataset(directory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_dataset(load_config(directory / "config.yaml"))


def _emulator(dataset, k=3, seed=1):
    settings = PCAGPSettings(pca_components=k, optimizer_restarts=1, training_noise=SHARED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PCAGPEmulator(settings, seed=seed).fit(dataset.training_data())


# --------------------------------------------------------------------------- inputs


def test_validation_points_are_read_with_their_noise(val_dir, crn):
    dataset = _dataset(val_dir)
    points = dataset.validation_points
    expected = crn.design_points(N_POINTS, seed=77)
    banks = validation_banks(crn, expected)
    assert points.ids == tuple(f"v{i:02d}" for i in range(N_POINTS))
    np.testing.assert_allclose(points.design, expected)
    np.testing.assert_allclose(points.simulations, banks.mean(axis=2), rtol=1e-15)
    # Banks: the covariance of their mean, cov(one bank) / R.
    i = 3
    np.testing.assert_allclose(points.noise_cov[i], np.cov(banks[i]) / N_REPLICATES, rtol=1e-10)
    assert points.info["kind"] == "banks" and points.info["n_replicates"] == N_REPLICATES
    # Measured: 0.013 median (independent points: about +-0.024).
    assert abs(points.info["noise_correlation_between_points"]["median"]) < 0.08


def test_noise_shared_between_validation_points_warns(val_dir, crn):
    """The same random numbers at every validation point (the design's CRN scheme reused) make their
    noise correlate (0.92 here), which the joint check and the shared-error tests take as independent."""
    write_validation_points(crn, val_dir, shared=True)
    with pytest.warns(PocketknifeWarning, match="correlated between points"):
        dataset = load_dataset(load_config(val_dir / "config.yaml"))
    assert dataset.validation_points.info["noise_correlation_between_points"]["median"] > 0.8


def test_bootstrap_replicates_give_their_own_covariance(val_dir):
    dataset = _dataset(val_dir)
    with h5py.File(val_dir / "validation_replicates.h5", "a") as handle:
        handle.attrs["kind"] = "bootstrap"
        replicates = handle["replicates"][()]
    points = _dataset(val_dir).validation_points
    np.testing.assert_allclose(points.noise_cov[0], np.cov(replicates[0]), rtol=1e-10)
    np.testing.assert_allclose(points.noise_cov[0], N_REPLICATES * dataset.validation_points.noise_cov[0], rtol=1e-10)


def _shift_point_outside(directory):
    lines = (directory / "validation_design.csv").read_text().splitlines()
    first = lines[1].split(",")
    first[1] = "-5.0"
    lines[1] = ",".join(first)
    (directory / "validation_design.csv").write_text("\n".join(lines) + "\n")


def _drop_value(directory):
    lines = (directory / "validation_simulations.csv").read_text().splitlines()
    (directory / "validation_simulations.csv").write_text("\n".join(lines[:-1]) + "\n")


def _add_standard_error(directory):
    lines = (directory / "validation_simulations.csv").read_text().splitlines()
    out = [lines[0] + ",standard_error"] + [line + ",0.1" for line in lines[1:]]
    (directory / "validation_simulations.csv").write_text("\n".join(out) + "\n")


def _no_kind(directory):
    with h5py.File(directory / "validation_replicates.h5", "a") as handle:
        del handle.attrs["kind"]


def _missing_point(directory):
    with h5py.File(directory / "validation_replicates.h5", "r") as handle:
        ids = [v.decode() for v in handle["design_id"][()]]
        observables = [v.decode() for v in handle["observable_id"][()]]
        replicates = handle["replicates"][()]
    _write_h5(directory / "validation_replicates.h5", ids[1:], observables, replicates[1:])


@pytest.mark.parametrize("mutate, message", [
    (_shift_point_outside, "outside the prior support"),
    (_drop_value, "every validation point x every observable is required"),
    (_add_standard_error, "unsupported column(s) 'standard_error'"),
    (_no_kind, "root attribute 'kind'"),
    (_missing_point, "every design_id is required"),
])
def test_invalid_validation_points_are_rejected(val_dir, mutate, message):
    mutate(val_dir)
    with pytest.raises(InputError) as error:
        _dataset(val_dir)
    assert message in str(error.value)


def test_configuration_rules(val_dir):
    def without(name):
        return lambda config: config["inputs"].pop(name)

    path = val_dir / "config.yaml"
    edit_yaml(path, without("validation_replicates"))
    with pytest.raises(ConfigError, match="inputs.validation_replicates is not given"):
        load_config(path)
    edit_yaml(path, lambda c: c["inputs"].update(validation_replicates="validation_replicates.h5"))
    edit_yaml(path, lambda c: c["closure"].update(truths="design_points"))
    with pytest.raises(ConfigError, match="is given but closure.truths is 'design_points'"):
        load_config(path)
    edit_yaml(path, lambda c: c["closure"].update(truths="validation_points", held_out_banks=2))
    with pytest.raises(ConfigError, match="closure.held_out_banks applies to design-point mocks"):
        load_config(path)


# --------------------------------------------------------------------------- the emulator between points


def test_joint_covariance_matches_a_direct_posterior(val_dir):
    """Numpy oracle for the cross-point blocks: score j's GP error covariance between points is
    sd_j^2 (k(x_p, x_q) - k_p^T K^-1 k_q) (normalize_y, K with the learned independent noise); the output
    covariance is that through W, plus the realized noise Phi_p Phi_q^T (the training factor averaged with
    normalized Gaussian weights), plus the truncation covariance on the diagonal blocks."""
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    state = emulator._state
    W, scale, sd = state["components"], state["output_scale"], state["score_sd"]
    m = len(scale)
    points = dataset.validation_points.design[:4]
    unit = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    expected = np.zeros((4, m, 4, m))
    for j, gp in enumerate(state["gps"]):
        X = gp.X_train_
        level = state["gp_info"][j]["independent_noise_normalized"]
        K = gp.kernel_(X) + (gp.alpha + level) * np.eye(len(X))
        kt = gp.kernel_(X, unit)
        cov = sd[j] ** 2 * (gp.kernel_(unit) - kt.T @ np.linalg.solve(K, kt))
        expected += cov[:, None, :, None] * np.outer(W[j], W[j])[None, :, None, :]
    d2 = ((((unit[:, None, :] - state["noise_train_inputs"][None]) / state["factor_length_scales"]) ** 2)).sum(-1)
    w = np.exp(-0.5 * (d2 - d2.min(axis=1, keepdims=True)))
    Phi = np.einsum("pi,ilr->plr", w / w.sum(axis=1, keepdims=True), state["noise_factor_train"])
    expected += np.einsum("plr,qar->plqa", Phi, Phi)
    for p in range(4):
        expected[p, :, p, :] += state["truncation_cov"]
    expected *= scale[None, :, None, None] * scale[None, None, None, :]
    joint = emulator.joint_covariance(points)
    np.testing.assert_allclose(joint, expected, rtol=1e-6, atol=1e-10 * np.abs(expected).max())
    prediction = emulator.predict(points)
    for p in range(4):
        np.testing.assert_allclose(joint[p, :, p, :], prediction.cov[p], rtol=1e-8,
                                   atol=1e-12 * np.abs(prediction.cov).max())
    # The shared noise correlates the points strongly here: most of each error is common to all.
    corr = joint.reshape(4 * m, 4 * m) / np.sqrt(np.outer(np.diag(joint.reshape(4 * m, 4 * m)),
                                                          np.diag(joint.reshape(4 * m, 4 * m))))
    assert np.median([corr[l, m + l] for l in range(m)]) > 0.3


def test_joint_covariance_without_shared_noise(example_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = load_config(example_dir / "config.yaml")
        dataset = load_dataset(config)
        settings = config.emulator.settings
        emulator = PCAGPEmulator(settings, seed=1).fit(dataset.training_data(),
                                                       output_scale_for(settings, dataset.measurement_cov))
    points = dataset.design[:5] * 0.9 + 0.1 * dataset.design[5:10]
    joint = emulator.joint_covariance(points)
    n, m = joint.shape[:2]
    prediction = emulator.predict(points)
    for p in range(n):
        np.testing.assert_allclose(joint[p, :, p, :], prediction.cov[p], rtol=1e-8,
                                   atol=1e-12 * np.abs(prediction.cov).max())
    np.testing.assert_allclose(emulator.joint_covariance(points[[1, 3]])[0, :, 1, :], joint[1, :, 3, :],
                               rtol=1e-8, atol=1e-12 * np.abs(joint).max())
    assert np.linalg.eigvalsh(joint.reshape(n * m, n * m)).min() > -1e-10 * np.abs(joint).max()


# --------------------------------------------------------------------------- the joint check


def test_the_joint_check_is_calibrated_and_the_independent_one_is_not(val_dir):
    """Residuals drawn from the emulator's own joint error model at factor a (plus the points' noise):
    the joint excess z has mean 0 and sd 1, the factor estimates scatter around a, and the 95 % interval
    covers it; treating the correlated points as independent gives an excess z with sd well above 1."""
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    joint, single = validation_point_terms(emulator, dataset.validation_points, dataset.scale_powers)
    n = dataset.validation_points.n_point
    C = np.asarray(dataset.measurement_cov)
    C_joint = block_diag(*([C] * n))
    m = C.shape[0]
    rng = np.random.default_rng(7)
    for a in (1.0, 2.5):
        L = np.linalg.cholesky(a * joint.emulator_cov + joint.other_cov + 1e-12 * np.eye(n * m))
        z_joint, z_single, factors, covered = [], [], [], []
        for draw in range(150):
            e = L @ rng.standard_normal(n * m)
            terms = DirectionTerms(e, joint.emulator_cov, joint.other_cov, joint.jacobian)
            d = direction_chi2(terms, C_joint, a)
            z_joint.append((d["observed"] - d["expected"]) / np.sqrt(d["variance"]))
            parts = [direction_chi2(DirectionTerms(e[i * m:(i + 1) * m], t.emulator_cov, t.other_cov, t.jacobian),
                                    C, a) for i, t in enumerate(single)]
            z_single.append((sum(p["observed"] for p in parts) - sum(p["expected"] for p in parts))
                            / np.sqrt(sum(p["variance"] for p in parts)))
            if draw < 40:
                factors.append(solve_inflation([terms], C_joint))
                interval = factor_interval(terms, C_joint)
                covered.append(interval["lower"] <= a <= interval["upper"])
        # Measured (a = 1 / 2.5): joint z mean 0.01 / -0.06, sd 1.02 / 1.00; as independent points sd
        # 1.58 / 1.59 (the emulator errors of one observable correlate 0.66 between points on average);
        # interval coverage 39 and 38 of 40. One draw's factor is noisy and skewed (median 0.69 / 2.21,
        # 16-84 % 0.27-2.12 / 1.24-4.59), which is why the report leads with the interval.
        assert abs(np.mean(z_joint)) < 0.3 and 0.75 < np.std(z_joint) < 1.3
        assert np.std(z_single) > 1.3
        assert 0.35 * a < np.median(factors) < 1.6 * a
        assert np.mean(covered) >= 0.85


def test_check_flags_a_factor_outside_its_interval(val_dir):
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    check = validation_point_check(emulator, dataset, 1.0)
    interval = check["joint"]["factor_interval"]
    assert check["n_points"] == N_POINTS and len(check["points"]) == N_POINTS
    assert check["joint"]["factor"] is not None and interval["lower"] < check["joint"]["factor"] < interval["upper"]
    assert (check["flags"] == []) == (interval["lower"] <= 1.0 <= interval["upper"])
    huge = validation_point_check(emulator, dataset, 99.0)
    assert len(huge["flags"]) == 1 and "wider than needed" in huge["flags"][0]


def test_the_summary_says_when_the_check_has_no_covariance_between_points(val_dir):
    """As with surmise: the errors at different points are then independent in the joint numbers too."""
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)

    def text():
        check = validation_point_check(emulator, dataset, 1.0)
        return check, "\n".join(closure_module._validation_check_lines(SimpleNamespace(point_check=check)))

    _, given = text()
    assert "with the emulator's covariance between the points" in given and "the joint numbers above are the test" in given
    assert "gives no covariance" not in given
    _, terms = validation_point_terms(emulator, dataset.validation_points, dataset.scale_powers)
    none, alone = validation_point_terms(emulator, dataset.validation_points, dataset.scale_powers, jointly=False)
    assert none is None
    for a, b in zip(terms, alone):
        np.testing.assert_allclose(a.emulator_cov, b.emulator_cov, rtol=1e-6, atol=1e-10)
        np.testing.assert_array_equal(a.residual, b.residual)

    def independent(points):
        cov = PCAGPEmulator.predict(emulator, points).cov
        joint = np.zeros((len(cov), cov.shape[1]) * 2)
        joint[np.arange(len(cov)), :, np.arange(len(cov)), :] = cov
        return joint

    emulator.gives_covariance_between_points, emulator.joint_covariance = False, independent
    check, given = text()
    assert check["joint"]["factor"] == pytest.approx(check["as_independent_points"]["factor"], rel=1e-3)
    assert "This emulator gives no covariance between points" in given and "too narrow" in given
    assert "with the emulator's covariance" not in given and "the joint numbers above are the test" not in given


# --------------------------------------------------------------------------- the study


def test_mocks_take_the_validation_points_truths_and_noise(val_dir):
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    points = dataset.validation_points
    target = (points.simulations[2], points.noise_cov[2])
    problem, truth = mock_problem(dataset, emulator, 2, np.random.default_rng(0), target=target,
                                  point=points.design[2])
    np.testing.assert_allclose(truth[dataset.emulated_index], points.design[2])
    np.testing.assert_allclose(problem.measurement_cov, dataset.measurement_cov + points.noise_cov[2])
    with pytest.raises(ValueError, match="needs its target"):
        mock_problem(dataset, emulator, 2, np.random.default_rng(0), point=points.design[2])
    plan = plan_validation_points(dataset, 4, 11)
    assert sorted(plan.loc[plan["mock"] >= 0, "mock"]) == [0, 1, 2, 3] and (plan["fold"] == -1).all()


def test_shared_error_tests_are_calibrated_and_independent_mocks_are_not(val_dir):
    """Simulated values drawn from the emulator's own joint error model at all validation points (factor a,
    plus the points' noise) and a fresh measurement draw per mock: the linearized z of each mock
    (linear_check, its own code) has the correlation shared_error_correlation predicts, so the bias z of
    the shared-error test has sd 1 and its spread and joint p-values are uniform; the standard error of
    independent mocks understates the scatter of the mean."""
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    points = dataset.validation_points
    n, m, D, names = points.n_point, dataset.n_observable, dataset.n_parameter, dataset.parameter_names
    seeds = _mock_seeds(11, n)
    mean = emulator.predict(points.design).mean
    rng = np.random.default_rng(3)
    for a in (1.0, 3.0):
        correlation, sds = shared_error_correlation(dataset, emulator, a, True, [(i, seeds[i]) for i in range(n)])
        np.testing.assert_allclose(correlation.reshape(n * D, n * D).diagonal(), 1.0)
        cov = a * emulator.joint_covariance(points.design)
        cov[np.arange(n), :, np.arange(n), :] += points.noise_cov
        L = np.linalg.cholesky(cov.reshape(n * m, n * m) + 1e-12 * np.eye(n * m))
        bias_z, independent_z, spread_p, joint_chi2, joint_p = [], [], [], [], []
        for draw in range(200):
            simulated = mean + (L @ rng.standard_normal(n * m)).reshape(n, m)
            z = np.empty((n, D))
            for i in range(n):
                problem, truth = mock_problem(dataset, emulator, i, np.random.default_rng([draw, i]), True,
                                              (simulated[i], points.noise_cov[i]), a, points.design[i])
                row = linear_check(problem, dataset, truth, simulated[i], np.random.default_rng(0))
                z[i] = [row[f"linear_z_{name}"] for name in names]
            tests = shared_error_tests(z, correlation, None, names, 0.01, (sds, sds))
            bias_z.append([tests["parameters"][name]["bias"]["z"] for name in names])
            spread_p.append([tests["parameters"][name]["spread"]["p_value"] for name in names])
            independent_z.append(z.mean(axis=0) / (z.std(axis=0, ddof=1) / np.sqrt(n)))
            joint_chi2.append(tests["joint"]["chi2"])
            joint_p.append(tests["joint"]["p_value"])
        bias_z, spread_p, independent_z = np.array(bias_z), np.array(spread_p), np.array(independent_z)
        # Measured (a = 1 / 3): bias z mean within 0.03, sd 1.00, 1.05 / 1.00, 1.03 (theta_1, theta_2);
        # independent-mocks z sd 2.07, 1.34 / 2.81, 1.52 (theta_1's errors correlate 0.19 / 0.33 between
        # mocks on average: 3.7 / 2.5 effective mocks of 10); spread p < 0.1 in 6.5-11 % of draws; joint
        # chi2 mean 2.05 / 2.05 on 2, p < 0.1 in 9.5 / 11 %.
        assert np.all(np.abs(bias_z.mean(axis=0)) < 0.2)
        assert np.all((0.85 < bias_z.std(axis=0)) & (bias_z.std(axis=0) < 1.15))
        assert independent_z[:, 0].std() > 1.6
        assert np.all((0.03 < np.mean(spread_p < 0.1, axis=0)) & (np.mean(spread_p < 0.1, axis=0) < 0.18))
        assert 1.6 < np.mean(joint_chi2) < 2.4 and 0.03 < np.mean(np.array(joint_p) < 0.1) < 0.18


def _shifted_mocks(z):
    """Mock rows whose standardized errors are z (truth 0, sd 1), with uniform joint HPD levels."""
    n = len(z)
    return pd.DataFrame({"mock": range(n), "hpd_level": (np.arange(n) + 0.5) / n, "n_flags": np.zeros(n, dtype=int),
                         "truth_a": np.zeros(n), "mean_a": z, "sd_a": np.ones(n), "quantile_a": stats.norm.cdf(-z)})


def test_shared_error_verdicts_replace_the_uniformity_ones():
    """Thirty mocks all shifted the same way: a uniformity test calls it overconfident, but if the mocks'
    errors correlate 0.8 a common shift that size is expected; uncorrelated, it is a bias."""
    n = 30
    z = 1.5 + 0.45 * np.random.default_rng(5).standard_normal(n)
    correlated = np.full((n, n), 0.8)
    np.fill_diagonal(correlated, 1.0)
    shared = calibration_summary(_shifted_mocks(z), ("a",), shared_correlation=correlated[:, None, :, None])
    info = shared["quantities"]["a"]
    assert info["uniformity_verdict"].startswith("overconfident")
    assert info["verdict"] == "consistent with calibration" and shared["flags"] == []
    assert info["bias_standard_error"] == pytest.approx(np.sqrt(correlated.mean()))
    assert info["bias_standard_error_independent_mocks"] == pytest.approx(z.std(ddof=1) / np.sqrt(n))
    assert shared["quantities"]["joint"]["verdict"] == "consistent with calibration"
    assert "not used for the verdicts" in shared["uniformity_test"]
    independent = calibration_summary(_shifted_mocks(z), ("a",), shared_correlation=np.eye(n)[:, None, :, None])
    verdict = independent["quantities"]["a"]["verdict"]
    assert "biased (posterior means above the truths)" in verdict and "overconfident" in verdict
    assert independent["quantities"]["joint"]["verdict"].startswith("biased")
    assert len(independent["flags"]) == 2 and all("shared-error test" in f for f in independent["flags"])


def test_closure_at_validation_points_end_to_end(val_dir, tmp_path, capsys):
    edit_yaml(val_dir / "config.yaml", lambda c: c["likelihood"].update(emulator_inflation="cross_validated"))
    assert main(["closure", str(val_dir / "config.yaml")]) in (0, 3)
    out = capsys.readouterr().out
    assert "closure study completed: 4 mocks" in out and "validation points: chi2" in out
    run = next((tmp_path / "results").glob("synthetic_crn_replicates-closure/*/"))
    mocks = pd.read_csv(run / "closure" / "mocks.csv")
    table = pd.read_csv(run / "closure" / "validation_points.csv")
    check = json.loads((run / "closure" / "validation_check.json").read_text())
    assert len(mocks) == 4 and len(table) == N_POINTS and set(mocks["design_id"]) <= set(table["design_id"])
    points = _dataset(val_dir).validation_points
    for _, row in mocks.iterrows():
        i = points.ids.index(row["design_id"])
        assert row["truth_theta_1"] == pytest.approx(points.design[i, 0])
    # The factor is the one `bpk run` cross-validates on the design (same seeds).
    config = load_config(val_dir / "config.yaml")
    from bayesian_pocketknife.validation import cross_validated_inflation

    dataset = _dataset(val_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = cross_validated_inflation(dataset.training_data(), config.emulator.settings,
                                             config.validation.cross_validation_folds, config.validation.seed,
                                             derive_seeds(config.run.seed)["cross_validation"],
                                             dataset.measurement_cov, dataset.scale_powers)
    inflation = json.loads((run / "closure" / "emulator_inflation.json").read_text())
    assert inflation["emulators"][0]["estimate"] == pytest.approx(expected)
    assert check["applied_factor"] == pytest.approx(max(1.0, expected))
    assert (run / "closure" / "folds.csv").exists() is False
    noise = json.loads((run / "data" / "validation_replicates_info.json").read_text())
    assert noise["n_replicates"] == N_REPLICATES and "noise_correlation_between_points" in noise
    summary = (run / "summary.md").read_text()
    assert "## Emulator check at the validation points" in summary and "mocks from validation points" in summary
    assert summary.index("## Emulator check") < summary.index("## Calibration")
    calibration = json.loads((run / "closure" / "calibration.json").read_text())
    assert "share its error" in calibration["note"]
    assert calibration["flags"][: len(check["flags"])] == check["flags"]
    assert calibration["shared_error_test"]["significance"] == pytest.approx(0.01 / 5)
    shared = calibration["quantities"]["theta_1"]["shared_error"]
    assert 1.0 <= shared["bias"]["effective_mocks"] and shared["spread"]["degrees_of_freedom"] > 0
    assert "uniformity_verdict" in calibration["quantities"]["joint"]
    assert "effective mocks" in summary and "shared-error tests" in summary


def test_the_applied_factor_is_judged_by_the_errors_at_it(val_dir):
    """Factor 0 (the emulator uncertainty left out) included, which the interval's search does not reach."""
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    flagged = {}
    for applied in (0.0, 0.3, 1.0, 5.0, 50.0):
        check = validation_point_check(emulator, dataset, applied)
        z, flags = check["joint"]["at_applied_factor"]["excess_z"], check["flags"]
        flagged[applied] = None if not flags else "overconfident" if "overconfident" in flags[0] else "wider"
        assert flagged[applied] == (None if abs(z) < 1.96 else "overconfident" if z > 0 else "wider")
    assert flagged[0.0] == "overconfident" and flagged[1.0] is None and flagged[50.0] == "wider"


def test_without_emulator_uncertainty_the_check_is_judged_at_factor_zero(val_dir):
    """The likelihood then gives the emulator covariance factor 0, not 1: that is the factor the check
    tests, and here it lies below the interval."""
    def change(config):
        config["likelihood"].update(emulator_uncertainty=False)
        config["closure"].update(mocks=2)

    edit_yaml(val_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_closure(val_dir / "config.yaml")
    check = record.point_check
    assert check["applied_factor"] == 0.0
    assert check["joint"]["at_applied_factor"]["chi2_expected"] < check["joint"]["chi2_expected"]
    # `emulator_inflation` is refused without the emulator uncertainty: no text may point to it.
    assert len(check["flags"]) == 1 and "set likelihood.emulator_uncertainty: true" in check["flags"][0]
    summary = (record.run_dir / "summary.md").read_text()
    assert "leaves out the emulator uncertainty" in summary and "see `likelihood.emulator_inflation`" not in summary
    # These mocks carry random numbers of their own: they do show the error of the shared noise.
    caveat = next(line for line in summary.splitlines() if line.startswith("**Caveat:**"))
    assert "random numbers of their own" in caveat and "validation points: the ignored error" in caveat
    assert "held-out design points" not in caveat and "optimistic" not in caveat


def test_bpk_validate_reads_the_validation_points(val_dir, capsys):
    assert main(["validate", str(val_dir / "config.yaml")]) == 0
    _shift_point_outside(val_dir)
    assert main(["validate", str(val_dir / "config.yaml")]) == 2


# --------------------------------------------------------------------------- the prior, limits, untested parameters


def test_a_direction_left_to_the_prior_is_no_bias(val_dir):
    """One PCA component for two parameters: a direction is left to the prior, where the posterior mean errs by
    the prior's width.  Without the prior the assumed errors of the two parameters are +-1 correlated within a
    mock, which the posterior means are not.  Posterior means of the exact linear-Gaussian analysis, with errors
    drawn from the likelihood's model, must pass the tests."""
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset, k=1)
    points, names = dataset.validation_points, dataset.parameter_names
    n, m, D = points.n_point, dataset.n_observable, dataset.n_parameter
    seeds = _mock_seeds(11, n)
    correlation, sds = shared_error_correlation(dataset, emulator, 1.0, True, [(i, seeds[i]) for i in range(n)])
    np.testing.assert_allclose(correlation.reshape(n * D, n * D).diagonal(), 1.0)
    precision = np.diag([1 / p.prior.sd**2 for p in dataset.parameters])
    lins = []
    for i in range(n):
        problem, truth = mock_problem(dataset, emulator, i, np.random.default_rng(int(seeds[i][0])), True,
                                      (points.simulations[i], points.noise_cov[i]), 1.0, points.design[i])
        lins.append(_linearized(problem, dataset, truth))
    assert all(lin.rank == 1 for lin in lins)
    covariances = [np.linalg.inv(lin.fisher + precision) for lin in lins]
    cov = emulator.joint_covariance(points.design)
    cov[np.arange(n), :, np.arange(n), :] += points.noise_cov + np.asarray(dataset.measurement_cov)
    L = np.linalg.cholesky(cov.reshape(n * m, n * m) + 1e-12 * np.eye(n * m))
    rng = np.random.default_rng(4)
    for i, (lin, P) in enumerate(zip(lins, covariances)):
        free = lin.covariance[0, 1] / np.sqrt(lin.covariance[0, 0] * lin.covariance[1, 1])
        assert abs(free) == pytest.approx(1.0) and abs(correlation[i, 0, i, 1]) < 0.999
        # The factor applied is 1, so the errors have the posterior covariance (F + L)^-1.
        assert correlation[i, 0, i, 1] == pytest.approx(P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), rel=1e-6)
    flagged, spread_p, draws = 0, [], 200
    for _ in range(draws):
        e = (L @ rng.standard_normal(n * m)).reshape(n, m)
        # Truths drawn from the prior: the prior mean minus the truth has the prior's covariance.
        offset = rng.standard_normal((n, D)) / np.sqrt(np.diag(precision))
        z = np.array([(P @ (lin.weighted @ e_i + precision @ o)) / np.sqrt(np.diag(P))
                      for lin, P, e_i, o in zip(lins, covariances, e, offset)])
        tests = shared_error_tests(z, correlation, None, names, 0.01, (sds, sds))
        flagged += tests["joint"]["verdict"].startswith("biased")
        spread_p.append([tests["parameters"][name]["spread"]["p_value"] for name in names])
    # Measured with four draw seeds: joint test at 1 %: 0.5-1.5 %; spread p < 0.1 in 8.5-12.5 % of draws.
    low = np.mean(np.array(spread_p) < 0.1, axis=0)
    assert flagged / draws < 0.05 and np.all((0.03 < low) & (low < 0.18))


def test_a_factor_beyond_the_search_is_flagged_however_much_is_applied(val_dir):
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    points = dataset.validation_points
    wrong = dataclasses.replace(dataset, validation_points=dataclasses.replace(points,
                                                                               simulations=1.5 * points.simulations))
    for applied in (99.0, 100.0, 120.0):
        check = validation_point_check(emulator, wrong, applied)
        assert check["joint"]["factor_interval"]["lower"] == 100.0 and check["joint"]["factor_at_limit"] == "upper"
        assert check["joint"]["at_applied_factor"]["excess_z"] > 1.96
        assert len(check["flags"]) == 1 and "overconfident" in check["flags"][0]
        assert "no factor on its covariance up to 100 explains them" in check["flags"][0]
    [flag] = validation_point_check(emulator, wrong, 1e9)["flags"]  # more than any error needs
    assert "need a factor of at least 100 (95 % interval >100 to >100)" in flag and "wider than needed" in flag


def _calibrated_terms(rng):
    """The errors of a correct emulator at a few points, with a scale parameter among the directions: the emulator
    covariance is small along it, and hardly any factor on it changes what is expected there."""
    m, n = 5, int(rng.integers(3, 8))
    A = rng.normal(size=(n * m, 4)) * rng.choice([0.05, 0.2, 0.5])
    S, noise = A @ A.T, np.eye(n * m) * rng.choice([0.01, 0.3])
    mean = rng.uniform(5, 20, size=(n, m))
    J = block_diag(*[np.column_stack([rng.normal(size=(m, 2)), row]) for row in mean])
    residual = np.linalg.cholesky(S + noise) @ rng.normal(size=n * m)
    return DirectionTerms(residual, S, noise, J), np.eye(n * m) * rng.choice([0.05, 1.0])


def test_the_joint_factor_lies_in_its_interval_or_is_none():
    """It was "at least 100 (95 % interval 0.07 to 16.67)" for a fifth of correct emulators with a scale parameter."""
    rng = np.random.default_rng(0)
    undetermined = outside = 0
    for _ in range(300):
        terms, C = _calibrated_terms(rng)
        factor, interval, reason = joint_factor(terms, C)
        assert (factor is None) == (reason is not None)
        low, high = interval["lower"], interval["upper"]
        if factor is not None:
            assert low * 0.999 <= factor <= high * 1.001
        elif low < high:
            assert low < 100 and "no factor up to 100" in reason
            undetermined += 1
        outside += not low <= 1 <= high
        excess = {a: _excess_z(direction_chi2(terms, C, a)) for a in {1.0, low, high}}
        assert (abs(excess[1.0]) < 1.96) == (low <= 1 <= high)
        for end, edge in ((low, interval["lower_at_bracket_edge"]), (high, interval["upper_at_bracket_edge"])):
            assert edge or abs(excess[end]) == pytest.approx(1.96, abs=0.02)
    assert undetermined > 40 and outside < 0.08 * 300


def test_a_check_without_an_estimate_says_so(val_dir, monkeypatch):
    dataset = _dataset(val_dir)
    emulator = _emulator(dataset)
    interval = {"lower": 0.07, "upper": 16.7, "lower_at_bracket_edge": False, "upper_at_bracket_edge": False, "z": 1.96}
    monkeypatch.setattr(validation_module, "joint_factor", lambda terms, C: (None, interval, "the data do not fix it"))
    check = validation_point_check(emulator, dataset, 1.0)
    assert check["joint"]["factor"] is None and check["joint"]["no_estimate"] == "the data do not fix it"
    text = "\n".join(closure_module._validation_check_lines(SimpleNamespace(point_check=check)))
    assert "**no estimate** (95 % interval 0.07 to 16.70): the data do not fix it" in text
    [flag] = validation_point_check(emulator, dataset, 1e4)["flags"]
    assert "need a factor of 0.07 to 16.70 (95 % interval) on its covariance" in flag and "wider than needed" in flag


def test_mocks_without_a_defined_error_are_left_out_and_said_so():
    n = 20
    mocks = _shifted_mocks(np.random.default_rng(2).standard_normal(n) + 2.0)
    mocks.loc[3, "sd_a"] = 0.0
    identity = np.eye(n)[:, None, :, None]
    with np.errstate(divide="ignore"):
        result = calibration_summary(mocks, ("a",), shared_correlation=identity)
    test = result["quantities"]["a"]["shared_error"]
    assert test["mocks_left_out"] == 1 and test["bias"]["effective_mocks"] == pytest.approx(n - 1)
    kept = mocks.drop(index=3)["mean_a"].mean()
    assert test["bias"]["mean"] == pytest.approx(kept)
    assert any("1 of 20 mocks left out" in flag for flag in result["flags"])
    assert any("biased (posterior means above" in flag for flag in result["flags"])
    result = calibration_summary(_shifted_mocks(np.zeros(n)), ("a",), shared_correlation=np.full_like(identity, np.nan))
    assert result["quantities"]["a"]["verdict"].startswith("not tested")
    assert [flag.split(":")[0] for flag in result["flags"]] == ["a", "joint"]


def test_a_joint_check_beyond_the_memory_warns(val_dir, monkeypatch):
    dataset, config = _dataset(val_dir), load_config(val_dir / "config.yaml")
    needed = closure_module.JOINT_CHECK_BYTES * (N_POINTS * dataset.n_observable) ** 2
    for free, warns in ((needed, True), (2 * needed, False), (None, False)):
        monkeypatch.setattr(closure_module, "_available_memory", lambda: free)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            closure_module.closure_preflight(config, dataset, None)
        assert any("GB of memory" in str(w.message) for w in caught) == warns
    monkeypatch.undo()
    assert closure_module._available_memory() is None or closure_module._available_memory() > 0


def test_uneven_validation_points_are_named_as_such(val_dir):
    mocks = _shifted_mocks(np.random.default_rng(2).standard_normal(20)).assign(prior_weight=np.linspace(0.5, 1.5, 20))
    for truths in ("design points", "validation points"):
        result = calibration_summary(mocks, ("a",), {"a": 1e-6}, truths=truths)
        (flag,) = [flag for flag in result["flags"] if "not spread evenly" in flag]
        assert f"the {truths} of a are not spread evenly" in flag and truths in result["weighting"]["assumption"]

    edit_yaml(val_dir / "parameters.yaml", lambda c: c["parameters"][0].update(prior={
        "distribution": "normal", "mean": 0.5, "sd": 0.3, "minimum": 0.0, "maximum": 1.0}))
    edit_yaml(val_dir / "config.yaml", lambda c: c["closure"].update(mocks=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_closure(val_dir / "config.yaml", mocks=3)
    assert "This assumes the validation points are spread evenly" in (record.run_dir / "summary.md").read_text()
    archived = load_config(record.run_dir / "config" / "resolved.yaml")
    assert len(record.mocks) == 3 and archived.closure.mocks == 3  # --mocks is part of the archived study


@pytest.mark.parametrize("shift, count", [(0.0, 10), (0.003, 10), (0.02, 0)])
def test_validation_points_at_design_points_warn(val_dir, shift, count):
    """The same seed for both designs: the emulator is fitted to the runs there and cannot fail at them."""
    design = pd.read_csv(val_dir / "design.csv")
    path = val_dir / "validation_design.csv"
    points = pd.read_csv(path)
    names = [c for c in design.columns if c != "design_id"]
    span = design[names].max() - design[names].min()
    points[names] = (design[names].sort_values(names[0]).iloc[5:5 + len(points)] + shift * span * 0.9).to_numpy()
    points.to_csv(path, index=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_dataset(load_config(val_dir / "config.yaml"))
    texts = [str(w.message) for w in caught if "validation points lie at design points" in str(w.message)]
    assert len(texts) == (count > 0) and all(f"{count} of {len(points)} " in t for t in texts)


def _posterior_of_one_combination(y, u, s, grid=300):
    """Mean and sd of three parameters, uniform between 0 and 1, given the one datum y = u theta + N(0, s^2): the
    last parameter integrated exactly (a truncated normal), the others on a grid."""
    a, b = np.meshgrid(*[(np.arange(grid) + 0.5) / grid] * 2, indexing="ij")
    width = s / u[2]
    centre = (y - u[0] * a - u[1] * b) / u[2]
    low, high = -centre / width, (1 - centre) / width
    mass = np.where(low > 0, stats.norm.sf(low) - stats.norm.sf(high), stats.norm.cdf(high) - stats.norm.cdf(low))
    weight = mass / mass.sum()
    safe = np.where(mass > 1e-200, mass, 1.0)
    first = (stats.norm.pdf(low) - stats.norm.pdf(high)) / safe
    second = (low * stats.norm.pdf(low) - high * stats.norm.pdf(high)) / safe
    c = np.where(mass > 1e-200, centre + width * first, 0.0)
    c2 = np.where(mass > 1e-200, width**2 * (1 + second - first**2) + c**2, 0.0)
    mean = np.array([(weight * x).sum() for x in (a, b, c)])
    return mean, np.sqrt(np.array([(weight * x).sum() for x in (a**2, b**2, c2)]) - mean**2)


def test_the_joint_test_measures_every_mock_in_one_unit():
    """One datum fixes a + 0.5 b + 0.25 c far better than each of the three parameters, whose priors are uniform.  In
    that combination the mean errors nearly cancel, but only in one unit for all mocks: a mock's own posterior sd, which
    a prior bound near the truth shortens to about half the linearized one, spoils it, and exact posteriors were called
    biased."""
    u, s, n, prior_sd = np.array([1.0, 0.5, 0.25]), 0.005, 30, 12**-0.5
    names = ("a", "b", "c")
    linear = np.linalg.inv(np.outer(u, u) / s**2 + np.eye(3) / prior_sd**2)
    linear_sd = np.sqrt(np.diag(linear))
    correlation = np.zeros((n, 3, n, 3))
    correlation[np.arange(n), :, np.arange(n), :] = linear / np.outer(linear_sd, linear_sd)
    rng = np.random.default_rng(8)
    old, new = [], []
    for _ in range(12):
        truths = np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in names])
        fits = [_posterior_of_one_combination(y, u, s) for y in truths @ u + s * rng.standard_normal(n)]
        mean, sd = (np.array([fit[k] for fit in fits]) for k in (0, 1))
        z = (mean - truths) / sd
        old.append(shared_error_tests(z, correlation, None, names, 0.01)["joint"]["p_value"])
        new.append(shared_error_tests(z, correlation, None, names, 0.01, (
            sd / prior_sd, np.tile(linear_sd / prior_sd, (n, 1))))["joint"]["p_value"])
        shifted = shared_error_tests((mean + 4 * s * u / (u @ u) - truths) / sd, correlation, None, names, 0.01, (
            sd / prior_sd, np.tile(linear_sd / prior_sd, (n, 1))))["joint"]
        assert shifted["verdict"].startswith("biased")  # an error of 4 sd in the combination, 0.1 sd in the parameters
    # Of 200 studies 40 % are called biased without the common unit, none with it.
    assert sum(p < 0.01 / 7 for p in old) >= 2 and min(new) > 0.01


def test_the_linearization_does_not_depend_on_the_units_of_the_observables(val_dir):
    """Cross sections in cm^2 beside yields: the matrices span 40 orders of magnitude."""
    from types import SimpleNamespace

    dataset = _dataset(val_dir)
    rng = np.random.default_rng(1)
    m, truth = dataset.n_observable, np.array([p.prior.mean for p in dataset.parameters])
    slopes, noise = rng.normal(size=(m, len(truth))), rng.normal(size=(m, m))
    results = []
    for units in (np.ones(m), np.where(np.arange(m) < m // 2, 1e-26, 1.0)):
        cov = np.outer(units, units) * (np.eye(m) + noise @ noise.T / m)
        problem = SimpleNamespace(
            predict=lambda x: SimpleNamespace(mean=np.atleast_2d(x) @ slopes.T * units, cov=np.zeros((len(x), m, m))),
            scale_factors=lambda x: np.ones((1, m)), scale_index=np.array([], dtype=int), measurement_cov=cov)
        results.append(_linearized(problem, dataset, truth))
    plain, mixed = results
    assert plain.rank == mixed.rank == len(truth)
    np.testing.assert_allclose(mixed.covariance, plain.covariance, rtol=1e-6)
    np.testing.assert_allclose(mixed.fisher, plain.fisher, rtol=1e-6)
    np.testing.assert_allclose(mixed.estimator * units, plain.estimator, rtol=1e-6)
