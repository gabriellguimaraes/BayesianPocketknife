"""Multifidelity emulation: the autoregressive kernel, the emulator, its validation and runs."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor

import bayesian_pocketknife.multifidelity as multifidelity
import bayesian_pocketknife.runner as runner
import bayesian_pocketknife.validation as validation
from bayesian_pocketknife.closure import BankHoldout, _bank_info, closure_preflight, plan_folds, run_closure
from bayesian_pocketknife.comparison import run_comparison
from bayesian_pocketknife.config import Config, MultiFidelitySettings, PCAGPSettings, load_config
from bayesian_pocketknife.data import TrainingData, load_dataset, read_saved_table
from bayesian_pocketknife.emulator import PCAGPEmulator
from bayesian_pocketknife.errors import ConfigError, PocketknifeError, PocketknifeWarning
from bayesian_pocketknife.multifidelity import (
    AutoregressiveKernel,
    FidelityWhiteKernel,
    MultiFidelityEmulator,
    level_kernel,
    load_emulator,
    make_emulator,
    nested_fraction,
    source_output_rescale,
)
from bayesian_pocketknife.report import _section_coverage, _section_emulator, assumptions
from bayesian_pocketknife.runner import check_inputs, package_versions, run_analysis
from bayesian_pocketknife.sensitivity import sobol_bounds
from bayesian_pocketknife.validation import cross_validate, posterior_coverage, validate_holdout

from .conftest import ROOT, edit_yaml
from .test_closure import FAST
from .test_design_noise import _write_factor, assert_same_fit
from .test_validation_points import _use_validation_points, _write_h5

EXAMPLE = ROOT / "examples" / "synthetic_multifidelity"
HAS_EMUKIT = importlib.util.find_spec("emukit") is not None and importlib.util.find_spec("GPy") is not None
needs_emukit = pytest.mark.skipif(not HAS_EMUKIT, reason="Emukit with GPy is not installed (extra 'emukit')")


@pytest.fixture(scope="module")
def mf():
    """The multifidelity example's generator module (target and source models, designs)."""
    spec = importlib.util.spec_from_file_location("mf_generate", EXAMPLE / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runs(X, Y, prefix, source=None, se=None, drop=True):
    return TrainingData(design_ids=tuple(f"{prefix}{i:03d}" for i in range(len(X))), parameter_names=("theta_1", "theta_2"),
                        observable_ids=tuple(f"o{j}" for j in range(Y.shape[1])), design=X, outputs=Y, output_se=se,
                        source=source, drop_source_counterparts=drop)


def _example_training(mf, nested=False, n_target=12):
    target, source = mf.designs(n_target=n_target, nested=nested)
    return _runs(target, mf.target_model(target), "t", _runs(source, mf.source_model(source), "s"))


def _fixed(kernel, theta):
    kernel = clone(kernel)
    kernel.theta = np.asarray(theta, dtype=float)
    return kernel


def _gp(kernel, X, y, alpha=1e-10):
    return GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=alpha).fit(X, y)


def _level(X, level):
    return np.hstack([X, np.full((len(X), 1), float(level))])


# --------------------------------------------------------------------------- the range it was trained on


@pytest.fixture(scope="module")
def narrow(mf):
    """The example with its target runs on theta_1 in [0.2, 0.7] only; the source runs cover the prior."""
    dataset = load_dataset(load_config(EXAMPLE / "config.yaml"))
    target = dataset.design.copy()
    target[:, 0] = 0.2 + 0.5 * target[:, 0]
    training = dataclasses.replace(dataset.training_data(), design=target, outputs=mf.target_model(target))
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=0, multifidelity=MultiFidelitySettings())
    return dataclasses.replace(dataset, design=target), training, settings


def test_extrapolation_is_judged_against_the_target_runs(narrow, tmp_path):
    """Beyond the target runs the discrepancy is extrapolated, even where there are source runs."""
    dataset, training, settings = narrow
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = make_emulator(settings, seed=1).fit(training)
    lower, upper = emulator.training_bounds
    np.testing.assert_array_equal(lower, training.design.min(axis=0))
    np.testing.assert_array_equal(upper, training.design.max(axis=0))
    both = np.vstack([training.design, training.source.design])
    np.testing.assert_array_equal(emulator.input_bounds, [both.min(axis=0), both.max(axis=0)])

    posterior = np.tile([[0.9, 1.0]], (50, 1))  # inside the source runs' range only
    assert training.source.design[:, 0].max() > 0.9 > upper[0]
    with pytest.warns(PocketknifeWarning, match="outside the emulator training bounds"):
        assert posterior_coverage(posterior, dataset, emulator.training_bounds)["fraction_outside_training_bounds"] == 1
    sobol = sobol_bounds(dataset, emulator).set_index("parameter")
    assert (sobol.loc["theta_1", "lower"], sobol.loc["theta_1", "upper"]) == pytest.approx((lower[0], upper[0]))
    assert emulator.metadata()["input_scaling"]["target_upper"] == upper.tolist()

    emulator.save(tmp_path / "new")
    np.testing.assert_array_equal(load_emulator(tmp_path / "new").training_bounds, [lower, upper])
    for key in ("target_lower", "target_upper"):  # as saved before they were stored
        del emulator._state[key]
    emulator.save(tmp_path / "old")
    with pytest.warns(PocketknifeWarning, match="saved without the range of its target runs"):
        np.testing.assert_array_equal(load_emulator(tmp_path / "old").training_bounds, emulator.input_bounds)


def test_held_out_points_beyond_the_target_runs_are_marked(narrow):
    dataset, training, settings = narrow
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = validate_holdout(training, settings, 0.25, split_seed=2, fit_seed=1,
                                  measurement_cov=dataset.measurement_cov)
    held = result.by_point.set_index("design_id")["outside_training_bounds"]
    rows = {i: x for i, x in zip(training.design_ids, training.design)}
    kept = np.array([x for i, x in rows.items() if i not in held.index])
    expected = {i: bool(np.any((rows[i] < kept.min(axis=0)) | (rows[i] > kept.max(axis=0)))) for i in held.index}
    assert held.to_dict() == expected and any(expected.values()) and not all(expected.values())


def test_the_comparison_with_the_target_runs_alone_is_without_inflation(narrow):
    """An inflation factor belongs to the multifidelity emulator: applying it to one side only would favour it."""
    dataset, training, settings = narrow
    metrics = {}
    for inflation in ("none", 4.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics[inflation], _ = cross_validate(training, settings, folds=3, split_seed=1, fit_seed=2,
                                                   measurement_cov=dataset.measurement_cov, inflation=inflation)
    key = "likelihood_chi2_per_observable"
    assert metrics[4.0][key] != pytest.approx(metrics["none"][key], rel=1e-3)
    assert metrics[4.0]["multifidelity"] == pytest.approx(metrics["none"]["multifidelity"])
    assert metrics[4.0]["multifidelity"][key] == pytest.approx(metrics["none"][key])


# --------------------------------------------------------------------------- the kernel


def test_kernel_blocks_and_gradient():
    rng = np.random.default_rng(0)
    X = np.hstack([rng.random((9, 2)), rng.integers(0, 2, (9, 1)).astype(float)])
    kernel = AutoregressiveKernel(level_kernel(2), level_kernel(2), rho=0.7)
    kernel.theta = rng.normal(0.0, 0.5, len(kernel.theta))
    K, dK = kernel(X, eval_gradient=True)
    x, level = X[:, :2], X[:, 2]
    Ks, Kd = kernel.source_kernel(x), kernel.delta_kernel(x)
    rho = kernel.rho
    expected = rho ** (level[:, None] + level[None, :]) * Ks + np.outer(level, level) * Kd
    np.testing.assert_allclose(K, expected, rtol=1e-12)
    np.testing.assert_allclose(kernel.diag(X), np.diag(K), rtol=1e-12)
    np.testing.assert_allclose(kernel(X, X), K, rtol=1e-12)
    # 3 + 3 free hyperparameters (amplitude, two length scales per level; the mean variances are fixed) and rho
    assert len(kernel.theta) == 7 and kernel.bounds.shape == (7, 2)
    theta, h, numeric = kernel.theta.copy(), 1e-6, []
    for i in range(len(theta)):
        up, down = theta.copy(), theta.copy()
        up[i] += h
        down[i] -= h
        numeric.append((kernel.clone_with_theta(up)(X) - kernel.clone_with_theta(down)(X)) / (2 * h))
    np.testing.assert_allclose(np.stack(numeric, axis=2), dK, atol=1e-7)
    with pytest.raises(ValueError, match="fidelity"):
        kernel(np.array([[0.1, 0.2, 0.5]]))


def test_nested_noise_free_prediction_is_the_recursive_one(mf):
    """Le Gratiet and Garnier (2014): with nested designs, no noise and fixed hyperparameters, the joint GP
    predicts the target as rho times the source GP's posterior plus the discrepancy GP's posterior on
    y_T - rho y_S, with variance rho^2 var_S + var_delta."""
    target, source = mf.designs(n_target=6, n_source=15, nested=True)
    yT, yS = mf.target_model(target)[:, 0], mf.source_model(source)[:, 0]
    k_source = _fixed(level_kernel(2), np.log([1.3, 0.4, 0.7]))
    k_delta = _fixed(level_kernel(2), np.log([0.2, 0.9, 0.5]))
    rho = 0.8
    joint = _gp(AutoregressiveKernel(k_source, k_delta, rho=rho), np.vstack([_level(source, 0), _level(target, 1)]),
                np.concatenate([yS, yT]))
    gp_source = _gp(k_source, source, yS)
    counterpart = np.array([np.flatnonzero(np.all(np.isclose(source, x), axis=1))[0] for x in target])
    gp_delta = _gp(k_delta, target, yT - rho * yS[counterpart])
    test = mf.latin_hypercube(30, 7)
    mean, sd = joint.predict(_level(test, 1), return_std=True)
    mean_s, sd_s = gp_source.predict(test, return_std=True)
    mean_d, sd_d = gp_delta.predict(test, return_std=True)
    np.testing.assert_allclose(mean, rho * mean_s + mean_d, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(sd**2, rho**2 * sd_s**2 + sd_d**2, rtol=1e-4, atol=1e-8)


def test_without_rho_the_source_runs_do_not_inform_the_target(mf):
    target, source = mf.designs(n_target=8, n_source=20)
    yT, yS = mf.target_model(target)[:, 3], mf.source_model(source)[:, 3]
    k_source = _fixed(level_kernel(2), np.log([1.0, 0.5, 0.5]))
    k_delta = _fixed(level_kernel(2), np.log([0.5, 0.6, 0.8]))
    joint = _gp(AutoregressiveKernel(k_source, k_delta, rho=1e-9, rho_bounds="fixed"),
                np.vstack([_level(source, 0), _level(target, 1)]), np.concatenate([yS, yT]))
    alone = _gp(k_delta, target, yT)
    test = mf.latin_hypercube(20, 3)
    np.testing.assert_allclose(joint.predict(_level(test, 1)), alone.predict(test), rtol=1e-6, atol=1e-8)


# --------------------------------------------------------------------------- the emulator


def _rmse(emulator, mf, test):
    mean, var = emulator.predict_marginal(test)
    truth = mf.target_model(test)
    return np.sqrt(((truth - mean) ** 2).mean(axis=0)) / truth.std(axis=0), (truth - mean) / np.sqrt(var)


def test_the_source_runs_improve_the_emulator_and_it_is_calibrated(mf):
    settings = PCAGPSettings(pca_components=3, multifidelity={"model": "linear"})
    test = mf.latin_hypercube(300, 9)
    fits = {}
    for n_target in (8, 12):
        training = _example_training(mf, n_target=n_target)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[n_target] = (make_emulator(settings, seed=3).fit(training), PCAGPEmulator(
                settings.model_copy(update={"multifidelity": None}), seed=3).fit(training.without_source()))
    emulator = fits[12][0]
    assert isinstance(emulator, MultiFidelityEmulator)
    # Measured, relative RMSE with / without the source runs: 0.055 / 0.30 with 8 target runs (the source carries
    # the emulator), 0.047 / 0.065 with 12 (this design suits the target runs alone).  rms z with 12: 1.05 (0.80
    # alone); with 8: 1.64 (overconfident, as the target runs alone often are with so few).
    errors = {n: [_rmse(e, mf, test)[0].mean() for e in fits[n]] for n in fits}
    assert errors[8][0] < 0.3 * errors[8][1]
    assert errors[12][0] < errors[12][1]
    z = _rmse(emulator, mf, test)[1]
    assert 0.7 < np.sqrt((z**2).mean()) < 1.4
    training = _example_training(mf)
    meta = emulator.metadata()
    info = meta["multifidelity"]
    assert info["n_target"] == 12 and info["n_source"] == 60 and info["nested_target_points"] == 0
    assert all(0.8 < rho < 1.5 for rho in info["rho"])  # the source's scale relative to the target
    assert meta["pca"]["target_retained_variance_fraction"] > 0.99
    # The prediction is of the target model: its mean, not the source's.
    np.testing.assert_allclose(emulator.output_scaling[0], training.outputs.mean(axis=0))


def test_joint_draws_and_covariance_are_consistent(mf):
    training = _example_training(mf)
    emulator = MultiFidelityEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=1,
                                                   multifidelity={"model": "linear"}), seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator.fit(training)
    points = mf.latin_hypercube(4, 5)
    prediction = emulator.predict(points)
    joint = emulator.joint_covariance(points)
    for p in range(4):
        np.testing.assert_allclose(joint[p, :, p, :], prediction.cov[p], rtol=1e-6, atol=1e-12)
    draws = emulator.sample_component_functions(points, 4000, np.random.default_rng(0))
    np.testing.assert_allclose(draws.mean(axis=0), prediction.component_mean, atol=0.1 * np.sqrt(
        prediction.component_var.max()))
    np.testing.assert_allclose(draws.var(axis=0), prediction.component_var, rtol=0.15)
    scores, residual = emulator.transform_outputs(training.outputs)
    np.testing.assert_allclose(emulator.outputs_from_components(scores) + residual * emulator.output_scaling[1],
                               training.outputs, rtol=1e-10)


def test_save_and_load_round_trip(mf, tmp_path):
    emulator = make_emulator(PCAGPSettings(pca_components=2, optimizer_restarts=0,
                                           multifidelity={"model": "linear"}), seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator.fit(_example_training(mf))
    emulator.save(tmp_path / "emulator")
    loaded = load_emulator(tmp_path / "emulator")
    assert type(loaded) is MultiFidelityEmulator
    points = mf.latin_hypercube(5, 1)
    np.testing.assert_array_equal(loaded.predict(points).cov, emulator.predict(points).cov)
    plain = PCAGPEmulator(PCAGPSettings(pca_components=2, optimizer_restarts=0), seed=2)
    plain.fit(_example_training(mf).without_source()).save(tmp_path / "plain")
    assert type(load_emulator(tmp_path / "plain")) is PCAGPEmulator


def test_noisy_runs_at_both_fidelities(mf):
    """independent_standard_errors: per-run noise at both fidelities is GP observation noise; the emulator
    predicts the latent target model."""
    target, source = mf.designs(n_target=16)
    rng = np.random.default_rng(11)
    se_t = 0.02 * np.abs(mf.target_model(target)) + 0.003
    se_s = 0.02 * np.abs(mf.source_model(source)) + 0.003
    noisy_t = mf.target_model(target) + se_t * rng.standard_normal(se_t.shape)
    noisy_s = mf.source_model(source) + se_s * rng.standard_normal(se_s.shape)
    training = _runs(target, noisy_t, "t", _runs(source, noisy_s, "s", se=se_s), se=se_t)
    settings = PCAGPSettings(pca_components=3, training_noise="independent_standard_errors",
                             multifidelity={"model": "linear"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = make_emulator(settings, seed=4).fit(training)
    noise = emulator.metadata()["training_noise"]
    assert noise["mode"] == "independent_standard_errors" and noise["source_mean_noise_variance_over_output_variance"] > 0
    _, z = _rmse(emulator, mf, mf.latin_hypercube(300, 9))
    # Measured: rms z 1.20 against the noise-free target model.
    assert 0.6 < np.sqrt((z**2).mean()) < 1.6
    with pytest.raises(PocketknifeError, match="source runs' standard errors"):
        make_emulator(settings, seed=4).fit(_runs(target, noisy_t, "t", _runs(source, noisy_s, "s"), se=se_t))


def test_fidelity_white_kernel_blocks_and_gradient():
    X = _level(np.random.default_rng(1).random((5, 2)), 0)
    X = np.vstack([X, _level(np.random.default_rng(2).random((4, 2)), 1)])
    kernel = FidelityWhiteKernel(0.2, 0.05, (1e-3, 1.0), (1e-3, 1.0))
    K, gradient = kernel(X, eval_gradient=True)
    np.testing.assert_allclose(K, np.diag([0.2] * 5 + [0.05] * 4))
    np.testing.assert_allclose(kernel.diag(X), np.diag(K))
    assert np.all(kernel(X, X[:3]) == 0)
    h = 1e-6
    for i in range(2):
        theta = kernel.theta.copy()
        theta[i] += h
        np.testing.assert_allclose((_fixed(kernel, theta)(X) - K) / h, gradient[:, :, i], atol=1e-5)
    fixed = FidelityWhiteKernel(0.0, 0.05, "fixed", (1e-3, 1.0))
    assert fixed(X, eval_gradient=True)[1].shape == (9, 9, 1)


def _bank_runs(mf, n_banks, shared, rep):
    """Both fidelities as the mean of ``n_banks`` banks with common random numbers (the example's
    generator), with their estimated standard errors and factors."""
    target, source = mf.designs()
    rng = np.random.default_rng(500 + rep)
    xi_target = rng.standard_normal((n_banks, mf.RANK))
    xi_source = xi_target if shared else rng.standard_normal((n_banks, mf.RANK))
    runs = []
    for design, fidelity, xi, prefix in ((source, "source", xi_source, "s"), (target, "target", xi_target, "t")):
        banks = mf.simulate_banks(design, fidelity, n_banks, xi, 900 + rep + (fidelity == "source") * 1000)
        mean = banks.mean(axis=2)
        F = (banks - mean[:, :, None]) / np.sqrt(n_banks * (n_banks - 1))
        runs.append(TrainingData(design_ids=tuple(f"{prefix}{i:03d}" for i in range(len(design))),
                                 parameter_names=("theta_1", "theta_2"), observable_ids=tuple(mf.OBSERVABLE_IDS),
                                 design=design, outputs=mean, output_se=np.linalg.norm(F, axis=2),
                                 output_noise_factor=F, source=runs[0] if runs else None))
    return runs[1]


CRN_MF = dict(pca_components=3, optimizer_restarts=1, training_noise="design_correlated_standard_errors",
              multifidelity={"model": "linear"})


def _own_columns(data):
    """``data`` as independent runs: a factor in which every run has columns of its own, zero for the others."""
    n, m = data.outputs.shape
    factor = np.zeros((n, m, n * m))
    for i in range(n):
        factor[i, :, i * m:(i + 1) * m] = np.diag(data.output_se[i])
    return dataclasses.replace(data, output_noise_factor=factor)


def _own_correlations(data):
    n, m = data.outputs.shape
    return dataclasses.replace(data, output_noise_factor=None, output_corr=np.broadcast_to(np.eye(m), (n, m, m)).copy())


def _fit_quietly(training, **settings):
    return _quiet(make_emulator(PCAGPSettings(**{**CRN_MF, **settings}), seed=1).fit, training)


def test_independent_runs_at_both_fidelities_given_as_factors(mf):
    """Neither fidelity shares noise between its runs: the same emulator as with correlated_standard_errors."""
    training = _bank_runs(mf, 20, shared=False, rep=0)
    a = _fit_quietly(dataclasses.replace(_own_columns(training), source=_own_columns(training.source)))
    b = _fit_quietly(dataclasses.replace(_own_correlations(training), source=_own_correlations(training.source)),
                     training_noise="correlated_standard_errors")
    points = mf.latin_hypercube(6, 3)
    assert_same_fit(a.predict(points), b.predict(points))
    assert a.training_noise == b.training_noise == "correlated_standard_errors" and a.semantics == b.semantics
    assert "source_independent_noise_share" not in a.metadata()["training_noise"]


def test_common_random_numbers_at_one_fidelity_only(mf):
    """Each fidelity's noise is treated by whether its own runs share it.  Independent runs: known noise of each
    run on the kernel's diagonal, none learned.  Shared noise: a learned level, only the jitter on the diagonal."""
    training = _bank_runs(mf, 20, shared=False, rep=0)
    noisier = np.where(np.arange(training.n_design) % 4 == 0, 3.0, 1.0)[:, None]
    training = dataclasses.replace(training, output_se=training.output_se * noisier,
                                   output_noise_factor=training.output_noise_factor * noisier[:, :, None])
    nS, points = training.source.n_design, mf.latin_hypercube(6, 3)
    jitter = PCAGPSettings(**CRN_MF).jitter
    fitted = {}
    for name, data in (("target", _own_columns(training)),  # the independent fidelity
                       ("source", dataclasses.replace(training, source=_own_columns(training.source)))):
        emulator = fitted[name] = _fit_quietly(data)
        state, runs = emulator._state, data if name == "target" else data.source
        W, scale = state["components"], state["output_scale"]
        rescale = 1.0 if name == "target" or state["source_output_rescale"] is None else state["source_output_rescale"]
        projected = (runs.output_se * rescale / scale) ** 2 @ (W**2).T  # (run, component)
        for j, (gp, info) in enumerate(zip(state["gps"], state["gp_info"])):
            own, other = (gp.alpha[nS:], gp.alpha[:nS]) if name == "target" else (gp.alpha[:nS], gp.alpha[nS:])
            np.testing.assert_allclose(own, jitter + projected[:, j] / state["score_sd"][j] ** 2, rtol=1e-8)
            np.testing.assert_array_equal(other, jitter)
            shared = "source" if name == "target" else "target"
            assert info["independent_noise_normalized"][name] is None
            assert info["independent_noise_cap_normalized"][name] is None
            assert 0 < info["independent_noise_normalized"][shared] <= info["independent_noise_cap_normalized"][shared]
        noise = emulator.metadata()["training_noise"]
        assert "share a column" in noise["noise_correlation"][name]["independent_runs"]
        assert noise["noise_correlation"][shared]["rank"] == 20
        assert f"The {shared} runs' noise is also correlated between runs" in noise["model"]
        assert f"The {name} runs share no noise" in noise["model"]

    # Independent target runs: the latent prediction has no noise term, the truncation covariance leaves the runs'
    # noise out, and a simulation adds all of its own.
    emulator = fitted["target"]
    state = emulator._state
    assert emulator.training_noise == "correlated_standard_errors" and state["noise_rank"] is None
    assert np.all(emulator.noise_covariance(points) == 0)
    info = state["training_noise_info"]
    assert info["truncation_noise_trace_removed"] > 0 and 0 <= info["source_independent_noise_share"] <= 1
    assert np.trace(emulator.truncation_cov_standardized) < info["truncation_trace_uncorrected"]
    v, W, scale = emulator.predict_components(points)[1], state["components"], state["output_scale"]
    latent = emulator.predict(points)
    np.testing.assert_allclose(latent.cov, (np.einsum("ki,pk,kj->pij", W, v, W) + state["truncation_cov"])
                               * np.outer(scale, scale), rtol=1e-8, atol=1e-12 * np.abs(latent.cov).max())
    F = _own_columns(training).output_noise_factor[:6]
    np.testing.assert_allclose(emulator.predict(points, noise_factor=F).cov - latent.cov,
                               np.einsum("plr,pqr->plq", F, F), rtol=1e-6, atol=1e-10 * np.abs(latent.cov).max())
    joint = emulator.joint_covariance(points)
    np.testing.assert_allclose(joint[1, :, 1, :], latent.cov[1], rtol=1e-8)

    # Independent source runs: the target keeps its realized noise.
    emulator = fitted["source"]
    assert emulator.training_noise == "design_correlated_standard_errors" and emulator._state["noise_rank"] == 20
    assert np.all(np.einsum("pll->pl", emulator.noise_covariance(points)) > 0)
    assert "source_independent_noise_share" not in emulator._state["training_noise_info"]


def test_an_analysis_with_common_random_numbers_at_the_source_only(mf, tmp_path):
    """From the files to the report and the closure study."""
    out = tmp_path / "mf"
    mf.write_example(out, replicates=20)
    dataset = _quiet(load_dataset, load_config(out / "config.yaml"))
    n, m = dataset.simulations.shape
    factor = _own_columns(dataset.training_data()).output_noise_factor
    _write_factor(out / "simulation_correlation.h5", dataset.design_ids, dataset.observable_ids, factor)
    pd.DataFrame({"design_id": np.repeat(dataset.design_ids, m), "observable_id": np.tile(dataset.observable_ids, n),
                  "value": dataset.simulations.ravel(), "standard_error": dataset.simulation_se.ravel()}
                 ).to_csv(out / "simulations.csv", index=False)
    config = _closure_config(out, tmp_path / "results")

    def change(c):
        c["inputs"].pop("simulation_replicates")
        c["inputs"]["simulation_correlation"] = "simulation_correlation.h5"
        c["inference"]["settings"] = dict(FAST)
        c["predictions"] = {"posterior_draws": 50}
        c["sensitivity"] = {"samples": 256, "constraint_points": 20}

    edit_yaml(config, change)
    record = _quiet(run_analysis, config)
    assert record.status == "completed" and record.preflight["runs_that_share_no_noise"] == ["design"]
    assert record.dataset.simulation_corr is not None and record.dataset.source_simulation_noise_factor is not None
    text = (record.run_dir / "summary.md").read_text()
    assert "The design runs share no noise" in text and "fixed per-point GP observation noise" in text
    assert "estimated from 20 banks, correlated between runs, so their realized output is emulated" in text
    assert "This describes the target runs. The source runs' noise is also correlated between runs" in text
    assert not record.validation.prediction_includes_target_noise
    closure = _quiet(run_closure, config)
    assert closure.status == "completed"
    assert "the likelihood adds the target point's own simulation noise covariance" in (
        closure.run_dir / "summary.md").read_text()


def test_common_random_numbers_at_both_fidelities(mf):
    """Each fidelity's realized output is emulated with its own learned independent noise; the latent target
    prediction adds the target runs' realized noise, a target simulation sharing the training random numbers
    its independent share."""
    training = _bank_runs(mf, 20, shared=True, rep=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = make_emulator(PCAGPSettings(**CRN_MF), seed=1).fit(training)
    state = emulator._state
    assert state["noise_rank"] == 20 and state["noise_factor_train"].shape == (12, 9, 20)
    np.testing.assert_allclose(state["noise_train_inputs"], (training.design - state["input_lower"])
                               / (state["input_upper"] - state["input_lower"]))
    for gp, info in zip(state["gps"], state["gp_info"]):
        assert isinstance(gp.kernel_, AutoregressiveKernel)  # the white noise is left out of predictions
        assert set(info["independent_noise_normalized"]) == {"source", "target"}
    noise = emulator.metadata()["training_noise"]
    assert 0 <= noise["independent_noise_share"] <= 1 and 0 <= noise["source_independent_noise_share"] <= 1
    assert "realized output" in noise["model"] and "nothing subtracted" in emulator.metadata()["truncation"]["definition"]
    points = mf.latin_hypercube(3, 4)
    latent = emulator.predict(points)
    W, scale = state["components"], state["output_scale"]
    u, v = emulator.predict_components(points)
    gp_part = (np.einsum("ki,pk,kj->pij", W, v, W) + state["truncation_cov"]) * np.outer(scale, scale)
    np.testing.assert_allclose(latent.cov - gp_part, emulator.noise_covariance(points), rtol=1e-6,
                               atol=1e-12 * np.abs(latent.cov).max())
    factor = training.output_noise_factor[:3]
    noisy = emulator.predict(points, noise_factor=factor)
    np.testing.assert_allclose(noisy.mean, latent.mean)
    F = factor / scale[None, :, None]
    np.testing.assert_allclose(noisy.cov - gp_part, state["private_noise_share"] * np.einsum("plr,pqr->plq", F, F)
                               * np.outer(scale, scale), rtol=1e-6, atol=1e-12 * np.abs(latent.cov).max())
    with pytest.raises(PocketknifeError, match="noise factor must have shape"):
        emulator.predict(points, noise_factor=training.source.output_noise_factor[:3, :, :5])
    joint = emulator.joint_covariance(points)
    np.testing.assert_allclose(joint[1, :, 1, :], latent.cov[1], rtol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("shared", [True, False])
def test_common_random_numbers_multifidelity_is_calibrated(mf, shared):
    """Monte Carlo over bank realizations (20 banks per fidelity): the latent target emulator is calibrated
    against the noise-free target model and beats the target runs alone, whether or not the fidelities share
    their random numbers, which needs no declaration."""
    test = mf.latin_hypercube(40, 9)
    truth = mf.target_model(test)
    result = {"multifidelity": [], "target alone": []}
    for rep in range(6):
        training = _bank_runs(mf, 20, shared, rep)
        for label, data, settings in (
                ("multifidelity", training, PCAGPSettings(**CRN_MF)),
                ("target alone", training.without_source(),
                 PCAGPSettings(**{**CRN_MF, "multifidelity": None}))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prediction = make_emulator(settings, seed=rep).fit(data).predict(test)
            error = truth - prediction.mean
            chi2 = np.mean([e @ np.linalg.solve(c, e) for e, c in zip(error, prediction.cov)]) / error.shape[1]
            result[label].append((chi2, np.mean((error / prediction.sd) ** 2), np.mean(np.abs(error) / np.abs(truth))))
    multi, alone = np.mean(result["multifidelity"], axis=0), np.mean(result["target alone"], axis=0)
    # Measured (10 realizations): full chi2/m 0.99-1.08, rms z 0.93-0.94, relative error 0.033 (target alone 0.038).
    assert multi[0] < 1.4
    assert 0.7 < np.sqrt(multi[1]) < 1.25
    assert multi[2] < alone[2]


def test_generator_reproduces_checked_in_files(mf, tmp_path):
    mf.write_example(tmp_path)
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (EXAMPLE / path.name).read_bytes(), path.name


def test_a_multifidelity_example_from_banks(mf, tmp_path):
    out = tmp_path / "banks"
    mf.write_example(out, replicates=20, shared=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = load_config(out / "config.yaml")
        dataset = load_dataset(config)
    assert config.emulator.settings.training_noise == "design_correlated_standard_errors"
    assert dataset.source_simulation_noise_factor.shape == (60, 9, 20)
    assert dataset.source_simulation_corr_info["n_replicates"] == 20
    training = dataset.training_data()
    assert training.source.output_noise_factor is not None
    with pytest.raises(SystemExit, match="--shared applies to --replicates"):
        mf.write_example(tmp_path / "x", shared=True)


def test_held_out_points_lose_their_source_counterparts(mf):
    nested = _example_training(mf, nested=True)
    held_out = nested.design_ids[:3]
    kept = [d for d in nested.design_ids if d not in held_out]
    subset = nested.subset(kept)
    assert subset.source.n_design == nested.source.n_design - 3
    assert not np.isclose(subset.source.design[:, None, :], nested.design[:3][None]).all(axis=2).any()
    keep = _runs(nested.design, nested.outputs, "t", nested.source, drop=False).subset(kept)
    assert keep.source.n_design == nested.source.n_design
    # Not nested: nothing to drop.
    assert _example_training(mf).subset(kept).source.n_design == 60


def test_multifidelity_needs_source_runs():
    settings = PCAGPSettings(pca_components=2, multifidelity={"model": "linear"})
    X = np.random.default_rng(0).random((6, 2))
    with pytest.raises(PocketknifeError, match="needs source runs"):
        make_emulator(settings).fit(_runs(X, np.column_stack([X, X.sum(axis=1)]), "t"))
    # A held-out fit can lose every source run when the source is small and nested in the held-out points.
    Y = np.column_stack([X, X.sum(axis=1)])
    training = _runs(X, Y, "t", _runs(X[:2], 0.9 * Y[:2], "s"))
    with pytest.raises(PocketknifeError, match="at least 2 source runs; got 0.*source_counterparts"):
        make_emulator(settings).fit(training.subset(list(training.design_ids[2:])))
    # The target-only emulator refuses source runs instead of ignoring them.
    with pytest.raises(PocketknifeError, match="source runs.*must not be ignored"):
        PCAGPEmulator(settings.model_copy(update={"multifidelity": None})).fit(training)


def test_a_source_observable_may_be_constant(tmp_path, mf):
    """A cheap model may leave an effect out: the observable is then constant over the source runs only."""
    config_path = _config(tmp_path, lambda c: None)
    table = config_path.parent / "source_simulations.csv"
    lines = table.read_text().splitlines()
    observable = lines[1].split(",")[1]
    table.write_text("\n".join([lines[0]] + [",".join(line.split(",")[:2] + ["0.0"])
                                              if line.split(",")[1] == observable else line
                                              for line in lines[1:]]) + "\n")
    with pytest.warns(PocketknifeWarning, match=f"{observable}.* constant across these runs"):
        dataset = load_dataset(load_config(config_path))
    assert np.all(dataset.source_simulations[:, dataset.observable_ids.index(observable)] == 0.0)
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=0, multifidelity={"model": "linear"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = make_emulator(settings, seed=1).fit(dataset.training_data())
    assert np.all(np.isfinite(emulator.predict(mf.latin_hypercube(5, 2)).mean))


def test_a_source_parameter_may_be_constant(tmp_path, mf):
    """The source may never vary one of the target's parameters (a value outside the target's range included): only
    the target runs then say what it does.  The same column in the target's design is still an error."""
    config_path = _config(tmp_path, lambda c: None)
    table = config_path.parent / "source_design.csv"
    design = pd.read_csv(table, dtype={"design_id": str})
    name = design.columns[-1]
    low = pd.read_csv(config_path.parent / "design.csv")[name].min()
    design[name] = low - 0.1
    design.to_csv(table, index=False)
    with pytest.warns(PocketknifeWarning, match=f"{name}.* constant across these runs .* at which they were run; only"):
        dataset = load_dataset(load_config(config_path))
    column = dataset.training_data().parameter_names.index(name)
    assert np.all(dataset.source_design[:, column] == low - 0.1)
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=0, multifidelity={"model": "linear"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = make_emulator(settings, seed=1).fit(dataset.training_data())
    # The scaling covers both fidelities, and the emulator interpolates the target runs, whose values depend on it.
    assert emulator.input_bounds[0][column] == low - 0.1
    residual = emulator.predict(dataset.design).mean - dataset.simulations
    assert np.all(residual.std(axis=0) < 0.1 * dataset.simulations.std(axis=0))

    target = config_path.parent / "design.csv"
    design = pd.read_csv(target, dtype={"design_id": str})
    design[name] = low
    design.to_csv(target, index=False)
    with pytest.raises(PocketknifeError, match=f"{name}.* constant across the design"):
        load_dataset(load_config(config_path))


# --------------------------------------------------------------------------- configuration


def _config(tmp_path, change):
    example = tmp_path / "mf"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    edit_yaml(example / "config.yaml", change)
    return example / "config.yaml"


@pytest.mark.parametrize("change, message", [
    (lambda c: c["inputs"].pop("source_design"), "inputs.source_design is not given"),
    (lambda c: c["emulator"]["settings"].pop("multifidelity"), "multifidelity is not set"),
    (lambda c: c["emulator"]["settings"]["multifidelity"].update(model="nonlinear"), "set implementation: emukit"),
    (lambda c: c["inputs"].update(source_simulation_replicates="r.h5")
     or c["emulator"]["settings"].update(training_noise="design_correlated_standard_errors")
     or c["inputs"].update(simulation_replicates="t.h5")
     or c["inputs"].update(source_simulation_correlation="f.h5"), "not both"),
    (lambda c: c["inputs"].update(source_simulation_replicates="r.h5"), "replicates are supported for"),
    (lambda c: c["emulator"]["settings"].update(training_noise="design_correlated_standard_errors")
     or c["inputs"].update(simulation_replicates="t.h5"), "inputs.source_simulation_correlation is not given"),
    (lambda c: c["inputs"].update(source_simulation_correlation="f.h5"), "is used with 'correlated_standard_errors'"),
    (lambda c: [c["emulator"]["settings"].pop("multifidelity"), c["inputs"].pop("source_design"),
                c["inputs"].pop("source_simulations"), c["inputs"].update(source_simulation_replicates="r.h5")],
     "go with multifidelity emulation only"),
    (lambda c: c["emulator"]["settings"].update(training_noise="independent_standard_errors")
     or c["emulator"]["settings"]["multifidelity"].update(implementation="emukit"), "one noise level per fidelity"),
    (lambda c: c["emulator"]["settings"]["multifidelity"].update(samples=50), "nonlinear model only"),
    # `bpk sensitivity` runs whatever sensitivity.enabled says.
    (lambda c: c["emulator"]["settings"]["multifidelity"].update(model="nonlinear", implementation="emukit")
     or c.update(sensitivity={"enabled": False, "emulator_draws": 5}), "joint draws"),
])
def test_configuration_rules(tmp_path, change, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_config(tmp_path, change))


def test_source_counterparts_need_multifidelity(tmp_path):
    def change(config):
        config["emulator"]["settings"].pop("multifidelity")
        for key in ("source_design", "source_simulations"):
            config["inputs"].pop(key)
        config["validation"]["source_counterparts"] = "keep"

    with pytest.raises(ConfigError, match="multifidelity emulation only"):
        load_config(_config(tmp_path, change))
    assert Config  # the schema stays importable


# --------------------------------------------------------------------------- validation and runs


def test_cross_validation_compares_with_the_target_runs_alone(mf):
    training = _example_training(mf)
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1, multifidelity={"model": "linear"})
    C = np.diag((0.03 * np.abs(training.outputs.mean(axis=0)) + 0.01) ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics, table = cross_validate(training, settings, 4, 1, 2, C)
    comparison = metrics["multifidelity"]
    # Measured: typical error ratio 0.21 (RMS 0.13), 11 of 12 points better, log-ratio z = -7.1.
    assert comparison["verdict"] == "the source runs improve the emulator"
    assert comparison["typical_error_ratio"] < 0.6
    assert "target_only_squared_error_over_training_variance" in table


def test_a_misleading_source_is_negative_transfer(mf):
    """A source of the target's scale that oscillates in directions of its own makes the emulator worse."""
    target, source = mf.designs(n_target=16)
    Y = mf.target_model(target)
    rng = np.random.default_rng(3)
    waves = np.sin(6 * source @ rng.normal(size=(2, 9))) @ rng.normal(size=(9, Y.shape[1])) / 2
    misleading = Y.mean(axis=0) + Y.std(axis=0) * waves
    training = _runs(target, mf.target_model(target), "t", _runs(source, misleading, "s"))
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1, multifidelity={"model": "linear"})
    C = np.diag((0.03 * np.abs(training.outputs.mean(axis=0)) + 0.01) ** 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics, _ = cross_validate(training, settings, 4, 1, 2, C)
    comparison = metrics["multifidelity"]
    # Measured: typical error ratio 3.5, 1 of 16 points better with the source runs, log-ratio z = +5.8.
    assert comparison["verdict"] == "negative transfer" and comparison["typical_error_ratio"] > 1.5
    assert any("negative transfer" in str(w.message) for w in caught)


@pytest.fixture(scope="module")
def mf_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("mf_pipeline")
    example = work / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))

    def change(config):
        config["run"]["output_root"] = str(work / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}
        config["sensitivity"] = {"samples": 256, "emulator_draws": 2, "draw_samples": 64}

    edit_yaml(example / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(example / "config.yaml")
    return record, example / "config.yaml"


def test_a_multifidelity_run(mf_run):
    record, _ = mf_run
    run_dir = Path(record.run_dir)
    for name in ("inputs/source_design.csv", "inputs/source_simulations.csv", "emulator/model.joblib",
                 "validation/cross_validation.csv", "summary.md"):
        assert (run_dir / name).is_file(), name
    assert isinstance(load_emulator(run_dir / "emulator"), MultiFidelityEmulator)
    assert record.emulator.metadata()["multifidelity"]["n_source"] == 60
    assert "multifidelity" in record.validation.metrics["cross_validation"]
    summary = (run_dir / "summary.md").read_text()
    assert "Multifidelity PCA-GP (builtin, linear model) fitted on 12 target runs" in summary
    assert "Multifidelity against the target runs alone" in summary
    assert "(section _section" not in summary and "were multiplied by the target's spread" not in summary
    # The method described is the one used.
    assert "target = rho x source + discrepancy" in summary and "one independent GP per" not in summary
    assert "estimated from the target runs' residuals" in summary
    cv = record.validation.metrics["cross_validation"]
    assert "warning" in cv  # 12 target runs: chi2/m 1.17 with an excess z above 3
    texts = summary + (run_dir / "status.json").read_text() + (run_dir / "validation" / "metrics.json").read_text()
    assert "check with `bpk closure`, or add target runs" in cv["warning"] and "check with `bpk closure`" in summary
    # 6 target runs per parameter: the factor is not recommended without saying how rough it is.
    inflation = cv["emulator_inflation"]
    assert inflation["runs_per_parameter"] == 6 and "12 runs for 2 emulated parameter(s)" in inflation["note"]
    assert ("warning" in inflation) == ("cross_validated multiplies" in texts)
    assert "warning" not in inflation or "rough estimate" in inflation["warning"]


def test_the_summary_names_the_runs_it_is_about(mf_run):
    record, _ = mf_run
    assert "outside the emulator training bounds (the target runs')" in "\n".join(_section_coverage(record))
    assert "target runs (the design)" in "\n".join(_section_emulator(record))
    config = record.config.model_copy(update={"validation": record.config.validation.model_copy(
        update={"refit_on_all_data": False})})
    not_refit = dataclasses.replace(record, config=config, emulator=record.validation.emulator)
    assert "target runs (the training part of the holdout split)" in "\n".join(_section_emulator(not_refit))
    # An emulator saved before the target runs' range was stored: its bounds are those of all runs.
    older = load_emulator(Path(record.run_dir) / "emulator")
    del older._state["target_lower"], older._state["target_upper"]
    text = "\n".join(_section_coverage(dataclasses.replace(record, emulator=older)))
    assert "of the target and source runs together" in text and "(the target runs')" not in text
    nonlinear = record.config.emulator.settings.model_copy(update={"multifidelity": MultiFidelitySettings(
        model="nonlinear", implementation="emukit")})
    config = record.config.model_copy(update={"emulator": record.config.emulator.model_copy(
        update={"settings": nonlinear})})
    texts = assumptions(dataclasses.replace(record, config=config))
    assert any("target(x) = g(x, source(x))" in t for t in texts) and not any("rho x source" in t for t in texts)


# --------------------------------------------------------------------------- closure studies


def _closure_config(directory, results, **closure):
    """The example there with a fast closure study."""
    def change(config):
        config["run"]["output_root"] = str(results)
        config["emulator"]["settings"]["optimizer_restarts"] = 0
        config["closure"] = {"mocks": 3, "folds": 4, "inference": dict(FAST), **closure}

    edit_yaml(directory / "config.yaml", change)
    return directory / "config.yaml"


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


@pytest.mark.slow
def test_closure_at_target_runs(mf, tmp_path):
    """Nested source runs: each fold drops those at its held-out target runs, or keeps them if told to; the
    inflation factor is cross-validated within each fold."""
    mf.write_example(tmp_path / "nested", nested=True)
    config = _closure_config(tmp_path / "nested", tmp_path / "results")
    edit_yaml(config, lambda c: c["likelihood"].update(emulator_inflation="cross_validated"))
    record = _quiet(run_closure, config)
    n_source = record.dataset.n_source
    assert record.status == "completed" and record.source_runs == (n_source - 3, n_source - 3)
    summary = (record.run_dir / "summary.md").read_text()
    assert "3 mocks from held-out target runs (12 of 12 lie inside the prior)" in summary
    assert f"with {n_source - 3} of the {n_source} source runs: those at held-out target points are dropped" in summary
    assert record.inflation is not None and all(f >= 1 for f in record.mocks["emulator_inflation"])
    edit_yaml(config, lambda c: (c["validation"].update(source_counterparts="keep"),
                                 c["likelihood"].update(emulator_inflation="none")))
    kept = _quiet(run_closure, config)
    assert kept.source_runs == (n_source, n_source)
    assert "source runs, those at held-out target points included" in (kept.run_dir / "summary.md").read_text()


def test_closure_needs_two_source_runs_in_every_fold(mf, tmp_path):
    """Checked before anything is fitted, in the mock emulators and in their nested cross-validation."""
    mf.write_example(tmp_path / "mf", n_source=13, nested=True)  # a source run at every target run
    config = _closure_config(tmp_path / "mf", tmp_path / "results", folds=2)
    dataset = _quiet(load_dataset, load_config(config))

    def check(keep, **changes):
        """Keep the source runs at the target runs ``keep`` only."""
        rows = [int(np.flatnonzero((dataset.source_design == dataset.design[k]).all(axis=1))[0]) for k in keep]
        few = dataclasses.replace(dataset, source_design=dataset.source_design[rows],
                                  source_design_ids=tuple(dataset.source_design_ids[i] for i in rows),
                                  source_simulations=dataset.source_simulations[rows])
        edit_yaml(config, lambda c: [c[section].update(values) for section, values in changes.items()])
        return _quiet(closure_preflight, load_config(config), few, 12)

    plan = plan_folds(dataset, 12, 2, runner.derive_seeds(12345)["closure"])
    first, second = (np.flatnonzero(plan["fold"] == k) for k in (0, 1))
    with pytest.raises(ConfigError, match="fold 1 of closure.folds = 2 leaves 1 source run"):
        check([*first, second[0]])
    assert check([*first[:2], *second[:2]])[0] == 12
    with pytest.raises(ConfigError, match="cross_validation_folds = 2 within fold . of closure.folds = 2 leaves"):
        check([*first[:2], *second[:2]], likelihood={"emulator_inflation": "cross_validated"},
              validation={"cross_validation_folds": 2}, emulator={"settings": {
                  **load_config(config).emulator.settings.model_dump(exclude_none=True), "pca_components": 2}})


def _validation_files(mf, out, n=4, replicates=24):
    """Validation points of the example: target runs elsewhere, each with bootstrap replicates."""
    rng = np.random.default_rng(5)
    X = rng.uniform(0.1, 0.9, size=(n, 2))
    X = np.array([p[2] for p in mf.PARAMETERS]) + X * np.array([p[3] - p[2] for p in mf.PARAMETERS])
    Y, ids = mf.target_model(X), [f"v{i}" for i in range(n)]
    noise = 0.01 * np.abs(Y)[:, :, None] * rng.standard_normal((*Y.shape, replicates))
    noise -= noise.mean(axis=2, keepdims=True)
    rows = ["design_id," + ",".join(p[0] for p in mf.PARAMETERS)]
    rows += [f"{i}," + ",".join(repr(float(v)) for v in x) for i, x in zip(ids, X)]
    (out / "validation_design.csv").write_text("\n".join(rows) + "\n")
    rows = ["design_id,observable_id,value"]
    rows += [f"{i},{o},{float(v)!r}" for i, y in zip(ids, Y) for o, v in zip(mf.OBSERVABLE_IDS, y)]
    (out / "validation_simulations.csv").write_text("\n".join(rows) + "\n")
    _write_h5(out / "validation_replicates.h5", ids, mf.OBSERVABLE_IDS, Y[:, :, None] + noise, kind="bootstrap")


def test_closure_at_validation_points(mf, tmp_path):
    out = tmp_path / "mf"
    mf.write_example(out)
    _validation_files(mf, out)
    config = _closure_config(out, tmp_path / "results")
    edit_yaml(config, _use_validation_points)
    record = _quiet(run_closure, config)
    assert record.status == "completed" and record.point_check["n_points"] == 4
    assert "apart from the 12 target runs" in (record.run_dir / "summary.md").read_text()
    assert "and the 60 source runs (as `bpk run` fits it)" in (record.run_dir / "summary.md").read_text()
    assert "- 0 of the 4 points also have a source run at the same parameters." in (
        record.run_dir / "summary.md").read_text()
    # The nonlinear model has no covariance between points: refused before a run directory is made.
    edit_yaml(config, lambda c: c["emulator"]["settings"]["multifidelity"].update(model="nonlinear",
                                                                                  implementation="emukit"))
    nonlinear = load_config(config)
    with pytest.raises(ConfigError, match="nonlinear multifidelity model does not give"):
        _quiet(closure_preflight, nonlinear, load_dataset(nonlinear), None)


def _with_source_runs_at_validation_points(mf, out):
    """The example with four validation points, three of which also have a source run."""
    mf.write_example(out)
    _validation_files(mf, out)
    points = read_saved_table(out / "validation_design.csv").iloc[:3, 1:].to_numpy(dtype=float)
    ids = [f"x{i}" for i in range(3)]
    with open(out / "source_design.csv", "a") as handle:
        handle.writelines(f"{i},{float(a)!r},{float(b)!r}\n" for i, (a, b) in zip(ids, points))
    with open(out / "source_simulations.csv", "a") as handle:
        handle.writelines(f"{i},{o},{float(v)!r}\n" for i, y in zip(ids, mf.source_model(points))
                          for o, v in zip(mf.OBSERVABLE_IDS, y))


def test_validation_points_with_source_runs_are_reported(mf, tmp_path):
    """The emulator is trained on a source run at a validation point: a warning, unless counterparts are kept on
    purpose, and the summary counts them."""
    out = tmp_path / "mf"
    _with_source_runs_at_validation_points(mf, out)
    config = _closure_config(out, tmp_path / "results")
    edit_yaml(config, _use_validation_points)

    def told():
        loaded = load_config(config)
        dataset = _quiet(load_dataset, loaded)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            closure_preflight(loaded, dataset, None)
        return [str(w.message) for w in caught if "validation points also have a source run" in str(w.message)]

    assert len(told()) == 1 and "3 of 4 validation points" in told()[0]
    edit_yaml(config, lambda c: c["validation"].update(source_counterparts="keep"))
    assert not told()
    record = _quiet(run_closure, config)
    assert record.point_check["points_with_source_run"] == 3
    assert "- 3 of the 4 points also have a source run at the same parameters, which" in (
        record.run_dir / "summary.md").read_text()


def test_the_comparison_reports_validation_points_with_source_runs(mf, tmp_path):
    """Emulators trained on source runs at validation points know more there than those on the target runs alone:
    the same warning as in closure, and the summary counts the points.  Nothing if none was trained on them."""
    out = tmp_path / "mf"
    _with_source_runs_at_validation_points(mf, out)
    config = _closure_config(out, tmp_path / "results")
    alone = {"name": "without", "settings": {"multifidelity": None}}

    def compared(counterparts, *emulators):
        def change(c):
            _use_validation_points(c)
            c["validation"].update(source_counterparts=counterparts)
            c["comparison"] = {"emulators": list(emulators)}

        edit_yaml(config, change)
        record = _quiet(run_comparison, config)
        assert record.comparison.table["failed"].isna().all()
        told = [w["message"] for w in record.warnings if "validation points also have a source run" in w["message"]]
        counted = json.loads((record.run_dir / "comparison.json").read_text())["points_with_source_run"]
        return told, counted, (record.run_dir / "summary.md").read_text()

    told, counted, summary = compared("drop", {"name": "with"}, alone)
    assert len(told) == 1 and "3 of 4 validation points" in told[0] and counted == 3
    assert "3 of the 4 points also have a source run at the same parameters" in summary and told[0] in summary
    told, counted, summary = compared("keep", {"name": "with"}, alone)
    assert not told and counted == 3 and "3 of the 4 points also have a source run" in summary
    told, counted, summary = compared("drop", alone)
    assert not told and counted is None and "source run at the same parameters" not in summary


def test_the_comparison_reports_design_points_with_source_runs(mf, tmp_path):
    """With source_counterparts: keep, a held-out design point's own source run is among the training runs."""
    out = tmp_path / "mf"
    mf.write_example(out, nested=True)
    config = _closure_config(out, tmp_path / "results")
    for counterparts, expected in (("keep", 12), ("drop", None)):
        def change(c):
            c["validation"].update(source_counterparts=counterparts)
            c["comparison"] = {"emulators": [{"name": "with"}]}

        edit_yaml(config, change)
        record = _quiet(run_comparison, config)
        assert record.comparison.info["points_with_source_run"] == expected
        assert ("points also have a source run at the same parameters" in (record.run_dir / "summary.md").read_text()) == (
            expected is not None)


@pytest.mark.parametrize("source_banks", [20, 10])
def test_held_out_banks_of_the_source_runs(mf, tmp_path, source_banks):
    """As many source banks as target banks: the same ones are held out, values and noise.  Otherwise the
    source runs are untouched, and the summary says so."""
    out = tmp_path / "mf"
    mf.write_example(out, replicates=20, shared=True)
    config = _closure_config(out, tmp_path / "results", held_out_banks=5)
    dataset = _quiet(load_dataset, load_config(config))
    if source_banks != 20:
        banks = dataset.source_simulation_replicates
        fewer = dataclasses.replace(banks, replicates=banks.replicates[:, :, :source_banks])
        dataset = dataclasses.replace(dataset, source_simulation_replicates=fewer)
    assert (dataset.paired_source_banks is not None) == (source_banks == 20)
    holdout = BankHoldout.plan(20, 5, seed=3)
    ids = list(dataset.design_ids[2:])
    data = holdout.training(dataset, 1, ids)
    others = [b for b in range(20) if b not in holdout.groups[1]]
    whole = dataset.training_data().subset(ids)
    replicates = {"target": np.asarray(dataset.simulation_replicates.replicates)[2:]}
    np.testing.assert_allclose(data.outputs, replicates["target"][..., others].mean(axis=2), rtol=1e-10)
    if source_banks == 20:
        rest = np.asarray(dataset.source_simulation_replicates.replicates)[..., others]
        np.testing.assert_allclose(data.source.outputs, rest.mean(axis=2), rtol=1e-10)
        F = data.source.output_noise_factor
        np.testing.assert_allclose(F[3] @ F[3].T, np.cov(rest[3]) / 15, rtol=1e-8)
        np.testing.assert_allclose(data.source.output_se, np.sqrt((F**2).sum(axis=2)))
    else:
        np.testing.assert_array_equal(data.source.outputs, whole.source.outputs)
        np.testing.assert_array_equal(data.source.output_noise_factor, whole.source.output_noise_factor)
    mocks = pd.DataFrame({"mock": [0], "bank_group": [0]}, index=[2])
    text = _bank_info(dataset, holdout, mocks, False)["source_banks"]
    assert ("the same banks are held out" in text) == (source_banks == 20)
    assert ("keep all their banks" in text) == (source_banks != 20)


def test_cross_validated_inflation_with_source_runs(mf, tmp_path):
    """Allowed, and with few target runs per parameter the inputs check says that the factor is rough."""
    mf.write_example(tmp_path / "few")
    mf.write_example(tmp_path / "enough", n_target=20)
    for name, n, told in (("few", 12, True), ("enough", 20, False)):
        config = tmp_path / name / "config.yaml"
        edit_yaml(config, lambda c: c["likelihood"].update(emulator_inflation="cross_validated"))
        texts = [w for w in check_inputs(config).warnings if "a cross-validated factor is a rough estimate" in w]
        assert bool(texts) == told, name
        assert not told or f"{n} runs for 2 emulated parameter(s)" in texts[0]


def test_every_validation_warning_is_in_the_metrics(mf_run, tmp_path, monkeypatch):
    """metrics.json's own list had the chi2 and inflation warnings, not that of negative transfer."""
    _, config = mf_run
    original = runner.cross_validate

    def negative(*args, **kwargs):
        metrics, table = original(*args, **kwargs)
        metrics["multifidelity"]["warning"] = "negative transfer (test)"
        metrics["caveat"] = "a caveat (test)"
        return metrics, table

    monkeypatch.setattr(runner, "cross_validate", negative)
    monkeypatch.setattr(runner, "_analyse", lambda *args, **kwargs: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(config, output_root=tmp_path)
    assert {"negative transfer (test)", "a caveat (test)"} <= set(record.validation.metrics["warnings"])


def test_advice_with_source_runs():
    include = "include the emulator uncertainty in the likelihood"
    assert validation._remedy(True, True) == "check with `bpk closure`, or add target runs"
    assert validation._remedy(True, False) == f"check with `bpk closure`, add target runs, or {include}"
    assert validation._remedy(False, True) == "check with `bpk closure`"
    assert validation._remedy(False, False) == f"check with `bpk closure`, or {include}"


def test_warnings_of_the_comparison_fits_say_so(mf, monkeypatch):
    original = validation._cross_validation_pass

    def warning(training, *args, **kwargs):
        warnings.warn("alone" if training.source is None else "together", PocketknifeWarning)
        return original(training, *args, **kwargs)

    monkeypatch.setattr(validation, "_cross_validation_pass", warning)
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=0, multifidelity=MultiFidelitySettings())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cross_validate(_example_training(mf), settings, 2, 1, 1, 1e-3 * np.eye(mf.target_model(np.zeros((1, 2))).size))
    messages = [str(w.message) for w in caught]
    assert "together" in messages and "comparison with the target runs alone: alone" in messages
    assert "alone" not in messages


def test_folds_that_leave_too_few_source_runs_are_found_before_the_run(mf, tmp_path):
    """Source runs at held-out target points are dropped; `bpk validate` accepted what `bpk run` then refused."""
    example = tmp_path / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    config = example / "config.yaml"
    dataset = load_dataset(load_config(config))
    folds, seed = 4, load_config(config).validation.seed
    fold = validation._fold_assignment(dataset.n_design, folds, seed)
    kept_out = set(validation.holdout_split(dataset.design_ids, load_config(config).validation.fraction, seed)[1])

    def write(rows):
        """Three source runs, two of them at target points of one fold."""
        X = np.vstack([dataset.design[rows], [[0.123, 0.456]]])
        lines = ["design_id," + ",".join(dataset.parameter_names)]
        lines += [f"s{i}," + ",".join(repr(float(v)) for v in x) for i, x in enumerate(X)]
        (example / "source_design.csv").write_text("\n".join(lines) + "\n")
        values = ["design_id,observable_id,value"]
        values += [f"s{i},{o},{float(v)!r}" for i, y in enumerate(mf.source_model(X))
                   for o, v in zip(dataset.observable_ids, y)]
        (example / "source_simulations.csv").write_text("\n".join(values) + "\n")

    def checked(**changes):
        edit_yaml(config, lambda c: (c["validation"].pop("cross_validation_folds", None),
                                     c["validation"].pop("source_counterparts", None), c["validation"].update(changes)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return check_inputs(config)

    same_fold = next([i, j] for i in range(12) for j in range(i) if fold[i] == fold[j]
                     and not {dataset.design_ids[i], dataset.design_ids[j]} <= kept_out)
    write(same_fold)
    with pytest.raises(ConfigError, match="fold . of .*cross_validation_folds = 4 leaves 1 source run"):
        checked(cross_validation_folds=folds)
    assert checked(cross_validation_folds=folds, source_counterparts="keep").summary["cross_validation_folds"] == folds
    default = validation._fold_assignment(dataset.n_design, 5, seed)
    write(next([i, j] for i in range(12) for j in range(i) if default[i] == default[j]
               and not {dataset.design_ids[i], dataset.design_ids[j]} <= kept_out))
    assert checked().summary["cross_validation_skipped_as_infeasible"]  # the default folds are skipped with a warning
    write([dataset.design_ids.index(i) for i in sorted(kept_out)[:2]])
    with pytest.raises(ConfigError, match=r"the holdout \(validation.fraction = .*\) leaves 1 source run"):
        checked(cross_validation_folds=None)


def test_fractions_are_of_the_target_runs_own_variance(mf):
    """The stated truncation and noise fractions, against their definition, for a source of 2.5 times the spread
    (not rescaled) and with both output scalings, at one and at two fidelities."""
    target, source = mf.designs()
    Y = mf.target_model(target)
    se = np.full(Y.shape, 0.05) * Y.std(axis=0)
    runs = _runs(source, 2.5 * mf.source_model(source), "s", se=np.full((len(source), Y.shape[1]), 1e-3))
    training = _runs(target, Y, "t", runs, se=se)
    sigma = 0.02 * np.abs(Y).mean(axis=0)
    for scaling, scale in (("standard", None), ("measurement_sd", sigma)):
        two, _ = _fitted(training, noise="independent_standard_errors", scaling=scaling, output_scale=scale)
        settings = two.settings.model_copy(update={"multifidelity": None})
        one = PCAGPEmulator(settings, seed=1).fit(training.without_source(), scale)
        for emulator in (one, two):
            meta, y_scale = emulator.metadata(), emulator.output_scaling[1]
            variance = np.sum(Y.var(axis=0) / y_scale**2)
            assert meta["truncation"]["fraction_of_standardized_variance"] == pytest.approx(
                np.trace(emulator.truncation_cov_standardized) / variance)
            noise = meta["training_noise"]["mean_noise_variance_over_output_variance"]
            assert noise == pytest.approx(np.sum((se**2).mean(axis=0) / y_scale**2) / variance)
            scores = emulator.transform_outputs(Y)[0]
            expected = ((se / y_scale) ** 2 @ (emulator._state["components"].T ** 2)).mean(axis=0) / scores.var(axis=0)
            np.testing.assert_allclose([gp["training_noise_fraction_of_score_variance"]
                                        for gp in meta["gaussian_processes"]], expected)
        info = two.metadata()["multifidelity"]
        assert info["source_output_rescale"] is None


def test_an_observable_constant_in_the_holdout_training_runs_has_no_relative_error(mf):
    target, source = mf.designs()
    Y = mf.target_model(target).copy()
    ids = [f"t{i:03d}" for i in range(len(target))]
    held = [ids.index(i) for i in validation.holdout_split(ids, 0.2, 1)[1]]
    Y[:, 1] = 0.0
    Y[held, 1] = [1.0 + i for i in range(len(held))]  # varies in the held-out target runs only
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=0, multifidelity=MultiFidelitySettings())
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("ignore", PocketknifeWarning)
        result = validate_holdout(_runs(target, Y, "t", _runs(source, mf.source_model(source), "s")), settings, 0.2, 1, 1)
    row = result.by_observable.iloc[1]
    assert np.isnan(row["rmse_over_training_sd"]) and np.isnan(row["rmse_mean_predictor_over_training_sd"])
    assert result.by_observable["rmse_over_training_sd"].drop(1).notna().all()


def test_misuse_from_python_is_explained(mf):
    target, source = mf.designs(n_target=3, n_source=5)
    training = _runs(target, mf.target_model(target), "t", _runs(source, mf.source_model(source), "s"))
    m = training.outputs.shape[1]
    with pytest.raises(ConfigError, match=f"with 3 target runs, 5 source runs and {m} observables at most {min(6, m)}"):
        _fitted(training, k=min(6, m) + 1)
    for settings in (PCAGPSettings(pca_components=2), PCAGPSettings(pca_components=2, multifidelity={
            "model": "linear", "implementation": "emukit"})):
        with pytest.raises(PocketknifeError, match="multifidelity.implementation 'builtin'"):
            MultiFidelityEmulator(settings, seed=1).fit(training)


# --------------------------------------------------------------------------- Emukit


def test_without_emukit_the_hint_comes_first(tmp_path, monkeypatch):
    """`bpk validate` accepted the configuration, and loading a saved emulator ended in ModuleNotFoundError."""
    example = tmp_path / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    edit_yaml(example / "config.yaml",
              lambda c: c["emulator"]["settings"]["multifidelity"].update(implementation="emukit"))
    monkeypatch.setitem(sys.modules, "GPy", None)
    with pytest.raises(PocketknifeError, match="pip install"):
        check_inputs(example / "config.yaml")
    (tmp_path / "saved").mkdir()
    (tmp_path / "saved" / "metadata.json").write_text('{"method": "pca_gp_multifidelity_emukit"}')
    (tmp_path / "saved" / "model.joblib").write_bytes(b"not read")
    with pytest.raises(PocketknifeError, match="pip install"):
        load_emulator(tmp_path / "saved")


def test_emukit_versions_are_recorded_for_runs_that_use_it():
    config = load_config(EXAMPLE / "config.yaml")
    assert "emukit" not in package_versions(config) and "emukit" not in package_versions()
    emukit = config.emulator.settings.model_copy(update={"multifidelity": MultiFidelitySettings(implementation="emukit")})
    config = config.model_copy(update={"emulator": config.emulator.model_copy(update={"settings": emukit})})
    assert {"emukit", "GPy"} <= set(package_versions(config))


def test_emukit_runs_that_do_not_converge_are_reported():
    def run(status, f):
        return SimpleNamespace(status=status, f_opt=f, funct_eval=7)

    limit = "Maximum number of f evaluations reached"
    for runs, confirmed in (([run("Converged", 1.0), run(limit, 1.0005)], True),
                            ([run("Converged", 1.0), run(limit, 0.5)], False)):
        described = multifidelity._emukit_runs(SimpleNamespace(optimization_runs=runs), 2, "source")
        messages = []
        assert multifidelity._optimum_confirmed(described, "PCA component 2, source model", messages) is confirmed
        assert len(messages) == (not confirmed)
        assert confirmed or (limit in messages[0] and "component 2, source model" in messages[0])
    with pytest.raises(PocketknifeError, match="every optimizer run failed"):
        multifidelity._emukit_runs(SimpleNamespace(optimization_runs=[]), 1)


def _emukit_gpy_kernel(k, p):
    import GPy

    amplitude, ell = k.k2.k1.constant_value, np.atleast_1d(k.k2.k2.length_scale)
    kernel = GPy.kern.Bias(p, variance=k.k1.constant_value) + GPy.kern.Matern52(p, variance=amplitude,
                                                                               lengthscale=ell, ARD=True)
    return kernel


@needs_emukit
def test_emukit_linear_model_matches_the_builtin_kernel(mf):
    """Same hyperparameters, same data: Emukit's linear multifidelity GP and the builtin kernel agree."""
    from emukit.multi_fidelity.kernels import LinearMultiFidelityKernel
    from emukit.multi_fidelity.models import GPyLinearMultiFidelityModel

    target, source = mf.designs(n_target=7, n_source=20)
    yT, yS = mf.target_model(target)[:, 2], mf.source_model(source)[:, 2]
    k_source = _fixed(level_kernel(2), np.log([1.3, 0.4, 0.7]))
    k_delta = _fixed(level_kernel(2), np.log([0.2, 0.9, 0.5]))
    rho, noise = 0.85, 1e-8
    X = np.vstack([_level(source, 0), _level(target, 1)])
    y = np.concatenate([yS, yT])
    builtin = _gp(AutoregressiveKernel(k_source, k_delta, rho=rho), X, y, alpha=noise)
    kernel = LinearMultiFidelityKernel([_emukit_gpy_kernel(k_source, 2), _emukit_gpy_kernel(k_delta, 2)])
    kernel.scaling_param[:] = rho
    model = GPyLinearMultiFidelityModel(X, y[:, None], kernel, n_fidelities=2)
    model.mixed_noise.Gaussian_noise.variance[:] = noise
    model.mixed_noise.Gaussian_noise_1.variance[:] = noise
    test = _level(mf.latin_hypercube(25, 2), 1)
    mean, sd = builtin.predict(test, return_std=True)
    e_mean, e_var = model.predict_noiseless(test)
    np.testing.assert_allclose(e_mean[:, 0], mean, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(e_var[:, 0], sd**2, rtol=1e-3, atol=1e-8)


@needs_emukit
@pytest.mark.parametrize("model", ["linear", "nonlinear"])
def test_emukit_emulators_fit_and_cross_check(mf, model, tmp_path):
    training = _example_training(mf, n_target=8)
    test = mf.latin_hypercube(200, 9)
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1,
                             multifidelity={"model": model, "implementation": "emukit"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = make_emulator(settings, seed=5).fit(training)
        builtin = make_emulator(settings.model_copy(update={"multifidelity": MultiFidelitySettings()}),
                                seed=5).fit(training)
        alone = PCAGPEmulator(settings.model_copy(update={"multifidelity": None}), seed=5).fit(
            training.without_source())
    error, z = _rmse(emulator, mf, test)
    # Measured with 8 target runs, relative RMSE: Emukit linear 0.049, nonlinear 0.050, builtin 0.049, target alone
    # 0.29; rho: Emukit 1.000, 1.138, 1.084, builtin 1.000, 1.142, 1.084 (the same model with the same bounds).
    assert error.mean() < 0.3 * _rmse(alone, mf, test)[0].mean()
    assert error.mean() < 2.0 * _rmse(builtin, mf, test)[0].mean()
    assert np.all(np.isfinite(z))
    meta = emulator.metadata()
    assert meta["method"] == "pca_gp_multifidelity_emukit" and "emukit" in meta["versions"]
    assert meta["jitter"]["value"] == 1e-6  # not the configured 1e-8: the value the fit used
    assert ("target = rho source" in emulator.semantics) == (model == "linear")
    assert ("g(x, source(x))" in meta["uncertainty_semantics"]) == (model == "nonlinear")
    for gp in meta["gaussian_processes"]:
        assert len(gp["optimizer_runs"]) == 2 * (1 if model == "linear" else 2)
        assert gp["optimum_confirmed_by_converged_run"] == (not any("no converged" in w for w in gp["warnings"]))
    if model == "linear":
        np.testing.assert_allclose(meta["multifidelity"]["rho"], builtin.metadata()["multifidelity"]["rho"], rtol=0.05)
        assert any("upper bound" in hit for gp in meta["gaussian_processes"] for hit in gp["bound_hits"])
    else:
        # Smooth data: the source variance ends at its upper bound, which the metadata must say.
        for gp in meta["gaussian_processes"]:
            assert gp["signal_variance_normalized"] > 0 and set(gp["length_scales_unit_inputs"]) == {"theta_1", "theta_2"}
            assert gp["scaling_kernel"]["variance"] > 0 and gp["source_output_kernel"]["length_scale_source_output"]
            at_bound = np.isclose(gp["signal_variance_normalized"], 100.0, rtol=1e-3)
            assert at_bound == ("source variance at upper bound 100.0" in gp["bound_hits"])
        assert any(gp["bound_hits"] for gp in meta["gaussian_processes"])
        with pytest.raises(PocketknifeError, match="joint"):
            emulator.joint_covariance(test[:2])
    emulator.save(tmp_path / "emukit")
    loaded = load_emulator(tmp_path / "emukit")
    np.testing.assert_allclose(loaded.predict_marginal(test[:5])[0], emulator.predict_marginal(test[:5])[0],
                               rtol=1e-6)


# --------------------------------------------------------------------------- scales, constants, matching, noise share


def _fitted(training, k=3, noise="deterministic", scaling="standard", output_scale=None):
    settings = PCAGPSettings(pca_components=k, optimizer_restarts=0, training_noise=noise, output_scaling=scaling,
                             multifidelity=MultiFidelitySettings())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        emulator = make_emulator(settings, seed=1).fit(training, output_scale)
    return emulator, [str(w.message) for w in caught]


@pytest.mark.parametrize("scaling", ["standard", "measurement_sd"])
def test_source_outputs_in_other_units_do_not_matter(mf, scaling):
    """Source outputs (and their noise) times 200, or in other units per observable, give the same emulator;
    before, times 200 pushed rho to its lower bound and 'the source runs do not inform this component'."""
    target, source = mf.designs()
    Y, YS = mf.target_model(target), mf.source_model(source)
    m = Y.shape[1]
    scale = None if scaling == "standard" else 0.02 * np.abs(Y).mean(axis=0)
    X = mf.latin_hypercube(20, 4)
    means = []
    for units in (np.full(m, 200.0), np.full(m, 5e4), 10.0 ** np.linspace(-3, 3, m)):
        runs = _runs(source, YS * units, "s", se=np.full(YS.shape, 1e-3) * units)
        training = _runs(target, Y, "t", runs, se=np.full(Y.shape, 1e-3))
        emulator, messages = _fitted(training, noise="independent_standard_errors", scaling=scaling, output_scale=scale)
        assert not any("do not inform" in message for message in messages)
        info = emulator.metadata()["multifidelity"]
        assert min(info["rho"]) > 0.3
        np.testing.assert_allclose(info["source_output_rescale"], Y.std(axis=0) / (YS * units).std(axis=0))
        np.testing.assert_allclose(info["source_output_mean"], (YS * units).mean(axis=0))
        means.append(emulator.predict(X).mean)
    np.testing.assert_allclose(means[1], means[0], rtol=1e-4)
    np.testing.assert_allclose(means[2], means[0], rtol=1e-4)
    assert np.sqrt(np.mean(((means[0] - mf.target_model(X)) / Y.std(axis=0)) ** 2)) < 0.1


def test_source_outputs_of_a_similar_spread_are_left_alone():
    target = np.random.default_rng(0).normal(size=(12, 3))
    assert source_output_rescale(target, 2.5 * target) is None and source_output_rescale(target, 0.4 * target) is None
    # One observable beyond a factor 3: all are rescaled, a constant one keeps 1.
    source = target * [1.0, 4.0, 1.0]
    source[:, 2] = 0.1
    np.testing.assert_allclose(source_output_rescale(target, source), [1.0, 0.25, 1.0])


def test_constant_observables_are_refused_whatever_their_value(mf):
    """The computed variance of a constant 0.1 is a rounding error, not 0."""
    target, source = mf.designs()
    Y, YS = mf.target_model(target).copy(), mf.source_model(source).copy()
    Y[:, 1] = YS[:, 1] = 0.1
    assert np.var(np.full(12, 0.1)) != 0.0
    with pytest.raises(PocketknifeError, match=r"constant over the training runs: \['o1'\]"):
        _fitted(_runs(target, Y, "t", _runs(source, YS, "s")))
    with pytest.raises(PocketknifeError, match=r"constant over the training runs: \['o1'\]"):
        PCAGPEmulator(PCAGPSettings(pca_components=2, optimizer_restarts=0), seed=1).fit(_runs(target, Y, "t"))
    YS[:, 1] = mf.source_model(source)[:, 1]  # varies in the source: emulated
    _fitted(_runs(target, Y, "t", _runs(source, YS, "s")))


def test_counterparts_are_found_in_rounded_designs(mf):
    target, source = mf.designs(nested=True)
    assert nested_fraction(target.round(5), source) == (12, 12)
    training = _runs(target.round(5), mf.target_model(target), "t", _runs(source, mf.source_model(source), "s"))
    kept = training.subset(training.design_ids[:8]).source
    assert kept.n_design == len(source) - 4
    assert nested_fraction(*mf.designs())[0] == 0


def test_a_coarsely_rounded_nested_design_warns(mf, tmp_path):
    example = tmp_path / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    mf.write_example(example, nested=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_dataset(load_config(example / "config.yaml"))
    assert not any("have a source run within" in str(w.message) for w in caught)
    lines = (example / "design.csv").read_text().splitlines()
    rounded = [lines[0]] + [",".join([row.split(",")[0]] + [f"{float(v):.2f}" for v in row.split(",")[1:]])
                            for row in lines[1:]]
    (example / "design.csv").write_text("\n".join(rounded) + "\n")
    with pytest.warns(PocketknifeWarning, match="of 12 target runs have a source run within"):
        load_dataset(load_config(example / "config.yaml"))
    edit_yaml(example / "config.yaml", lambda c: c["validation"].update(source_counterparts="keep"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_dataset(load_config(example / "config.yaml"))
    assert not any("have a source run within" in str(w.message) for w in caught)


def test_a_failed_target_only_fit_skips_the_comparison():
    """Only two target runs vary theta_2: a fold that holds out both leaves it constant in the target runs, though
    not with the source runs.  The comparison is skipped; the cross-validation of the emulator itself is kept."""
    rng = np.random.default_rng(0)
    W = rng.normal(size=(2, 4))
    target = np.array([[v, 0.5] for v in np.linspace(0.1, 0.9, 6)] + [[0.5, 0.1], [0.5, 0.9]])
    source = rng.uniform(size=(20, 2))
    training = _runs(target, 3 + np.tanh(target @ W), "t", _runs(source, 2.8 + 0.9 * np.tanh(source @ W), "s"))
    settings = PCAGPSettings(pca_components=2, optimizer_restarts=0, multifidelity=MultiFidelitySettings())
    skipped = 0
    for seed in range(4):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metrics, table = cross_validate(training, settings, 3, seed, 1, 1e-3 * np.eye(4))
        assert len(table) == 8 and np.isfinite(metrics["likelihood_chi2_per_observable"])
        told = any("was skipped" in str(w.message) and "constant over the training runs" in str(w.message) for w in caught)
        assert told == ("multifidelity" not in metrics)
        skipped += told
    assert 0 < skipped < 4


def test_noise_common_to_all_runs_is_no_part_of_the_score_variance(mf):
    """A shared-noise factor that is the same at every run shifts the outputs together: it must not make a
    component 'noise dominated', though it still caps the learned independent noise."""
    target, source = mf.designs()
    Y, YS = mf.target_model(target), mf.source_model(source)
    noise = "design_correlated_standard_errors"
    common = 2.0 * Y.std(axis=0)

    def with_noise(X, outputs, prefix, source=None):
        F = np.repeat(common[None, :, None], len(X), axis=0)
        return dataclasses.replace(_runs(X, outputs, prefix, source, se=np.abs(F[:, :, 0])), output_noise_factor=F)

    emulators = [
        _fitted(with_noise(target, Y, "t", with_noise(source, YS, "s")), noise=noise)[0],
        PCAGPEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=0, training_noise=noise),
                      seed=1).fit(with_noise(target, Y, "t")),
    ]
    for emulator in emulators:
        for info in emulator.metadata()["gaussian_processes"]:
            assert info["training_noise_fraction_of_score_variance"] < 1e-20
            assert not any("noise dominated" in note for note in info["notes"])
        cap = emulator.metadata()["gaussian_processes"][0]["independent_noise_cap_normalized"]
        assert (cap["target"] if isinstance(cap, dict) else cap) > 0.1


def test_counterparts_of_a_source_without_one_of_the_parameters(mf):
    """A source model may lack a parameter (a constant column): its run at a held-out point's other parameters is that
    point's counterpart all the same."""
    X = np.random.default_rng(5).uniform([0, 0.5, -1], [1, 2, 1], size=(20, 3))
    XS = np.column_stack([np.vstack([X[:, :2], np.random.default_rng(6).uniform([0, 0.5], [1, 2], size=(8, 2))]),
                          np.full(28, 0.0)])

    def runs(points, values, prefix, source=None):
        return TrainingData(design_ids=tuple(f"{prefix}{i:03d}" for i in range(len(points))), parameter_names=("a", "b", "c"),
                            observable_ids=("o0", "o1"), design=points, outputs=values, source=source)

    source = runs(XS, XS[:, :2] ** 2, "s")
    training = runs(X, X[:, :2] ** 2 + X[:, 2:], "t", source)
    assert nested_fraction(X, XS) == (20, 20)
    left = training.subset(training.design_ids[5:])
    assert len(left.source.design_ids) == 23 and not set(left.source.design_ids) & {f"s{i:03d}" for i in range(5)}
    kept = dataclasses.replace(training, drop_source_counterparts=False).subset(training.design_ids[5:])
    assert len(kept.source.design_ids) == 28


def test_a_source_of_rounding_errors_warns(tmp_path, mf):
    """1e-17 for an effect that the source leaves out was scaled up to the target's variation; exact zeros are not."""
    directory = tmp_path / "example"
    shutil.copytree(EXAMPLE, directory)
    path = directory / "source_simulations.csv"
    table = pd.read_csv(path)
    name = table["observable_id"].iloc[0]
    rows = table["observable_id"] == name
    for values, message in ((1e-17 * np.random.default_rng(1).normal(size=rows.sum()), "vary by less than 1e-8"),
                            (np.zeros(rows.sum()), "constant across these runs"),
                            (3.0 * (1 + 2e-16 * np.random.default_rng(1).integers(-2, 3, rows.sum())), "constant across these runs")):
        table.loc[rows, "value"] = values
        table.to_csv(path, index=False)
        with pytest.warns(PocketknifeWarning, match=f"{name}.*{message}"):
            data = load_dataset(load_config(directory / "config.yaml"))
    assert np.ptp(data.source_simulations[:, list(data.observable_ids).index(name)]) == 0


# --------------------------------------------------------------------------- source runs that lack a parameter


def _one_constant(mf, value, n_target=12):
    """The example, but the source runs do not vary theta_2 and give ``value`` for it."""
    target, source = mf.designs(n_target=n_target)
    source = np.column_stack([source[:, 0], np.full(len(source), 0.5)])
    given = np.column_stack([source[:, 0], np.full(len(source), float(value))])
    return _runs(target, mf.target_model(target), "t", _runs(given, mf.source_model(source), "s"))


def _error(emulator, mf, n=60):
    X = np.random.default_rng(5).uniform(size=(n, 2))
    prediction = emulator.predict(X)
    return np.sqrt(np.mean((prediction.mean - mf.target_model(X)) ** 2, axis=0)), prediction


SOURCE_MODELS = {
    "best fit": {"optimizer_restarts": 1, "multifidelity": {"model": "linear"}},
    "averaged": {"hyperparameters": "averaged", "averaging": {"draws": 16, "steps": 300}, "multifidelity": {"model": "linear"}},
    "emukit linear": {"optimizer_restarts": 1, "multifidelity": {"model": "linear", "implementation": "emukit"}},
    "emukit nonlinear": {"optimizer_restarts": 1, "multifidelity": {"model": "nonlinear", "implementation": "emukit"}}}


@pytest.mark.parametrize("model", [pytest.param(name, marks=needs_emukit if "emukit" in name else ())
                                   for name in SOURCE_MODELS])
def test_a_placeholder_for_a_parameter_the_source_lacks_says_nothing(mf, model):
    """-999 entered the range that scales the inputs, and the source's outputs were taken as those at that end of the
    design: the value changed the emulator.  Now the source's GP leaves the parameter out."""
    settings = PCAGPSettings(pca_components=3, **SOURCE_MODELS[model])
    fits = {}
    for value in (0.5, -999.0, 1e6):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[value] = make_emulator(settings, seed=1).fit(_one_constant(mf, value))
    inside, _ = _error(fits[0.5], mf)
    far, prediction = _error(fits[-999.0], mf)
    assert (far < 1.5 * inside).all()
    again = _error(fits[1e6], mf)[1]
    assert np.array_equal(again.mean, prediction.mean) and np.array_equal(again.cov, prediction.cov)
    for value, absent in ((0.5, []), (-999.0, ["theta_2"])):
        meta = fits[value].metadata()
        assert meta["multifidelity"]["parameters_absent_from_source"] == absent
        for gp in meta["gaussian_processes"]:
            scales = gp["length_scales_unit_inputs"]
            assert scales["theta_1"] < 1e3
            assert (scales["theta_2"] > 0.99e6) == (bool(absent) or model == "emukit nonlinear")
    for whole, target in zip(fits[-999.0].input_bounds, fits[-999.0].training_bounds):
        assert whole[1] == target[1]  # theta_2 is scaled by the target runs' range


def test_a_source_without_a_parameter_is_a_function_of_the_others(mf):
    """The source's part of the kernel, and so its part of a prediction, is the same at every value of the parameter."""
    X = np.random.default_rng(1).uniform(size=(6, 2))
    moved = np.column_stack([X[:, 0], np.random.default_rng(2).uniform(size=6)])
    kernel = level_kernel(2, [1])
    np.testing.assert_allclose(kernel(X), kernel(moved), rtol=1e-9)
    assert np.array_equal(kernel.bounds[2], np.log([multifidelity.INSENSITIVE_LENGTH_SCALE] * 2))
    from bayesian_pocketknife import averaging

    for prior in ("weak", "saas"):
        model, plain = averaging._Linked(prior, 3, [1]), averaging._Linked(prior, 3)
        rows = model.start(np.random.default_rng(3), 20)
        kept = rows.copy()
        (theta, log_prior), (other, same) = model.prior(rows), plain.prior(rows)
        assert np.array_equal(rows, kept) and np.array_equal(log_prior, same)
        assert (theta[:, 2] == np.log(averaging.INSENSITIVE_LENGTH_SCALE)).all()
        assert np.array_equal(np.delete(theta, 2, axis=1), np.delete(other, 2, axis=1))


def test_one_value_here_and_another_there_is_no_variation(tmp_path, mf):
    """A parameter that neither the target runs of a fold nor the source runs vary passed, because the two values
    differ (a placeholder in the source): the emulator then stated a small error for an effect it had never seen."""
    target, source = mf.designs(n_target=12)
    target[1:, 1] = 0.5  # one run alone varies theta_2
    source[:, 1] = -999.0
    X = np.column_stack([source[:, 0], np.full(len(source), 0.5)])
    training = _runs(target, mf.target_model(target), "t", _runs(source, mf.source_model(X), "s"))
    assert training.constant_columns() is None
    without = training.subset(training.design_ids[1:])
    assert "theta_2" in without.constant_columns() and "theta_1" not in without.constant_columns()
    with pytest.raises(PocketknifeError, match="no emulator can be fitted.*theta_2"):
        _fitted(without)
    from bayesian_pocketknife.validation import check_training_subset

    with pytest.raises(ConfigError, match="fold 1 leaves runs that no emulator can be fitted to.*theta_2"):
        check_training_subset(training, training.design_ids[1:], "fold 1")


def test_the_warning_says_how_a_constant_source_parameter_is_taken(tmp_path, mf):
    config_path = _config(tmp_path, lambda c: None)
    table = config_path.parent / "source_design.csv"
    design = pd.read_csv(table, dtype={"design_id": str})
    for value, meaning in ((0.25, r"theta_2 = 0.25\), taken as the value\(s\) at which they were run"),
                           (-999, r"theta_2 = -999\), so far from the design that the source model is taken not to have")):
        design["theta_2"] = value
        design.to_csv(table, index=False)
        with pytest.warns(PocketknifeWarning, match=meaning):
            load_dataset(load_config(config_path))


@needs_emukit
def test_emukits_nonlinear_model_ignores_a_parameter_the_source_lacks(mf):
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1,
                             multifidelity={"model": "nonlinear", "implementation": "emukit"})
    alone = PCAGPEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=1), seed=1)
    training = _one_constant(mf, 0.95, n_target=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = make_emulator(settings, seed=1).fit(training)
        alone.fit(dataclasses.replace(training, source=None))
    assert (_error(fitted, mf)[0] < 3 * _error(alone, mf)[0]).all()
    source_gp = fitted._state["gps"][0].model.models[0]
    assert source_gp.kern.lengthscale[1] == multifidelity.INSENSITIVE_LENGTH_SCALE


@needs_emukit
def test_emukits_averages_do_not_depend_on_the_sign_of_an_output(mf):
    """The random numbers it averages over were the same at every point: the mean was shifted, one way for an output
    and the other way for its negative."""
    settings = PCAGPSettings(pca_components=2, optimizer_restarts=0,
                             multifidelity={"model": "nonlinear", "implementation": "emukit"})
    training = _example_training(mf)
    fits = []
    for sign in (1.0, -1.0):
        source = dataclasses.replace(training.source, outputs=sign * training.source.outputs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits.append(make_emulator(settings, seed=1).fit(
                dataclasses.replace(training, outputs=sign * training.outputs, source=source)))
    X = np.random.default_rng(3).uniform(size=(20, 2))
    a, b = (fit.predict(X) for fit in fits)
    assert np.abs((a.mean + b.mean) / a.sd).max() < 0.02


def test_an_observable_flat_over_the_target_runs_gives_no_numerical_warning(mf):
    target, source = mf.designs()
    Y, YS = mf.target_model(target).copy(), mf.source_model(source).copy()
    Y[:] = Y.mean(axis=0)  # nothing varies over the target runs, everything over the source runs
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("ignore", PocketknifeWarning)
        settings = PCAGPSettings(pca_components=3, optimizer_restarts=0, multifidelity=MultiFidelitySettings())
        emulator = make_emulator(settings, seed=1).fit(_runs(target, Y, "t", _runs(source, YS, "s")))
        meta = emulator.metadata()
    assert np.isnan(emulator.truncated_fraction) and np.isnan(meta["pca"]["target_explained_variance_ratio"]).all()
