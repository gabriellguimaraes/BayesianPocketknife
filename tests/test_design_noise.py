"""Training noise correlated between design points (common random numbers):
``training_noise: design_correlated_standard_errors`` with an HDF5 noise factor."""

from __future__ import annotations

import dataclasses
import importlib.util
import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from bayesian_pocketknife.cli import main
from bayesian_pocketknife.closure import NoisyTarget, mock_problem
from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import TrainingData, load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator, ignored_noise_error
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeError, PocketknifeWarning
from bayesian_pocketknife.runner import resume_run, run_analysis
from bayesian_pocketknife.validation import (
    ValidationResult,
    cross_validate,
    cross_validated_inflation,
    validate_holdout,
)

from .conftest import ROOT, edit_yaml

CRN = ROOT / "examples" / "synthetic_crn"
SHARED = "design_correlated_standard_errors"


@pytest.fixture(scope="module")
def crn():
    spec = importlib.util.spec_from_file_location("crn_generate", CRN / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def crn_dir(tmp_path: Path) -> Path:
    out = tmp_path / "crn"
    shutil.copytree(CRN, out, ignore=shutil.ignore_patterns("results", "__pycache__"))
    return out


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(load_config(CRN / "config.yaml"))


def _settings(k=3, mode=SHARED, restarts=1):
    return PCAGPSettings(pca_components=k, optimizer_restarts=restarts, training_noise=mode)


def _fit(training, k=3, mode=SHARED, seed=1, restarts=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PCAGPEmulator(_settings(k, mode, restarts), seed=seed).fit(training)


def _write_factor(path, design_ids, observable_ids, factor, **extra):
    with h5py.File(path, "w") as handle:
        handle.create_dataset("design_id", data=np.array(design_ids, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("observable_id", data=np.array(observable_ids, dtype=object),
                              dtype=h5py.string_dtype())
        handle.create_dataset("factor", data=factor)
        for name, value in extra.items():
            handle.create_dataset(name, data=value)


def _read_factor(path):
    with h5py.File(path, "r") as handle:
        return ([v.decode() for v in handle["design_id"][()]], [v.decode() for v in handle["observable_id"][()]],
                handle["factor"][()])


# --------------------------------------------------------------------------- inputs


def test_generator_reproduces_checked_in_files(tmp_path, crn):
    crn.write_example(tmp_path)
    for name in ("parameters.yaml", "observables.csv", "design.csv", "simulations.csv", "measurements.csv",
                 "truth.yaml"):
        assert (tmp_path / name).read_text() == (CRN / name).read_text(), name
    new, old = _read_factor(tmp_path / "simulation_correlation.h5"), _read_factor(CRN / "simulation_correlation.h5")
    assert new[:2] == old[:2]
    np.testing.assert_allclose(new[2], old[2], rtol=1e-12, atol=0)  # the last digit depends on the processor


def test_factor_is_scaled_by_the_standard_errors_and_order_invariant(crn_dir, dataset):
    F = dataset.simulation_noise_factor
    assert F.shape == (40, 9, 6)
    np.testing.assert_allclose(np.linalg.norm(F, axis=2), dataset.simulation_se, rtol=1e-12)
    info = dataset.simulation_corr_info
    assert info["rank"] == 6 and 0.5 < info["mean_between_design_point_correlation"]["median"] < 1

    # Shuffled rows and columns, and a different overall scale, give identical arrays: only the
    # directions of the factor rows matter, the standard errors come from simulations.csv.
    designs, observables, factor = _read_factor(crn_dir / "simulation_correlation.h5")
    rng = np.random.default_rng(3)
    d_order, o_order = rng.permutation(len(designs)), rng.permutation(len(observables))
    _write_factor(crn_dir / "simulation_correlation.h5", [designs[i] for i in d_order],
                  [observables[i] for i in o_order], 3.7 * factor[d_order][:, o_order])
    shuffled = load_dataset(load_config(crn_dir / "config.yaml"))
    np.testing.assert_allclose(shuffled.simulation_noise_factor, F, rtol=1e-14, atol=0)
    training = shuffled.training_data()
    assert training.output_noise_factor is shuffled.simulation_noise_factor
    np.testing.assert_array_equal(training.subset(["d003", "d001"]).output_noise_factor,
                                  shuffled.simulation_noise_factor[[1, 3]])


def _drop_design(d, o, f):
    return d[1:], o, f[1:]


def _unknown_design(d, o, f):
    return ["zzz"] + d[1:], o, f


def _duplicate_observable(d, o, f):
    return d, [o[1]] + o[1:], f


def _zero_row(d, o, f):
    f = f.copy()
    f[2, 4] = 0.0
    return d, o, f


def _nan(d, o, f):
    f = f.copy()
    f[0, 0, 0] = np.nan
    return d, o, f


def _wrong_shape(d, o, f):
    return d, o, f[:, :, 0]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (_drop_design, "every design_id is required"),
        (_unknown_design, "unknown design_id"),
        (_duplicate_observable, "duplicate observable_id"),
        (_zero_row, "noise correlation is undefined"),
        (_nan, "non-finite factor"),
        (_wrong_shape, "has shape"),
    ],
)
def test_invalid_factor_files_are_rejected(crn_dir, mutate, message):
    path = crn_dir / "simulation_correlation.h5"
    _write_factor(path, *mutate(*_read_factor(path)))
    with pytest.raises(InputError, match=message):
        load_dataset(load_config(crn_dir / "config.yaml"))


def test_malformed_factor_files_are_rejected(crn_dir):
    path = crn_dir / "simulation_correlation.h5"
    config = load_config(crn_dir / "config.yaml")
    designs, observables, factor = _read_factor(path)
    _write_factor(path, designs, observables, factor, weights=np.ones(3))
    with pytest.raises(InputError, match="unsupported entries"):
        load_dataset(config)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("design_id", data=np.array(designs, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("observable_id", data=np.array(observables, dtype=object), dtype=h5py.string_dtype())
    with pytest.raises(InputError, match="missing dataset"):
        load_dataset(config)
    path.write_text("observable_id_i,observable_id_j,correlation\n")
    with pytest.raises(InputError, match="cannot read as HDF5"):
        load_dataset(config)


def test_configuration_requires_the_factor_file(crn_dir):
    edit_yaml(crn_dir / "config.yaml", lambda c: c["inputs"].pop("simulation_correlation"))
    with pytest.raises(ConfigError, match="simulation_correlation is not given"):
        load_config(crn_dir / "config.yaml")


def test_factor_must_match_the_training_noise_mode(dataset):
    training = dataset.training_data()
    with pytest.raises(PocketknifeError, match="must not be ignored"):
        _fit(training, mode="independent_standard_errors")
    plain = TrainingData(**{k: getattr(training, k) for k in
                            ("design_ids", "parameter_names", "observable_ids", "design", "outputs", "output_se")})
    with pytest.raises(PocketknifeError, match="requires the training-noise factor"):
        _fit(plain)
    independent = _fit(plain, mode="independent_standard_errors")
    with pytest.raises(PocketknifeError, match="not correlated between design points"):
        independent.predict(training.design[:2], noise_factor=training.output_noise_factor[:2])
    shared = _fit(training)
    with pytest.raises(PocketknifeError, match="pass the targets' noise factor"):
        shared.component_noise_variance(training.output_se[:2])


# --------------------------------------------------------------------------- emulator


def _local_factor(emulator, points):
    """Oracle for Phi(x): the standardized training factor averaged with normalized Gaussian weights."""
    state = emulator._state
    unit = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    d2 = ((((unit[:, None, :] - state["noise_train_inputs"][None]) / state["factor_length_scales"]) ** 2)).sum(-1)
    w = np.exp(-0.5 * (d2 - d2.min(axis=1, keepdims=True)))
    return np.einsum("pi,ilr->plr", w / w.sum(axis=1, keepdims=True), state["noise_factor_train"])


def test_component_gps_emulate_the_realized_output(dataset):
    """Each score's GP is a plain GP on the realized (noisy) training scores with its learned independent
    noise (plus jitter) on the diagonal; its predictions leave that noise out, and a target's noise factor
    does not change them."""
    training = dataset.training_data()
    emulator = _fit(training)
    state = emulator._state
    sd = state["score_sd"]
    unit = (training.design - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    scores = emulator.transform_outputs(training.outputs)[0]
    points = np.array([[0.3, 0.5], [0.8, 1.7], [0.55, 1.1]])
    unit_points = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    u, v = emulator.predict_components(points)
    factor = dataset.simulation_noise_factor[:3]
    u_noisy, v_noisy = emulator.predict_components(points, noise_factor=factor)
    np.testing.assert_array_equal(u_noisy, u)
    np.testing.assert_allclose(v_noisy, v + emulator.component_noise_variance(None, noise_factor=factor))
    np.testing.assert_allclose(emulator.predict(points, noise_factor=factor).component_var, v_noisy)
    for j, gp in enumerate(state["gps"]):
        kernel = gp.kernel_  # the fitted kernel without its white-noise term
        assert "WhiteKernel" not in str(kernel)
        level = state["gp_info"][j]["independent_noise_normalized"]
        assert level == pytest.approx(state["independent_noise"][j] / sd[j] ** 2)
        K = kernel(unit) + (level + 1e-8) * np.eye(len(unit))
        y = (scores[:, j] - scores[:, j].mean()) / sd[j]
        cross = kernel(unit_points, unit)
        mean = scores[:, j].mean() + sd[j] * cross @ np.linalg.solve(K, y)
        var = sd[j] ** 2 * (kernel.diag(unit_points) - np.einsum("pi,pi->p", cross, np.linalg.solve(K, cross.T).T))
        np.testing.assert_allclose(u[:, j], mean, rtol=1e-6, atol=1e-9 * sd[j])
        np.testing.assert_allclose(v[:, j], var, rtol=1e-5, atol=1e-10 * sd[j] ** 2)


def test_covariance_adds_the_realized_noise_term(dataset):
    """Latent: W^T diag(v) W + Phi Phi^T + truncation; a simulation sharing the training random numbers:
    W^T diag(v) W + pi F F^T + truncation, with the same mean."""
    training = dataset.training_data()
    emulator = _fit(training)
    state = emulator._state
    W, scale = state["components"], state["output_scale"]
    points, factor = training.design[:4] + 0.01, training.output_noise_factor[:4]
    u, v = emulator.predict_components(points)
    Phi = _local_factor(emulator, points)
    F = factor / scale[None, :, None]
    share = state["private_noise_share"]
    assert 0 <= share <= 1
    gp_part = np.einsum("ki,pk,kj->pij", W, v, W) + state["truncation_cov"]
    latent, noisy = emulator.predict(points), emulator.predict(points, noise_factor=factor)
    np.testing.assert_allclose(noisy.mean, latent.mean)
    for prediction, noise in ((latent, np.einsum("plr,pqr->plq", Phi, Phi)),
                              (noisy, share * np.einsum("plr,pqr->plq", F, F))):
        expected = (gp_part + noise) * np.outer(scale, scale)
        np.testing.assert_allclose(prediction.cov, expected, rtol=1e-7, atol=1e-12 * np.abs(expected).max())
        assert np.all(np.linalg.eigvalsh(prediction.cov) > -1e-12 * np.abs(prediction.cov).max())
    np.testing.assert_allclose(emulator.noise_covariance(points), np.einsum("plr,pqr->plq", Phi, Phi)
                               * np.outer(scale, scale), rtol=1e-7)
    np.testing.assert_allclose(emulator.noise_covariance(points, factor), share * np.einsum("plr,pqr->plq", F, F)
                               * np.outer(scale, scale), rtol=1e-7)
    marginal_mean, marginal_var = emulator.predict_marginal(points)
    np.testing.assert_allclose(marginal_mean, latent.mean)
    np.testing.assert_allclose(marginal_var, latent.sd**2, rtol=1e-10)


def test_joint_covariance_holds_the_realized_noise_between_points(dataset):
    emulator = _fit(dataset.training_data())
    state = emulator._state
    W, scale = state["components"], state["output_scale"]
    points = np.array([[0.2, 0.5], [0.25, 0.6], [0.9, 1.8]])
    unit = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    Phi = _local_factor(emulator, points)
    expected = np.einsum("plr,qar->plqa", Phi, Phi)
    for j, gp in enumerate(state["gps"]):
        _, c = gp.predict(unit, return_cov=True)
        expected += c[:, None, :, None] * np.outer(W[j], W[j])[None, :, None, :]
    for i in range(len(points)):
        expected[i, :, i, :] += state["truncation_cov"]
    expected *= scale[None, :, None, None] * scale[None, None, None, :]
    joint = emulator.joint_covariance(points)
    np.testing.assert_allclose(joint, expected, rtol=1e-7, atol=1e-12 * np.abs(expected).max())
    for i in range(len(points)):
        np.testing.assert_allclose(joint[i, :, i, :], emulator.predict(points[i:i + 1]).cov[0], rtol=1e-7)


def test_function_draws_share_the_noise_coefficients_across_components(dataset):
    """One xi per draw drives every component, so the draws' score covariance at a point is
    diag(v) + B B^T, B = W Phi, with the cross-component terms that predict() keeps."""
    emulator = _fit(dataset.training_data())
    state = emulator._state
    points = np.array([[0.3, 0.8], [0.7, 1.4]])
    unit = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    _, v, _, B = emulator._shared_terms(unit, None, output="coefficients")
    np.testing.assert_allclose(B, np.einsum("jl,plr->pjr", state["components"], _local_factor(emulator, points)),
                               rtol=1e-8)
    draws = emulator.sample_component_functions(points, 40000, np.random.default_rng(3))
    for i in range(len(points)):
        expected = np.diag(v[i]) + B[i] @ B[i].T
        empirical = np.cov(draws[:, i, :], rowvar=False)
        scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        np.testing.assert_allclose(empirical / scale, expected / scale, atol=0.03)
    off = np.abs(B[0] @ B[0].T - np.diag(np.diag(B[0] @ B[0].T)))
    assert off.max() > 0.1 * np.diag(expected).min()  # the cross terms matter on this example


def test_noise_variance_helpers_use_the_independent_share(dataset):
    """A simulation sharing the training random numbers differs from the emulated realized output by its
    noise not shared between runs, pi F F^T."""
    training = dataset.training_data()
    emulator = _fit(training)
    W, scale = emulator._state["components"], emulator._state["output_scale"]
    share = emulator._state["private_noise_share"]
    F = training.output_noise_factor[:5] / scale[None, :, None]
    P = np.eye(len(scale)) - W.T @ W
    np.testing.assert_allclose(emulator.component_noise_variance(None, noise_factor=training.output_noise_factor[:5]),
                               share * (np.einsum("jl,ilr->ijr", W, F) ** 2).sum(-1))
    np.testing.assert_allclose(emulator.residual_noise_variance(None, noise_factor=training.output_noise_factor[:5]),
                               share * (np.einsum("al,ilr->iar", P, F) ** 2).sum(-1))
    with pytest.raises(PocketknifeError, match="noise factor"):
        emulator.component_noise_variance(training.output_se[:5])


def test_chunked_shared_terms_match_one_chunk(dataset, monkeypatch):
    import bayesian_pocketknife.emulator as emulator_module

    training = dataset.training_data()
    emulator = _fit(training)
    points, factor = training.design[:7] + 0.01, training.output_noise_factor[:7]
    whole = [emulator.predict(points), emulator.predict(points, noise_factor=factor),
             emulator.predict_marginal(points), emulator.predict_components(points)]
    m, r = factor.shape[1:]
    monkeypatch.setattr(emulator_module, "SHARED_CHUNK_ELEMENTS", 3 * m * r)  # chunks of 3 points
    chunked = [emulator.predict(points), emulator.predict(points, noise_factor=factor),
               emulator.predict_marginal(points), emulator.predict_components(points)]
    for a, b in zip(whole[:2], chunked[:2]):
        np.testing.assert_allclose(b.mean, a.mean, rtol=1e-9)
        np.testing.assert_allclose(b.cov, a.cov, rtol=1e-9, atol=1e-12 * np.abs(a.cov).max())
    for a, b in zip(whole[2:], chunked[2:]):
        for x, y in zip(a, b):
            np.testing.assert_allclose(y, x, rtol=1e-9)


@pytest.mark.parametrize("mode", ["deterministic", SHARED])
def test_predict_runs_each_gp_once(dataset, monkeypatch, mode):
    training = dataset.training_data()
    if mode == "deterministic":
        training = TrainingData(**{key: getattr(training, key) for key in (
            "design_ids", "parameter_names", "observable_ids", "design", "outputs")})
    emulator = _fit(training, mode=mode)
    calls = []
    for gp in emulator._state["gps"]:
        original = gp.predict
        monkeypatch.setattr(gp, "predict", lambda *a, _f=original, **kw: calls.append(1) or _f(*a, **kw))
    emulator.predict(training.design[:2])
    assert len(calls) == len(emulator._state["gps"])


def test_noise_variance_helpers_accept_one_point(dataset):
    training = dataset.training_data()
    emulator = _fit(training)
    factor = training.output_noise_factor
    np.testing.assert_allclose(emulator.component_noise_variance(None, noise_factor=factor[2]),
                               emulator.component_noise_variance(None, noise_factor=factor[2:3]))
    np.testing.assert_allclose(emulator.residual_noise_variance(None, noise_factor=factor[2]),
                               emulator.residual_noise_variance(None, noise_factor=factor[2:3]))


def test_truncation_is_the_realized_training_residual_covariance(dataset):
    """Nothing is subtracted: the shared noise is part of the emulated realized output."""
    training = dataset.training_data()
    emulator = _fit(training)
    _, residual = emulator.transform_outputs(training.outputs)
    np.testing.assert_allclose(emulator.truncation_cov_standardized, residual.T @ residual / (len(residual) - 1),
                               rtol=1e-10, atol=1e-14)
    meta = emulator.metadata()
    assert "nothing subtracted" in meta["truncation"]["definition"]
    assert "realized output" in meta["training_noise"]["model"]
    assert set(meta["training_noise"]) >= {"independent_noise_share", "factor_interpolation"}


def test_factor_length_scales_minimize_the_leave_one_out_error(dataset):
    """The kernel weights' length scales predict each design point's factor from the others' at least as
    well as any isotropic grid value, and a factor the design resolves is predicted almost exactly."""
    from bayesian_pocketknife.emulator import FACTOR_LENGTH_SCALE_GRID, _factor_length_scales, _kernel_weights

    emulator = _fit(dataset.training_data())
    state = emulator._state
    X, F = state["noise_train_inputs"], state["noise_factor_train"]

    def loo(ell):
        w = _kernel_weights(X, X, ell, leave_one_out=True)
        return float(((F - np.einsum("ij,jlr->ilr", w, F)) ** 2).sum() / (F**2).sum())

    ell, error = _factor_length_scales(X, F)
    np.testing.assert_allclose(ell, state["factor_length_scales"])
    assert error == pytest.approx(loo(ell), rel=1e-9)
    assert error <= min(loo(np.full(2, g)) for g in FACTOR_LENGTH_SCALE_GRID) + 1e-12
    assert error < 0.1  # the example's factor is smooth
    w = _kernel_weights(X, X, ell, leave_one_out=True)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert np.all(np.diag(w) == 0)


def _independent_runs(crn, dataset):
    """The example's design with independent runs, some of them 5 times noisier: (data with a factor in which every
    run has columns of its own, the same data with one correlation matrix per run)."""
    training = dataset.training_data()
    n, m = training.outputs.shape
    se = training.output_se * np.where(np.arange(n) % 5 == 0, 5.0, 1.0)[:, None]
    R = np.full((m, m), 0.4) + 0.6 * np.eye(m)
    factor = np.zeros((n, m, n * m))
    for i in range(n):
        factor[i, :, i * m:(i + 1) * m] = se[i][:, None] * np.linalg.cholesky(R)
    outputs = crn.simulator(training.design) + factor @ np.random.default_rng(8).standard_normal(n * m)
    data = dataclasses.replace(training, outputs=outputs, output_se=se, output_noise_factor=factor)
    return data, dataclasses.replace(data, output_noise_factor=None, output_corr=np.broadcast_to(R, (n, m, m)).copy())


def assert_same_fit(a, b):
    """Two predictions from fits to the same data up to rounding, which moves the point where the
    hyperparameter optimizer stops: equal within 1e-4 of the standard deviations."""
    sd = b.sd
    assert np.max(np.abs(a.mean - b.mean) / sd) < 1e-4
    assert np.max(np.abs(a.cov - b.cov) / (sd[:, :, None] * sd[:, None, :])) < 1e-4


def test_runs_that_share_no_noise_are_treated_as_independent(crn, dataset, tmp_path):
    """A factor in which no two runs have a common column says that the runs are independent: every result is that
    of correlated_standard_errors with the runs' own correlations.  Each run keeps its own precision, the noise is
    taken out of the truncation covariance, and none of it is added to the latent prediction."""
    by_factor, by_run = _independent_runs(crn, dataset)
    usual = _fit(by_run, mode="correlated_standard_errors")
    new = _fit(by_factor)
    assert new.training_noise == "correlated_standard_errors" and new.semantics == usual.semantics
    np.testing.assert_allclose(new.noise_correlation, by_run.output_corr, atol=1e-12)
    for a, b in zip(new._state["gps"], usual._state["gps"]):
        np.testing.assert_allclose(a.alpha, b.alpha, rtol=1e-10)
        assert np.ptp(a.alpha) > 10 * a.alpha.min()  # the noisier runs weigh less
    points = np.array([[0.2, 0.4], [0.6, 1.5], [0.9, 0.9]])
    a, b = new.predict(points), usual.predict(points)
    assert_same_fit(a, b)
    np.testing.assert_allclose(new.predict_marginal(points)[1], a.sd**2, rtol=1e-10)
    np.testing.assert_allclose(new.truncation_cov, usual.truncation_cov, atol=1e-10 * np.abs(b.cov).max())
    scale = b.sd[:, :, None, None] * b.sd[None, None, :, :]
    assert np.max(np.abs(new.joint_covariance(points) - usual.joint_covariance(points)) / scale) < 1e-4
    draws = [e.sample_component_functions(points, 5, np.random.default_rng(2)) for e in (new, usual)]
    assert np.max(np.abs(draws[0] - draws[1]) / np.sqrt(b.component_var)) < 1e-3
    noise = new.metadata()["training_noise"]
    assert "share a column" in noise["independent_runs"] and "independent_runs" not in usual.metadata()["training_noise"]
    assert "P mean(N_i) P is subtracted" in new.metadata()["truncation"]["definition"]
    new.save(tmp_path / "emulator")
    np.testing.assert_array_equal(PCAGPEmulator.load(tmp_path / "emulator").predict(points).cov, a.cov)


def test_validation_of_runs_that_share_no_noise(crn, dataset):
    """Held-out independent runs add their own noise once, apart from the emulator covariance that an inflation
    factor multiplies: the same checks as with correlated_standard_errors."""
    by_factor, by_run = _independent_runs(crn, dataset)
    C, results = dataset.measurement_cov, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for data, mode in ((by_factor, SHARED), (by_run, "correlated_standard_errors")):
            holdout = validate_holdout(data, _settings(mode=mode), fraction=0.2, split_seed=1, fit_seed=2,
                                       measurement_cov=C)
            assert not holdout.prediction_includes_target_noise
            assert "expected_from_target_noise" in holdout.metrics["error_vs_measurement"]
            metrics, table = cross_validate(data, _settings(mode=mode), folds=4, split_seed=1, fit_seed=2,
                                            measurement_cov=C)
            nested = cross_validated_inflation(data, _settings(mode=mode), folds=4, split_seed=1, fit_seed=2,
                                               measurement_cov=C)  # closure's, for each mock's emulator
            assert nested == metrics["emulator_inflation"]["factor"]
            results.append((holdout, metrics, table))
    (a, a_cv, a_table), (b, b_cv, b_table) = results
    np.testing.assert_allclose(a.comparison_sd, b.comparison_sd, rtol=1e-4)
    assert a.metrics["marginal"]["rms_z"] == pytest.approx(b.metrics["marginal"]["rms_z"], rel=1e-4)
    np.testing.assert_allclose(a_table["likelihood_chi2_per_observable"], b_table["likelihood_chi2_per_observable"],
                               rtol=1e-4)
    assert a_cv["emulator_inflation"]["factor"] == pytest.approx(
        b_cv["emulator_inflation"]["factor"], rel=1e-3)


def test_one_shared_column_makes_the_noise_shared(crn, dataset):
    """Two runs with a common column share noise: the realized-output treatment is used.  If one of them is held out,
    the others share none; predicting its noisy value then adds all of its noise."""
    data, _ = _independent_runs(crn, dataset)
    factor = data.output_noise_factor.copy()
    factor[1, :, 0] = factor[0, :, 0]
    data = dataclasses.replace(data, output_noise_factor=factor, output_se=np.sqrt((factor**2).sum(axis=2)))
    assert data.recognize_independent_runs() is data
    shared = _fit(data)
    assert shared.training_noise == SHARED and shared._state["noise_rank"] == factor.shape[2]
    assert np.abs(shared.noise_covariance(data.design[:2])).max() > 0

    rest = _fit(data.subset(data.design_ids[1:]))
    assert rest.training_noise == "correlated_standard_errors"
    F, point = factor[:1], data.design[:1]
    latent, noisy = rest.predict(point), rest.predict(point, noise_factor=F)
    own = np.einsum("plr,pqr->plq", F, F)
    np.testing.assert_allclose(noisy.mean, latent.mean)
    np.testing.assert_allclose(noisy.cov - latent.cov, own, rtol=1e-8, atol=1e-12 * own.max())
    np.testing.assert_allclose(rest.noise_covariance(point, F), own, rtol=1e-10)
    assert np.all(rest.noise_covariance(point) == 0)
    W, scale = rest._state["components"], rest._state["output_scale"]
    scores = np.einsum("jl,lq,jq->j", W / scale, own[0], W / scale)
    np.testing.assert_allclose(noisy.component_var - latent.component_var, scores[None], rtol=1e-6)
    np.testing.assert_allclose(rest.predict_components(point, F)[1], noisy.component_var)
    with pytest.raises(PocketknifeError, match="noise factor must have shape"):
        rest.predict(point, noise_factor=F[:, :-1])
    with warnings.catch_warnings():  # every split, also those that hold out one of the pair
        warnings.simplefilter("ignore")
        for uncertainty in (True, False):
            metrics, _ = cross_validate(data, _settings(), folds=data.n_design // 2, split_seed=1, fit_seed=2,
                                        measurement_cov=dataset.measurement_cov, emulator_uncertainty=uncertainty)
            assert np.isfinite(metrics["likelihood_chi2_per_observable"])


def test_a_factor_file_without_shared_columns_describes_independent_runs(crn_dir, tmp_path, capsys):
    """From the files to the report.  A zero standard error needs no direction in the factor."""
    plain = load_dataset(load_config(crn_dir / "config.yaml"))
    assert plain.simulation_corr is None and plain.simulation_noise_factor is not None
    table = (crn_dir / "simulations.csv").read_text().splitlines()
    fields = table[1].split(",")
    table[1] = ",".join(fields[:-1] + ["0.0"])  # the standard error of one value
    (crn_dir / "simulations.csv").write_text("\n".join(table) + "\n")
    n, m = plain.simulations.shape
    factor = np.zeros((n, m, n * m))
    R = np.full((m, m), 0.4) + 0.6 * np.eye(m)
    for i in range(n):
        factor[i, :, i * m:(i + 1) * m] = np.linalg.cholesky(R)
    l = plain.observable_ids.index(fields[table[0].split(",").index("observable_id")])
    i = plain.design_ids.index(fields[table[0].split(",").index("design_id")])
    factor[i, l] = 0
    _write_factor(crn_dir / "simulation_correlation.h5", plain.design_ids, plain.observable_ids, factor)

    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 0
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}
        config["sensitivity"] = {"samples": 256, "constraint_points": 20}

    edit_yaml(crn_dir / "config.yaml", change)
    dataset = load_dataset(load_config(crn_dir / "config.yaml"))
    assert dataset.simulation_noise_factor is None and dataset.simulation_corr.shape == (n, m, m)
    expected = np.broadcast_to(R, (n, m, m)).copy()
    expected[i, l], expected[i, :, l] = np.eye(m)[l], np.eye(m)[l]
    np.testing.assert_allclose(dataset.simulation_corr, expected, atol=1e-12)
    assert dataset.simulation_corr_info["between_design_points"] is False
    assert main(["validate", str(crn_dir / "config.yaml")]) == 0
    assert "the design runs share no noise" in capsys.readouterr().out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(crn_dir / "config.yaml")
    summary = (record.run_dir / "summary.md").read_text()
    assert record.status == "completed" and record.emulator.training_noise == "correlated_standard_errors"
    assert "The design runs share no noise" in summary and "fixed per-point GP observation noise" in summary
    assert "one matrix per design point" in summary and "realized output" not in summary


def test_independent_share_tracks_the_noise_not_shared_between_runs(crn):
    """The example's noise with a private part (independent between design points and observables) of 30%
    of its variance.  The share used for held-out runs, the factor's leave-one-out error, lies near 0.3
    (measured 0.34: it also holds the factor's interpolation error).  The GPs' learned independent share
    lies near the private part's share of the noise in the retained components (0.16 here; measured 0.12,
    a little low as maximum-likelihood noise levels are on 40 points).  Both are near 0 without one."""
    design = crn.design_points()
    factor = crn.noise_factor(design)
    n, m, _ = factor.shape
    se = np.linalg.norm(factor, axis=2)
    private = np.zeros((n, m, n * m))
    for i in range(n):
        private[i, :, i * m:(i + 1) * m] = np.diag(se[i])
    ids = tuple(f"d{i:03d}" for i in range(n))
    shares = {}
    for fraction in (0.0, 0.3):
        F = np.concatenate([np.sqrt(1 - fraction) * factor, np.sqrt(fraction) * private], axis=2)
        values = []
        for rep in range(3):
            xi = np.random.default_rng(40 + rep).standard_normal(F.shape[2])
            training = TrainingData(design_ids=ids, parameter_names=("theta_1", "theta_2"),
                                    observable_ids=tuple(crn.OBSERVABLE_IDS), design=design,
                                    outputs=crn.simulator(design) + F @ xi, output_se=np.linalg.norm(F, axis=2),
                                    output_noise_factor=F)
            emulator = _fit(training, seed=rep)
            W, scale = emulator._state["components"], emulator._state["output_scale"]
            part = np.sqrt(fraction) * private / scale[None, :, None]
            whole = F / scale[None, :, None]
            truth = (np.einsum("jl,ilr->ijr", W, part) ** 2).sum() / (np.einsum("jl,ilr->ijr", W, whole) ** 2).sum()
            values.append((emulator._state["learned_independent_share"], truth, emulator._state["private_noise_share"]))
        shares[fraction] = np.mean(values, axis=0)
    assert shares[0.0][0] < 0.01
    assert shares[0.0][2] < 0.02
    learned, truth, private = shares[0.3]
    assert 0.5 * truth < learned < 1.1 * truth
    assert 0.25 < private < 0.4


# --------------------------------------------------------------------------- averaged hyperparameters


def _averaged(k=3, prior="saas", steps=400):
    return PCAGPSettings(pca_components=k, training_noise=SHARED, hyperparameters="averaged",
                         averaging={"prior": prior, "draws": 8, "steps": steps})


def _fit_averaged(training, seed=1, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PCAGPEmulator(_averaged(**settings), seed=seed).fit(training)


def _partly_shared(crn, n=20, fraction=0.3, seed=3):
    """Runs of the example's simulator whose noise is shared but for ``fraction`` of its variance."""
    design = crn.design_points(n)
    factor = crn.noise_factor(design)
    m, se = factor.shape[1], np.linalg.norm(factor, axis=2)
    private = np.zeros((n, m, n * m))
    for i in range(n):
        private[i, :, i * m:(i + 1) * m] = np.diag(se[i])
    F = np.concatenate([np.sqrt(1 - fraction) * factor, np.sqrt(fraction) * private], axis=2)
    xi = np.random.default_rng(seed).standard_normal(F.shape[2])
    return TrainingData(design_ids=tuple(f"d{i:03d}" for i in range(n)), parameter_names=("theta_1", "theta_2"),
                        observable_ids=tuple(crn.OBSERVABLE_IDS), design=design, outputs=crn.simulator(design) + F @ xi,
                        output_se=np.linalg.norm(F, axis=2), output_noise_factor=F)


def test_averaged_gps_take_the_unshared_noise_from_the_factor(crn):
    """Each component is the equal mixture of GPs whose noise is pi times its mean projected run noise, with pi the
    factor's leave-one-out error: against the textbook formulas; the noise is no part of the prediction."""
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    training = _partly_shared(crn)
    emulator = _fit_averaged(training)
    s = emulator._state
    pi = s["private_noise_share"]
    assert 0.25 < pi < 0.5 and pi == pytest.approx(s["factor_leave_one_out_error"])
    U = (training.design - s["input_lower"]) / (s["input_upper"] - s["input_lower"])
    new = np.random.default_rng(0).uniform(0, 1, (6, 2))
    scores = s["pca"].transform((training.outputs - s["output_mean"]) / s["output_scale"])
    run_noise = (np.einsum("jl,ilr->ijr", s["components"], s["noise_factor_train"]) ** 2).sum(axis=2).mean(axis=0)
    got_mean, got_var = emulator._component_predictions(new)
    for j, gp in enumerate(s["gps"]):
        y, noise = scores[:, j] - scores[:, j].mean(), pi * run_noise[j] + 1e-8 * scores[:, j].var()
        assert s["independent_noise"][j] == pytest.approx(pi * run_noise[j])
        means, variances = [], []
        for theta in np.exp(gp.log_theta):
            v = scores[:, j].var()
            kernel = ConstantKernel(v * theta[0]) * Matern(theta[1:], nu=2.5) + ConstantKernel(v)
            K = kernel(U) + noise * np.eye(len(U))
            Ks = kernel(new, U)
            means.append(scores[:, j].mean() + Ks @ np.linalg.solve(K, y))
            variances.append(kernel.diag(new) - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T)))
        np.testing.assert_allclose(got_mean[:, j], np.mean(means, axis=0), rtol=1e-5)
        np.testing.assert_allclose(got_var[:, j], np.mean(variances, axis=0) + np.var(means, axis=0), rtol=1e-3)


def test_averaged_emulator_with_shared_noise_is_consistent(crn, tmp_path):
    """Joint covariance and draws agree with predict, the shared noise included; a saved emulator predicts the same."""
    training = _partly_shared(crn)
    emulator = _fit_averaged(training)
    points = training.design[:4] + 0.01
    prediction = emulator.predict(points)
    joint = emulator.joint_covariance(points)
    for i in range(len(points)):
        np.testing.assert_allclose(joint[i, :, i, :], prediction.cov[i], rtol=1e-6, atol=1e-12)
    n, m = prediction.mean.shape
    assert np.linalg.eigvalsh(joint.reshape(n * m, n * m))[0] > -1e-8 * np.trace(joint.reshape(n * m, n * m))
    mean, _ = emulator.predict_components(points)
    draws = emulator.sample_component_functions(points, 20000, np.random.default_rng(1))
    s = emulator._state
    unit = (points - s["input_lower"]) / (s["input_upper"] - s["input_lower"])
    shared = (np.einsum("jl,plr->pjr", s["components"], emulator._local_factor(unit)) ** 2).sum(axis=2)
    total = emulator._component_predictions(unit)[1] + shared
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=5 * np.sqrt(total.max() / 20000))
    np.testing.assert_allclose(draws.var(axis=0), total, rtol=0.06)
    F = training.output_noise_factor[:4]
    noisy = emulator.predict(points, noise_factor=F)
    np.testing.assert_allclose(emulator.noise_covariance(points, F),
                               s["private_noise_share"] * np.einsum("plr,pqr->plq", F, F), rtol=1e-6, atol=1e-12)
    emulator.save(tmp_path / "e")
    loaded = PCAGPEmulator.load(tmp_path / "e")
    np.testing.assert_array_equal(loaded.predict(points).cov, prediction.cov)
    np.testing.assert_array_equal(loaded.predict(points, noise_factor=F).cov, noisy.cov)


@pytest.mark.parametrize("prior", ["saas", "weak"])
def test_averaging_corrects_a_few_runs_error_bars_with_shared_noise(crn, prior):
    """12 runs, 30% of the noise not shared: against the noise-free simulator, the best fit's full chi2/m is well above
    1, and averaging brings it to about 1 (12 noise realizations of the prototype: 1.9 and 1.0 on average)."""
    new = np.random.default_rng(5).uniform([0, 0], [1, 2], (60, 2))
    chi2 = {"best": [], "averaged": []}
    for seed in range(4):
        training = _partly_shared(crn, n=12, seed=seed)
        for name, emulator in (("best", _fit(training, k=4, restarts=3, seed=seed)),
                               ("averaged", _fit_averaged(training, k=4, prior=prior, steps=600, seed=seed))):
            p = emulator.predict(new)
            r = p.mean - crn.simulator(new)
            chi2[name].append(np.mean([x @ np.linalg.solve(c, x) / len(x) for x, c in zip(r, p.cov)]))
    assert np.mean(chi2["averaged"]) < 1.5 and np.mean(chi2["averaged"]) < 0.9 * np.mean(chi2["best"])


def test_without_unshared_noise_nothing_is_added(dataset):
    training = dataset.training_data()
    emulator = _fit_averaged(training)
    share = emulator._state["private_noise_share"]
    assert share < 0.03 and all(gp["independent_noise_normalized"] < 0.05 for gp in emulator.metadata()["gaussian_processes"])


def test_averaged_run_with_shared_noise(crn_dir):
    """Run, resume, closure and comparison; the texts say that the unshared noise was set, not learned."""
    from bayesian_pocketknife import run_closure, run_comparison

    def change(config):
        settings = config["emulator"]["settings"]
        settings.pop("optimizer_restarts", None)
        settings.update(hyperparameters="averaged", averaging={"draws": 8, "steps": 300})
        config["inference"]["settings"].update(nsteps=300, discard=100, on_diagnostic_flags="warn")
        config["validation"]["cross_validation_folds"] = 3
        config["closure"] = {**config.get("closure", {}), "mocks": 3, "folds": 3, "on_diagnostic_flags": "warn"}
        config["comparison"] = {"emulators": [
            {"name": "best fit", "settings": {"hyperparameters": "optimized", "optimizer_restarts": 1}}, {"name": "averaged"}]}
    edit_yaml(crn_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(crn_dir / "config.yaml")
        resumed = resume_run(record.run_dir, nsteps=400)
        closure = run_closure(crn_dir / "config.yaml")
        table = run_comparison(crn_dir / "config.yaml").comparison.table
    summary = (record.run_dir / "summary.md").read_text()
    assert "set to that share of the supplied noise, not learned" in summary
    assert "a learned noise term" not in summary and "Learned noise" not in summary
    noise = record.emulator.metadata()["training_noise"]
    assert noise["independent_noise_set"] and noise["independent_noise_share"] == pytest.approx(noise["private_noise_share"])
    assert "learn" not in noise["model"] and "learned noise term" not in record.emulator.semantics
    assert resumed.status == "completed" and closure.status == "completed" and len(closure.mocks) == 3
    assert table["failed"].isna().all() and list(table["emulator"]) == ["best fit", "averaged"]


def test_emulators_from_the_previous_treatment_are_refused(dataset, tmp_path, monkeypatch):
    """Saved by 0.5-0.8: their state has noise_KinvG, and their GPs reference SharedNoiseKernel, which no
    longer exists, so unpickling them fails before the state can be read."""
    import bayesian_pocketknife.emulator as emulator_module

    emulator = _fit(dataset.training_data())
    emulator._state["noise_KinvG"] = []
    emulator.save(tmp_path / "old")
    with pytest.raises(PocketknifeError, match="before 0.9"):
        PCAGPEmulator.load(tmp_path / "old")

    class SharedNoiseKernel:  # stands in for the removed class while the old emulator is saved
        requires_vector_input = True  # saving makes a prediction

    SharedNoiseKernel.__qualname__ = "SharedNoiseKernel"
    SharedNoiseKernel.__module__ = emulator_module.__name__
    with monkeypatch.context() as patch:
        patch.setattr(emulator_module, "SharedNoiseKernel", SharedNoiseKernel, raising=False)
        emulator._state["gps"][0].kernel = SharedNoiseKernel()
        emulator.save(tmp_path / "older")
    assert not hasattr(emulator_module, "SharedNoiseKernel")
    with pytest.raises(PocketknifeError, match="before 0.9"):
        PCAGPEmulator.load(tmp_path / "older")


@pytest.mark.slow
def test_latent_predictions_are_calibrated_and_independent_treatment_is_not(crn):
    """Monte Carlo over the shared noise realization: the latent emulator is calibrated against the
    true noise-free simulator; the same data treated as independent between points are overconfident."""
    design = crn.design_points()
    factor = crn.noise_factor(design)
    test = crn.design_points(30, seed=5)
    truth = crn.simulator(test)
    ids = tuple(f"d{i:03d}" for i in range(len(design)))
    z = {SHARED: [], "independent_standard_errors": []}
    noisy = []
    test_factor = crn.noise_factor(test)
    for rep in range(12):
        xi = np.random.default_rng(100 + rep).standard_normal(crn.RANK)
        base = dict(design_ids=ids, parameter_names=("theta_1", "theta_2"), observable_ids=tuple(crn.OBSERVABLE_IDS),
                    design=design, outputs=crn.simulator(design) + factor @ xi,
                    output_se=np.linalg.norm(factor, axis=2))
        for mode in z:
            extra = {"output_noise_factor": factor} if mode == SHARED else {}
            emulator = _fit(TrainingData(**base, **extra), mode=mode, seed=rep)
            prediction = emulator.predict(test)
            z[mode].append((truth - prediction.mean) / prediction.sd)
            if mode == SHARED:
                held_out = emulator.predict(test, noise_factor=test_factor)
                noisy.append((truth + test_factor @ xi - held_out.mean) / held_out.sd)
    rms = {mode: float(np.sqrt(np.mean(np.square(values)))) for mode, values in z.items()}
    per_observable = np.sqrt(np.mean(np.square(z[SHARED]), axis=(0, 1)))
    noisy_per_observable = np.sqrt(np.mean(np.square(noisy), axis=(0, 1)))
    # Measured: 1.04, per observable at most 1.28 (2.41 treated as independent; 1.18 without centring
    # the noise on the training mean). Noisy held-out values: at most 1.04 per observable.
    assert 0.85 < rms[SHARED] < 1.12
    assert per_observable.max() < 1.5
    # Noisy held-out values: conservative on this smooth toy (the GP signal variance dominates), never
    # overconfident.
    assert noisy_per_observable.max() < 1.2
    assert rms["independent_standard_errors"] > 1.8


# --------------------------------------------------------------------------- validation and closure


def test_validation_predicts_the_noisy_held_out_values(dataset, tmp_path):
    training = dataset.training_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = validate_holdout(training, _settings(), fraction=0.2, split_seed=1, fit_seed=2,
                                  measurement_cov=dataset.measurement_cov)
    assert result.prediction_includes_target_noise
    np.testing.assert_array_equal(result.comparison_sd, result.prediction.sd)
    expected = result.emulator.predict(result.test.design, noise_factor=result.test.output_noise_factor)
    np.testing.assert_allclose(result.prediction.mean, expected.mean)
    assert 0.5 < result.metrics["marginal"]["rms_z"] < 1.5
    assert "expected_from_target_noise" not in result.metrics["error_vs_measurement"]
    result.save(tmp_path)
    loaded = ValidationResult.load(tmp_path, result.emulator)
    assert loaded.prediction_includes_target_noise
    np.testing.assert_array_equal(loaded.comparison_sd, result.comparison_sd)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics, table = cross_validate(training, _settings(), folds=4, split_seed=1, fit_seed=2,
                                        measurement_cov=dataset.measurement_cov)
    assert len(table) == training.n_design and 0.5 < metrics["likelihood_chi2_per_observable"] < 1.5


def test_closure_mocks_use_the_noisy_target(dataset):
    emulator = _fit(dataset.training_data())
    problem, truth = mock_problem(dataset, emulator, 5, np.random.default_rng(0))
    assert isinstance(problem.emulator, NoisyTarget)
    np.testing.assert_array_equal(problem.measurement_cov, dataset.measurement_cov)  # the noise is in the emulator
    theta = np.array([[0.3, 0.9], truth])
    expected = emulator.predict(theta, noise_factor=np.repeat(dataset.simulation_noise_factor[5:6], 2, axis=0))
    np.testing.assert_allclose(problem.predict(theta).cov, expected.cov)
    assert np.all(np.isfinite(problem.log_posterior(theta)))
    # Without the emulator uncertainty, the noise-driven part of the noisy prediction's covariance
    # (conditional on the training values) goes into the likelihood covariance, not the target's
    # unconditional F F^T.
    problem, _ = mock_problem(dataset, emulator, 5, np.random.default_rng(0), emulator_uncertainty=False)
    noise = emulator.noise_covariance(dataset.design[5:6], dataset.simulation_noise_factor[5:6])[0]
    np.testing.assert_allclose(problem.measurement_cov, dataset.measurement_cov + noise)
    F = dataset.simulation_noise_factor[5]
    assert np.trace(noise) < 0.5 * np.trace(F @ F.T)


def test_run_and_resume_with_design_correlated_noise(crn_dir, tmp_path):
    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}
        config["sensitivity"] = {"samples": 256, "constraint_points": 20}

    edit_yaml(crn_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(crn_dir / "config.yaml")
        assert record.status == "completed"
        assert (record.run_dir / "inputs" / "simulation_correlation.h5").is_file()
        with np.load(record.run_dir / "validation" / "predictions.npz") as saved:
            assert bool(saved["prediction_includes_target_noise"])
        summary = (record.run_dir / "summary.md").read_text()
        assert "correlated between observables and between design points" in summary
        assert "If the noise model were exact" in summary
        longer = resume_run(record.run_dir, nsteps=160)
    assert longer.status == "completed"


def test_cross_validation_warns_when_the_emulator_uncertainty_is_off(dataset):
    with pytest.warns(PocketknifeWarning, match="cannot show the error.*Measured at 40 held-out"):
        metrics, _ = cross_validate(dataset.training_data(), _settings(), folds=4, split_seed=1, fit_seed=2,
                                    measurement_cov=dataset.measurement_cov, emulator_uncertainty=False)
    assert "optimistic" in metrics["caveat"]
    size = metrics["ignored_shared_noise_error"]
    assert size["n_points"] == 40
    # On the example the ignored error is comparable with the measurement error.
    assert 0.1 < size["variance_over_measurement_median"] < size["variance_over_measurement_max"] < 5
    assert 0.05 < size["expected_extra_chi2_per_observable"] < 2


def test_ignored_noise_error_measures_the_latent_noise_covariance(dataset):
    emulator = _fit(dataset.training_data())
    points = dataset.design[:6]
    N = emulator.noise_covariance(points)
    C = np.asarray(dataset.measurement_cov)
    size = ignored_noise_error(N, C, dataset.observable_ids)
    ratio = np.array([np.diag(n) / np.diag(C) for n in N])
    assert size["variance_over_measurement_max"] == pytest.approx(ratio.max())
    assert size["variance_over_measurement_median"] == pytest.approx(np.median(ratio))
    expected = np.mean([np.trace(np.linalg.solve(C, n)) for n in N]) / C.shape[0]
    assert size["expected_extra_chi2_per_observable"] == pytest.approx(expected)
    assert size["by_observable"][size["largest_observable"]]["max"] == pytest.approx(ratio.max())
    # No warning without emulator uncertainty off: the measured error is not computed.
    with warnings.catch_warnings():
        warnings.simplefilter("error", PocketknifeWarning)
        metrics, _ = cross_validate(dataset.training_data(), _settings(), folds=4, split_seed=1, fit_seed=2,
                                    measurement_cov=dataset.measurement_cov)
    assert "ignored_shared_noise_error" not in metrics and "caveat" not in metrics
