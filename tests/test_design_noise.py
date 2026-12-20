"""Training noise correlated between design points (common random numbers):
``training_noise: design_correlated_standard_errors`` with an HDF5 noise factor."""

from __future__ import annotations

import importlib.util
import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from bayesian_pocketknife.closure import NoisyTarget, mock_problem
from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import TrainingData, load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator, ignored_noise_error
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeError, PocketknifeWarning
from bayesian_pocketknife.runner import resume_run, run_analysis
from bayesian_pocketknife.validation import ValidationResult, cross_validate, validate_holdout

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
    np.testing.assert_array_equal(new[2], old[2])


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


def test_component_gps_match_a_direct_posterior(dataset):
    """Each score's GP: observation noise G G^T between design points (centred factor), and targets
    whose noise has centred factor g: latent (g from -mean F) and noisy (g from F* - mean F)."""
    training = dataset.training_data()
    emulator = _fit(training)
    state = emulator._state
    W, scale, sd = state["components"], state["output_scale"], state["score_sd"]
    F = training.output_noise_factor / scale[None, :, None]
    Fbar = F.mean(axis=0)
    unit = (training.design - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    scores = emulator.transform_outputs(training.outputs)[0]
    points = np.array([[0.3, 0.5], [0.8, 1.7], [0.55, 1.1]])
    unit_points = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    target = dataset.simulation_noise_factor[:3] / scale[None, :, None]  # any factor rows will do
    u_latent, v_latent = emulator.predict_components(points)
    u_noisy, v_noisy = emulator.predict_components(points, noise_factor=dataset.simulation_noise_factor[:3])
    for j, gp in enumerate(state["gps"]):
        kernel = gp.kernel_.kernel  # without the noise term
        G = np.einsum("l,ilr->ir", W[j], F - Fbar) / sd[j]
        K = kernel(unit) + G @ G.T + 1e-8 * np.eye(len(unit))
        y = (scores[:, j] - scores[:, j].mean()) / sd[j]
        for g, u, v in ((np.broadcast_to(-(W[j] @ Fbar) / sd[j], (3, G.shape[1])), u_latent, v_latent),
                        (np.einsum("l,ilr->ir", W[j], target - Fbar) / sd[j], u_noisy, v_noisy)):
            cross = kernel(unit_points, unit) + g @ G.T
            mean = scores[:, j].mean() + sd[j] * cross @ np.linalg.solve(K, y)
            var = sd[j] ** 2 * (kernel.diag(unit_points) + (g**2).sum(axis=1)
                                - np.einsum("pi,pi->p", cross, np.linalg.solve(K, cross.T).T))
            np.testing.assert_allclose(u[:, j], mean, rtol=1e-6, atol=1e-9 * sd[j])
            np.testing.assert_allclose(v[:, j], var, rtol=1e-5, atol=1e-10 * sd[j] ** 2)


def test_covariance_is_the_error_covariance_of_the_per_component_predictor(dataset):
    """Direct numpy oracle: score j's prediction is k~^T K^-1 y_j with y_j = h_j(X) + G_j xi, so its
    error has the xi coefficients b_j = c_j - G_j^T K^-1 k~; the covariance is
    W^T diag(v - |b|^2) W + Q Q^T + truncation, with Q = W^T b + P (F* - Fbar)."""
    training = dataset.training_data()
    emulator = _fit(training)
    state = emulator._state
    W, scale, sd = state["components"], state["output_scale"], state["score_sd"]
    P = np.eye(len(scale)) - W.T @ W
    Fbar = training.output_noise_factor.mean(axis=0) / scale[:, None]
    points, factor = training.design[:4] + 0.01, training.output_noise_factor[:4]
    unit = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    for given in (None, factor):
        D = (np.zeros_like(factor) if given is None else given / scale[None, :, None]) - Fbar
        u, v = emulator.predict_components(points, noise_factor=given)
        Bs = np.empty((len(points), len(sd), D.shape[2]))
        for j, gp in enumerate(state["gps"]):
            X = gp.X_train_
            G = X[:, unit.shape[1]:]
            c = np.einsum("l,ilr->ir", W[j], D) / sd[j]
            x = np.hstack([unit, c])
            K = gp.kernel_(X) + gp.alpha * np.eye(len(X))
            ktilde = gp.kernel_(X, x)
            Bs[:, j] = sd[j] * (c - (np.linalg.solve(K, G).T @ ktilde).T)
        Q = np.einsum("jl,pjr->plr", W, Bs) + np.einsum("al,ilr->iar", P, D)
        signal = v - (Bs**2).sum(axis=2)
        assert signal.min() > -1e-9 * v.max()
        expected = (np.einsum("ki,pk,kj->pij", W, np.clip(signal, 0, None), W) + np.einsum("plr,pqr->plq", Q, Q)
                    + state["truncation_cov"]) * np.outer(scale, scale)
        prediction = emulator.predict(points, noise_factor=given)
        np.testing.assert_allclose(prediction.cov, expected, rtol=1e-7, atol=1e-12 * np.abs(expected).max())
        assert np.all(np.linalg.eigvalsh(prediction.cov) > -1e-12 * np.abs(prediction.cov).max())
        np.testing.assert_allclose(emulator.noise_covariance(points, given),
                                   np.einsum("plr,pqr->plq", Q, Q) * np.outer(scale, scale),
                                   rtol=1e-7, atol=1e-12 * np.abs(expected).max())
    marginal_mean, marginal_var = emulator.predict_marginal(points)
    latent = emulator.predict(points)
    np.testing.assert_allclose(marginal_mean, latent.mean)
    np.testing.assert_allclose(marginal_var, latent.sd**2, rtol=1e-10)


def test_function_draws_share_the_noise_coefficients_across_components(dataset):
    """One xi per draw drives every component, so the draws' score covariance at a point is
    diag(signal) + B B^T, with the cross-component terms that predict() keeps."""
    emulator = _fit(dataset.training_data())
    state = emulator._state
    points = np.array([[0.3, 0.8], [0.7, 1.4]])
    unit = (points - state["input_lower"]) / (state["input_upper"] - state["input_lower"])
    _, v, signal, B = emulator._shared_terms(unit, None, output="coefficients")
    draws = emulator.sample_component_functions(points, 40000, np.random.default_rng(3))
    for i in range(len(points)):
        expected = np.diag(signal[i]) + B[i] @ B[i].T
        empirical = np.cov(draws[:, i, :], rowvar=False)
        scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        np.testing.assert_allclose(empirical / scale, expected / scale, atol=0.03)
        np.testing.assert_allclose(np.diag(expected), v[i], rtol=1e-8)
    off = np.abs(B[0] @ B[0].T - np.diag(np.diag(B[0] @ B[0].T)))
    assert off.max() > 0.1 * np.diag(expected).min()  # the cross terms matter on this example


def test_noise_variance_helpers_use_the_centred_factor(dataset):
    """Held-out residuals are centred on the noisy training mean, so their noise is (F - Fbar) xi."""
    training = dataset.training_data()
    emulator = _fit(training)
    W, scale = emulator._state["components"], emulator._state["output_scale"]
    factor = training.output_noise_factor[:5]
    D = (factor - training.output_noise_factor.mean(axis=0)) / scale[None, :, None]
    P = np.eye(len(scale)) - W.T @ W
    np.testing.assert_allclose(emulator.component_noise_variance(None, noise_factor=factor),
                               (np.einsum("jl,ilr->ijr", W, D) ** 2).sum(-1))
    np.testing.assert_allclose(emulator.residual_noise_variance(None, noise_factor=factor),
                               (np.einsum("al,ilr->iar", P, D) ** 2).sum(-1))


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


def test_truncation_noise_removal_matches_monte_carlo(dataset):
    """The subtracted noise energy is E[tr(P sum_i (e_i - mean e)(e_i - mean e)^T P)] / (n - 1)."""
    training = dataset.training_data()
    emulator = _fit(training)
    W, scale = emulator._state["components"], emulator._state["output_scale"]
    P = np.eye(len(scale)) - W.T @ W
    F = training.output_noise_factor / scale[None, :, None]
    xi = np.random.default_rng(5).standard_normal((4000, F.shape[2]))
    e = np.einsum("ilr,dr->dil", F, xi)
    centred = e - e.mean(axis=1, keepdims=True)
    energy = (np.einsum("al,dil->dia", P, centred) ** 2).sum(axis=(1, 2)).mean() / (len(F) - 1)
    removed = emulator.metadata()["training_noise"]["truncation_noise_trace_removed"]
    assert removed == pytest.approx(energy, rel=0.05)
    # Treating the same noise as independent between design points would remove far more.
    independent = np.trace(P @ np.einsum("ilr,iqr->lq", F, F) / len(F) @ P)
    assert independent > 3 * removed


def test_block_diagonal_factor_is_close_to_independent_points(dataset):
    """Noise private to each design point (correlated only between observables) is what
    correlated_standard_errors models. The component GPs agree up to the O(1/n) mean-noise offset
    that only the new mode accounts for; the full covariance differs by the noise correlations between
    components, which only the new mode keeps."""
    training = dataset.training_data()
    n, m = training.outputs.shape
    R = np.full((m, m), 0.4) + 0.6 * np.eye(m)
    L = np.linalg.cholesky(R)
    factor = np.zeros((n, m, n * m))
    for i in range(n):
        factor[i, :, i * m:(i + 1) * m] = training.output_se[i][:, None] * L
    base = {k: getattr(training, k) for k in ("design_ids", "parameter_names", "observable_ids", "design",
                                               "outputs", "output_se")}
    old = _fit(TrainingData(**base, output_corr=R), mode="correlated_standard_errors", restarts=3)
    new = _fit(TrainingData(**base, output_noise_factor=factor), restarts=3)
    np.testing.assert_allclose(new.truncation_cov, old.truncation_cov, rtol=1e-10, atol=1e-16)
    points = np.array([[0.2, 0.4], [0.6, 1.5], [0.9, 0.9]])
    a, b = old.predict(points), new.predict(points)
    assert np.max(np.abs(a.mean - b.mean) / a.sd) < 0.05
    np.testing.assert_allclose(new.predict_components(points)[1], old.predict_components(points)[1], rtol=0.1)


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
