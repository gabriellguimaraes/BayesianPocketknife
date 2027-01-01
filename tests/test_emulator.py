from __future__ import annotations

import copy
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
import sklearn
from sklearn.decomposition import PCA

from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import TrainingData, load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator, RecordingLBFGSB, _covariance_root
from bayesian_pocketknife.errors import ConfigError, PocketknifeError, PocketknifeWarning
from bayesian_pocketknife.multifidelity import load_emulator

from .conftest import EXAMPLE


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(load_config(EXAMPLE / "config.yaml"))


@pytest.fixture(scope="module")
def fitted(dataset):
    training = dataset.training_data()
    train = training.subset(training.design_ids[:40])
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = PCAGPEmulator(settings, seed=7).fit(train)
    return emulator, train


def test_prediction_shapes_and_symmetry(fitted, dataset):
    emulator, _ = fitted
    points = dataset.design[:5]
    pred = emulator.predict(points)
    assert pred.mean.shape == (5, 9)
    assert pred.cov.shape == (5, 9, 9)
    assert pred.observable_ids == dataset.observable_ids
    np.testing.assert_array_equal(pred.cov, np.swapaxes(pred.cov, 1, 2))
    assert np.all(np.linalg.eigvalsh(pred.cov) > -1e-12 * pred.cov.max())
    single = emulator.predict(points[0])
    assert single.mean.shape == (1, 9) and single.cov.shape == (1, 9, 9)
    # Batch shape changes BLAS rounding; with large fitted GP amplitudes the cancellation in
    # K^-1 y amplifies it to ~1e-8 relative (far below any emulator uncertainty).
    np.testing.assert_allclose(single.mean[0], pred.mean[0], rtol=1e-6)
    frame = pd.DataFrame(points[:, ::-1], columns=["theta_2", "theta_1"])
    np.testing.assert_array_equal(emulator.predict(frame).mean, pred.mean)


def test_mean_matches_sklearn_inverse_transforms(fitted, dataset):
    emulator, _ = fitted
    points = dataset.design[40:]
    u, _ = emulator.predict_components(points)
    y_mean, y_scale = emulator.output_scaling
    independent = y_mean + y_scale * emulator.pca.inverse_transform(u)
    np.testing.assert_allclose(emulator.predict(points).mean, independent, rtol=1e-12, atol=1e-12)


def test_covariance_reconstruction_matches_monte_carlo(fitted, dataset):
    """Sample component values, reconstruct with sklearn, compare moments with the analytic covariance."""
    emulator, _ = fitted
    rng = np.random.default_rng(0)
    points = np.array([[0.35, 1.2], [0.9, 0.2], [0.05, 1.95]])  # interior and near corners
    pred = emulator.predict(points)
    y_mean, y_scale = emulator.output_scaling
    n_draw = 200_000
    for i in range(len(points)):
        u, v = pred.component_mean[i], pred.component_var[i]
        draws = u + np.sqrt(v) * rng.standard_normal((n_draw, len(u)))
        outputs = y_mean + y_scale * emulator.pca.inverse_transform(draws)
        gp_cov = pred.cov[i] - emulator.truncation_cov
        sd = np.sqrt(np.diag(gp_cov))
        np.testing.assert_allclose(outputs.mean(axis=0), pred.mean[i], atol=5 * sd.max() / np.sqrt(n_draw))
        empirical = np.cov(outputs, rowvar=False)
        # Compare in correlation-normalized units: MC error ~ sqrt(2/n_draw).
        np.testing.assert_allclose(empirical / np.outer(sd, sd), gp_cov / np.outer(sd, sd), atol=0.02)


def test_truncation_covariance_equals_discarded_eigencomponents(fitted):
    emulator, train = fitted
    y_mean, y_scale = emulator.output_scaling
    Z = (train.outputs - y_mean) / y_scale
    full = PCA(svd_solver="full").fit(Z)
    k = emulator.settings.pca_components
    W, lam = full.components_[k:], full.explained_variance_[k:]
    expected = (W.T * lam) @ W
    np.testing.assert_allclose(emulator.truncation_cov_standardized, expected, atol=1e-12)
    assert np.trace(expected) > 0  # the example really discards variance


def test_full_rank_pca_has_no_truncation_error():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(20, 2))
    Y = np.column_stack([np.sin(3 * X[:, 0]), X[:, 1] ** 2, X.sum(axis=1), np.cos(X[:, 0] * X[:, 1])])
    Y = Y + 0.05 * rng.standard_normal(Y.shape)
    training = TrainingData(tuple(f"p{i:02d}" for i in range(20)), ("a", "b"), ("o1", "o2", "o3", "o4"), X, Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = PCAGPEmulator(PCAGPSettings(pca_components=4, optimizer_restarts=0), seed=0).fit(training)
    assert np.abs(emulator.truncation_cov).max() < 1e-12


def test_components_interpolate_training_points(fitted):
    emulator, train = fitted
    scores, _ = emulator.transform_outputs(train.outputs)
    u, v = emulator.predict_components(train.design)
    np.testing.assert_allclose(u, scores, atol=1e-3 * scores.std())
    assert v.max() < 1e-4 * scores.var(axis=0).min()


def test_save_load_preserves_predictions(fitted, dataset, tmp_path):
    emulator, _ = fitted
    emulator.save(tmp_path / "emulator")
    assert (tmp_path / "emulator" / "metadata.json").is_file()
    loaded = PCAGPEmulator.load(tmp_path / "emulator")
    points = dataset.design
    a, b = emulator.predict(points), loaded.predict(points)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.cov, b.cov)
    assert loaded.parameter_names == emulator.parameter_names
    assert loaded.observable_ids == emulator.observable_ids
    with pytest.raises(Exception, match="refusing to overwrite"):
        emulator.save(tmp_path / "emulator")


def test_a_saved_emulator_that_does_not_work_here_is_refused(fitted, dataset, tmp_path, monkeypatch):
    """Unreadable, failing or predicting something else: refused, with the versions it was saved with."""
    emulator, _ = fitted
    with monkeypatch.context() as patch:
        patch.setattr(sklearn, "__version__", "0.0.1")
        emulator.save(tmp_path / "e")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # another version alone: the reference prediction is the same, so all is well
        PCAGPEmulator.load(tmp_path / "e")
    expected = r"saved with .*scikit-learn 0\.0\.1.*installed are .*Fit it again"
    model = tmp_path / "e" / "model.joblib"
    payload = joblib.load(model)

    joblib.dump({**payload, "reference": {**payload["reference"], "mean": payload["reference"]["mean"] * 1.1}}, model)
    with pytest.raises(PocketknifeError, match=f"gives other predictions .*{expected}"):
        load_emulator(tmp_path / "e")
    broken = copy.deepcopy(payload)
    del broken["state"]["gps"][0].kernel_
    joblib.dump(broken, model)
    with pytest.raises(PocketknifeError, match=f"cannot be used .*{expected}"):
        load_emulator(tmp_path / "e")
    joblib.dump({**payload, "settings": {**payload["settings"], "of_a_later_version": 1}}, model)
    with pytest.raises(PocketknifeError, match="(?s)cannot be used .*of_a_later_version"):
        PCAGPEmulator.load(tmp_path / "e")
    model.write_bytes(b"no pickle")
    with pytest.raises(PocketknifeError, match=f"cannot be read .*{expected}"):
        load_emulator(tmp_path / "e")
    (tmp_path / "e" / "metadata.json").rename(tmp_path / "metadata.json")
    with pytest.raises(PocketknifeError, match="saved with unknown versions"):
        PCAGPEmulator.load(tmp_path / "e")
    (tmp_path / "metadata.json").rename(tmp_path / "e" / "metadata.json")

    # Saved before the reference existed: loaded, with a warning if the versions differ.
    joblib.dump({key: value for key, value in payload.items() if key != "reference"}, model)
    with pytest.warns(PocketknifeWarning, match="predictions may differ"):
        load_emulator(tmp_path / "e")


def test_fit_is_reproducible(dataset):
    training = dataset.training_data()
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = PCAGPEmulator(settings, seed=11).fit(training).predict(dataset.design[:3])
        b = PCAGPEmulator(settings, seed=11).fit(training).predict(dataset.design[:3])
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.cov, b.cov)


def test_invalid_component_counts(dataset):
    training = dataset.training_data()
    small = training.subset(training.design_ids[:4])
    with pytest.raises(ConfigError, match="too large"):
        PCAGPEmulator(PCAGPSettings(pca_components=4), seed=0).fit(small)
    # The toy model's outputs span fewer than 9 directions: the 9th carries no variance.
    with pytest.raises(ConfigError, match="carries no variance"):
        PCAGPEmulator(PCAGPSettings(pca_components=9), seed=0).fit(training)


def test_metadata_records_scaling_and_semantics(fitted):
    emulator, train = fitted
    meta = emulator.metadata()
    assert meta["parameter_names"] == ["theta_1", "theta_2"]
    assert meta["training_design_ids"] == list(train.design_ids)
    assert meta["input_scaling"]["lower"] == train.design.min(axis=0).tolist()
    assert meta["truncation"]["method"] == "training_residual"
    assert "jitter" in meta and "not a training-noise model" in meta["jitter"]["meaning"]
    assert len(meta["gaussian_processes"]) == 3
    assert "Measurement noise is not included" in meta["uncertainty_semantics"]


# --------------------------------------------------------------------------- damaged files, failed factorizations


def test_a_damaged_metadata_file_is_explained(fitted, tmp_path):
    directory = fitted[0].save(tmp_path / "e")
    assert not list(directory.glob("*.partial"))
    text = (directory / "metadata.json").read_text()
    (directory / "metadata.json").write_text(text[: len(text) // 2])  # a copy that was cut
    with pytest.raises(PocketknifeError, match="metadata.json cannot be read"):
        load_emulator(directory)


def _training(X, Y):
    return TrainingData(design_ids=tuple(f"d{i}" for i in range(len(X))),
                        parameter_names=tuple(f"p{j}" for j in range(X.shape[1])),
                        observable_ids=tuple(f"o{j}" for j in range(Y.shape[1])), design=X, outputs=Y)


def test_a_failed_factorization_names_the_component_and_the_setting(monkeypatch):
    import bayesian_pocketknife.emulator as module

    X = np.random.default_rng(0).uniform(size=(12, 2))
    training = _training(X, np.column_stack([np.sin(3 * X[:, 0]), X[:, 1]]))

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("2-th leading minor of the array is not positive definite")

    monkeypatch.setattr(module, "AveragedGP", fail)
    settings = PCAGPSettings(pca_components=2, hyperparameters="averaged", averaging={"draws": 16, "steps": 300})
    with pytest.raises(PocketknifeError, match="principal component 1 failed .* emulator.settings.jitter"):
        PCAGPEmulator(settings, seed=1).fit(training)


def test_draws_of_a_nearly_linear_output():
    """The variance left by many exact runs of a linear output is smaller than the rounding error of its computation:
    the covariance is indefinite, and no jitter helped."""
    rng = np.random.default_rng(0)
    X = np.sort(rng.uniform(size=(150, 1)), axis=0)
    training = _training(X, np.column_stack([1 + 2 * X[:, 0], 3 - X[:, 0] + 1e-3 * X[:, 0] ** 2]))
    emulator = PCAGPEmulator(PCAGPSettings(pca_components=1, optimizer_restarts=0), seed=1).fit(training)
    points = np.linspace(0.01, 0.99, 300)[:, None]
    draws = emulator.sample_component_functions(points, 5, rng)
    expected = emulator._component_predictions(points)[0]
    assert np.abs(draws - expected).max() < 1e-2 * np.ptp(expected)

    A = rng.normal(size=(6, 3))
    root = _covariance_root(A @ A.T)
    np.testing.assert_allclose(root @ root.T, A @ A.T, atol=1e-6)
    indefinite = np.diag([1.0, 0.5, -0.2])
    root = _covariance_root(indefinite)
    np.testing.assert_allclose(root @ root.T, np.diag([1.0, 0.5, 0.0]), atol=1e-12)


@pytest.mark.parametrize("status, x, slope, converged", [
    (0, [0.5, 0.5], [0.3, 0.0], True),  # L-BFGS-B's own verdict stays
    (2, [0.5, 0.5], [2e-3, -4e-3], True),  # only rounding is left
    (2, [0.5, 0.5], [0.3, 0.0], False),
    (2, [0.0, 1.0], [7.0, -7.0], True),  # the slopes lead out of the bounds
    (2, [0.0, 1.0], [-7.0, 0.0], False),  # and this one back inside
    (2, [0.5, 0.5], [np.nan, 0.0], False),
    (1, [0.5, 0.5], [0.0, 0.0], False),  # out of iterations
])
def test_a_line_search_that_fails_at_the_optimum_has_converged(monkeypatch, status, x, slope, converged):
    """With the same data, some processors gave "no converged L-BFGS-B run reached the selected optimum"."""
    message = {0: "CONVERGENCE", 1: "STOP", 2: "ABNORMAL: "}[status]
    result = scipy.optimize.OptimizeResult(x=np.array(x), fun=-3.0, jac=np.array(slope), nit=5, status=status,
                                           success=status == 0, message=message)
    monkeypatch.setattr(scipy.optimize, "minimize", lambda *args, **kwargs: result)
    optimizer = RecordingLBFGSB()
    optimizer(None, np.array([0.2, 0.2]), np.array([[0.0, 1.0], [0.0, 1.0]]))
    assert optimizer.runs[0]["converged"] is converged and optimizer.runs[0]["message"] == message
