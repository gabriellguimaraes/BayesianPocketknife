"""output_scaling: measurement_sd (outputs divided by the measurement standard errors before PCA)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator, output_scale_for
from bayesian_pocketknife.errors import PocketknifeError
from bayesian_pocketknife.runner import run_analysis

from .conftest import EXAMPLE, edit_yaml
from .test_pipeline import _small_budget

STANDARD = PCAGPSettings(pca_components=3, optimizer_restarts=1)
MEASUREMENT = STANDARD.model_copy(update={"output_scaling": "measurement_sd"})


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(load_config(EXAMPLE / "config.yaml"))


def _fit(settings, training, output_scale=None, seed=7):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PCAGPEmulator(settings, seed=seed).fit(training, output_scale)


def test_output_scale_for(dataset):
    assert output_scale_for(STANDARD, dataset.measurement_cov) is None
    np.testing.assert_array_equal(output_scale_for(MEASUREMENT, dataset.measurement_cov),
                                  np.sqrt(np.diag(dataset.measurement_cov)))
    with pytest.raises(PocketknifeError, match="needs the measurement covariance"):
        output_scale_for(MEASUREMENT, None)


def test_scale_equal_to_spread_reproduces_standard(dataset):
    training = dataset.training_data()
    standard = _fit(STANDARD, training)
    spread = training.outputs.std(axis=0, ddof=0)
    custom = _fit(MEASUREMENT, training, spread)
    points = dataset.design[:6] + 0.01
    np.testing.assert_allclose(custom.predict(points).mean, standard.predict(points).mean, rtol=1e-10)
    np.testing.assert_allclose(custom.predict(points).cov, standard.predict(points).cov, rtol=1e-8, atol=1e-14)


def test_measurement_scaling_is_used_and_recorded(dataset):
    training = dataset.training_data()
    scale = output_scale_for(MEASUREMENT, dataset.measurement_cov)
    emulator = _fit(MEASUREMENT, training, scale)
    np.testing.assert_array_equal(emulator.output_scaling[1], scale)
    meta = emulator.metadata()["output_scaling"]
    assert meta["method"] == "measurement_sd" and "measured values are not used" in meta["note"]
    # A common factor in the scales changes nothing.
    rescaled = _fit(MEASUREMENT, training, 7.0 * scale)
    points = dataset.design[:6] + 0.01
    np.testing.assert_allclose(rescaled.predict(points).mean, emulator.predict(points).mean, rtol=1e-7)
    # Equal up to GP-optimizer round-off; entries near zero need an absolute tolerance on the
    # scale of the matrix (library versions differ in the last digits).
    cov = emulator.predict(points).cov
    np.testing.assert_allclose(rescaled.predict(points).cov, cov, rtol=1e-6, atol=1e-9 * np.abs(cov).max())


@pytest.mark.parametrize("settings, scale, message", [
    (MEASUREMENT, None, "requires the measurement standard errors"),
    (STANDARD, np.ones(9), "must not be ignored"),
    (MEASUREMENT, np.ones(8), "9 finite positive values"),
    (MEASUREMENT, np.r_[np.ones(8), 0.0], "9 finite positive values"),
    (MEASUREMENT, np.r_[np.ones(8), np.nan], "9 finite positive values"),
], ids=["missing", "given with standard", "wrong length", "zero", "nan"])
def test_invalid_output_scale(dataset, settings, scale, message):
    with pytest.raises(PocketknifeError, match=message):
        _fit(settings, dataset.training_data(), scale)


def test_emulator_does_not_depend_on_measured_values(example_dir):
    """Only the measurement errors enter the emulator: shifting the measured values changes nothing."""
    edit_yaml(example_dir / "config.yaml",
              lambda c: c["emulator"]["settings"].update(output_scaling="measurement_sd", optimizer_restarts=1))
    fitted = []
    for shift in (0.0, 0.3):
        table = pd.read_csv(example_dir / "measurements.csv", dtype={"observable_id": str})
        table["value"] += shift
        table.to_csv(example_dir / "measurements.csv", index=False, float_format="%.10g")
        data = load_dataset(load_config(example_dir / "config.yaml"))
        settings = load_config(example_dir / "config.yaml").emulator.settings
        fitted.append(_fit(settings, data.training_data(), output_scale_for(settings, data.measurement_cov)))
    points = np.array([[0.3, 1.1], [0.7, 0.4]])
    a, b = (e.predict(points) for e in fitted)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.cov, b.cov)


@pytest.mark.slow
def test_pipeline_with_measurement_scaling(example_dir, tmp_path, capsys):
    from bayesian_pocketknife.cli import main

    _small_budget(example_dir / "config.yaml", tmp_path / "results")
    edit_yaml(example_dir / "config.yaml", lambda c: c["emulator"]["settings"].update(output_scaling="measurement_sd"))
    assert main(["validate", str(example_dir / "config.yaml")]) == 0
    assert "output scaling before PCA: measurement_sd" in capsys.readouterr().out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(example_dir / "config.yaml")
    assert record.status == "completed"
    data = record.dataset
    for directory in ("emulator", "emulator_validation"):
        meta = json.loads((record.run_dir / directory / "metadata.json").read_text())["output_scaling"]
        assert meta["method"] == "measurement_sd"
        np.testing.assert_allclose(meta["scale"], np.sqrt(np.diag(data.measurement_cov)))
    assert "output scaling: `measurement_sd`" in (record.run_dir / "summary.md").read_text()
