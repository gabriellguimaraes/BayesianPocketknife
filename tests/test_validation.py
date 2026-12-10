from __future__ import annotations

import json
import random
import warnings

import numpy as np
import pytest

from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.errors import ConfigError, PocketknifeWarning
from bayesian_pocketknife.validation import (
    design_coverage,
    holdout_size,
    holdout_split,
    posterior_coverage,
    validate_holdout,
)

from .conftest import EXAMPLE


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(load_config(EXAMPLE / "config.yaml"))


def test_split_is_reproducible_and_order_invariant():
    ids = [f"d{i:03d}" for i in range(50)]
    shuffled = ids[:]
    random.Random(1).shuffle(shuffled)
    train, test = holdout_split(ids, 0.2, seed=5)
    assert (train, test) == holdout_split(shuffled, 0.2, seed=5)
    assert len(test) == 10 and len(train) == 40
    assert set(train).isdisjoint(test) and set(train) | set(test) == set(ids)
    assert holdout_split(ids, 0.2, seed=6) != (train, test)


def test_holdout_size_rounds_half_up():
    assert holdout_size(5, 0.5) == 3
    assert holdout_size(50, 0.2) == 10
    assert holdout_size(10, 0.04) == 0


def test_infeasible_split_is_rejected():
    with pytest.raises(ConfigError, match="held-out points"):
        holdout_split([f"d{i}" for i in range(10)], 0.04, seed=0)


def test_holdout_validation_on_example(dataset, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = validate_holdout(
            dataset.training_data(), PCAGPSettings(pca_components=3, optimizer_restarts=1), 0.2,
            split_seed=24680, fit_seed=1, measurement_cov=dataset.measurement_cov,
        )
    # Held-out points never enter the fit.
    assert set(result.emulator.metadata()["training_design_ids"]).isdisjoint(result.test.design_ids)
    metrics = result.metrics
    assert metrics["n_test"] == 10 and metrics["n_train"] == 40
    # Total predictive uncertainty is roughly calibrated on this smooth toy model.
    assert 0.5 < metrics["marginal"]["rms_z"] < 2.0
    # The training-residual truncation estimate is adequate on held-out data.
    assert 0.3 < metrics["truncation"]["energy_ratio"] < 3.0
    result.save(tmp_path / "validation")
    for name in ["split.csv", "predictions.csv", "predictions.npz", "metrics.json",
                 "metrics_by_observable.csv", "metrics_by_point.csv"]:
        assert (tmp_path / "validation" / name).is_file(), name
    saved = json.loads((tmp_path / "validation" / "metrics.json").read_text())
    assert saved["retained_components"]["dof"] == 30
    table = result.predictions_table()
    assert len(table) == 10 * 9
    np.testing.assert_allclose(table["z"], (table["simulated"] - table["predicted_mean"]) / table["predicted_sd"])


def test_design_coverage_flags_uncovered_prior(dataset):
    report = design_coverage(dataset, np.random.default_rng(0), n_samples=5000)
    assert report["warnings"] == []
    # Pretend the prior of theta_1 extends to [0, 3]: two thirds of it are uncovered.
    import dataclasses

    wide = dataclasses.replace(
        dataset, parameters=(dataclasses.replace(dataset.parameters[0], upper=3.0), dataset.parameters[1])
    )
    with pytest.warns(PocketknifeWarning) as caught:
        report = design_coverage(wide, np.random.default_rng(0), n_samples=5000)
    messages = [str(w.message) for w in caught]
    assert any("outside the design range" in m for m in messages)
    assert any("farther than" in m for m in messages)
    assert report["per_parameter"]["theta_1"]["prior_fraction_above_design"] > 0.6


def test_posterior_coverage_detects_extrapolation(dataset):
    bounds = (dataset.design.min(axis=0), dataset.design.max(axis=0))
    inside = np.tile([[0.4, 1.0]], (100, 1))
    assert posterior_coverage(inside, dataset, bounds)["fraction_outside_training_bounds"] == 0.0
    outside = np.tile([[0.999, 1.0]], (100, 1))
    with pytest.warns(PocketknifeWarning, match="outside the emulator training bounds"):
        result = posterior_coverage(outside, dataset, bounds)
    assert result["fraction_outside_training_bounds"] == 1.0
