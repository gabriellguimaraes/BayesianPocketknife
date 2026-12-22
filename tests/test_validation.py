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
    THRESHOLDS,
    UNINFLATED_CHI2,
    check_cross_validation_feasible,
    cross_validate,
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
        dataset, parameters=(dataclasses.replace(dataset.parameters[0], upper=3.0, prior=None), dataset.parameters[1])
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


# ----------------------------------------------------------------------------- cross-validation


def _cv(dataset, **kwargs):
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1)
    args = dict(folds=5, split_seed=3, fit_seed=4, measurement_cov=dataset.measurement_cov)
    args.update(kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics, table = cross_validate(dataset.training_data(), settings, **args)
    return metrics, table, [str(w.message) for w in caught if issubclass(w.category, PocketknifeWarning)]


def test_cross_validation_of_a_calibrated_emulator(dataset):
    metrics, table, caught = _cv(dataset)
    assert sorted(table["design_id"]) == sorted(dataset.design_ids)
    assert sorted(table["fold"].value_counts()) == [10] * 5
    assert metrics["likelihood_chi2_per_observable"] == pytest.approx(table["likelihood_chi2_per_observable"].mean())
    assert abs(metrics["likelihood_chi2_per_observable"] - 1) < THRESHOLDS["cv_likelihood_chi2_excess_max"]
    assert "warning" not in metrics and not caught
    again, table_again, _ = _cv(dataset)
    assert again == metrics


def test_cross_validation_recomputed_for_one_point(dataset):
    """Each point is predicted by an emulator fitted without its fold; chi2 = (tr(A C) + e^T A e) / m."""
    from bayesian_pocketknife.emulator import PCAGPEmulator

    metrics, table, _ = _cv(dataset)
    row = table.iloc[7]
    training = dataset.training_data()
    others = table.loc[table["fold"] != row["fold"], "design_id"].tolist()
    assert row["design_id"] not in others
    seed = np.random.SeedSequence(4).generate_state(5)[row["fold"]]
    emulator = PCAGPEmulator(PCAGPSettings(pca_components=3, optimizer_restarts=1), seed=int(seed))
    emulator.fit(training.subset(others))
    i = list(training.design_ids).index(row["design_id"])
    prediction = emulator.predict(training.design[i:i + 1])
    C = np.asarray(dataset.measurement_cov)
    A = np.linalg.inv(C + prediction.cov[0])
    e = training.outputs[i] - prediction.mean[0]
    expected = (np.trace(A @ C) + e @ A @ e) / dataset.n_observable
    assert row["likelihood_chi2_per_observable"] == pytest.approx(expected, rel=1e-8)


def test_the_overconfidence_check_uses_the_inflation_the_likelihood_applies(dataset):
    """Few design points: the emulator error exceeds its covariance.  Inflating the covariance in the likelihood
    lowers chi2/m, recomputed here with S = factor x the emulator covariance, and ends the warning."""
    from bayesian_pocketknife.emulator import PCAGPEmulator

    training = dataset.training_data().subset(list(dataset.design_ids)[:12])
    settings = PCAGPSettings(pca_components=3, optimizer_restarts=1)
    C = np.asarray(dataset.measurement_cov)

    def run(inflation):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metrics, table = cross_validate(training, settings, folds=4, split_seed=3, fit_seed=4,
                                            measurement_cov=C, inflation=inflation)
        return metrics, table, [str(w.message) for w in caught if "than the likelihood assumes" in str(w.message)]

    plain, plain_table, plain_caught = run("none")
    assert len(plain_caught) == 1 and "warning" in plain and "multiplied" not in plain["warning"]
    assert "without_inflation" not in plain and UNINFLATED_CHI2 not in plain_table

    weak, _, weak_caught = run(1.05)  # not enough: still flagged, saying what was applied
    assert len(weak_caught) == 1 and "multiplied by 1.05" in weak["warning"]

    factor = 50.0
    metrics, table, caught = run(factor)
    key = "likelihood_chi2_per_observable"
    assert not caught and "warning" not in metrics
    assert metrics[key] < weak[key] < plain[key]
    assert metrics["without_inflation"] == {key: pytest.approx(plain[key]), "excess_z": pytest.approx(plain["excess_z"])}
    np.testing.assert_allclose(table[UNINFLATED_CHI2], plain_table[key])
    assert metrics[key] == pytest.approx(table[key].mean())

    row = table.iloc[7]
    emulator = PCAGPEmulator(settings, seed=int(np.random.SeedSequence(4).generate_state(4)[row["fold"]]))
    emulator.fit(training.subset(table.loc[table["fold"] != row["fold"], "design_id"].tolist()))
    i = list(training.design_ids).index(row["design_id"])
    prediction = emulator.predict(training.design[i:i + 1])
    A = np.linalg.inv(C + factor * prediction.cov[0])
    e = training.outputs[i] - prediction.mean[0]
    assert row[key] == pytest.approx((np.trace(A @ C) + e @ A @ e) / dataset.n_observable, rel=1e-8)


def test_ignored_emulator_error_is_flagged(dataset):
    """Tiny measurement errors and no emulator uncertainty in the likelihood: emulator error dominates."""
    cov = np.asarray(dataset.measurement_cov) * 1e-4
    metrics, _, caught = _cv(dataset, measurement_cov=cov, emulator_uncertainty=False)
    assert metrics["likelihood_chi2_per_observable"] > 10
    assert metrics["excess_z"] is None  # deterministic data and no emulator covariance: nothing is assumed
    assert len(caught) == 1 and "larger than the likelihood assumes" in caught[0]
    assert "include the emulator uncertainty" in caught[0]


def test_too_few_points_to_cross_validate():
    check_cross_validation_feasible(50, 9, None, 3)
    with pytest.raises(ConfigError, match="cross_validation_folds = 60 exceeds the 50 design points"):
        check_cross_validation_feasible(50, 9, 60, 3)
    with pytest.raises(ConfigError, match="raise validation.cross_validation_folds or set it to null"):
        check_cross_validation_feasible(5, 9, 2, 3)


def test_commands_that_do_not_cross_validate_archive_the_configured_folds(tmp_path):
    from bayesian_pocketknife.runner import RunRecord, _archive_inputs, preflight

    config = load_config(EXAMPLE / "config.yaml")
    dataset = load_dataset(config)
    summary = preflight(config, dataset, cross_validation=False)
    assert summary["cross_validation_folds"] is None and not summary["cross_validation_skipped_as_infeasible"]
    _archive_inputs(RunRecord(run_dir=tmp_path, config=config, dataset=dataset, seeds={}, preflight=summary,
                              started=""))
    assert load_config(tmp_path / "config" / "resolved.yaml").validation.cross_validation_folds == 5


def test_default_cross_validation_is_skipped_when_infeasible(tmp_path):
    """10 points, holdout 1: 9 training points allow 8 components; 5 folds leave 8 points (7 components)."""
    import shutil

    import pandas as pd

    from bayesian_pocketknife.runner import preflight

    from .conftest import edit_yaml

    work = tmp_path / "example"
    shutil.copytree(EXAMPLE, work, ignore=shutil.ignore_patterns("results"))
    design = pd.read_csv(work / "design.csv", dtype={"design_id": str}).head(10)
    design.to_csv(work / "design.csv", index=False)
    sims = pd.read_csv(work / "simulations.csv", dtype={"design_id": str, "observable_id": str})
    sims[sims["design_id"].isin(design["design_id"])].to_csv(work / "simulations.csv", index=False)
    edit_yaml(work / "config.yaml", lambda c: (c["validation"].update(fraction=0.1),
                                               c["emulator"]["settings"].update(pca_components=8)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = load_config(work / "config.yaml")
        summary = preflight(config, load_dataset(config))
    assert summary["cross_validation_folds"] is None
    assert any("cross-validation check skipped" in str(w.message) for w in caught)
    # resolved.yaml records the effective value, so rerunning it skips the check again instead of failing
    from bayesian_pocketknife.runner import RunRecord, _archive_inputs

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _archive_inputs(RunRecord(run_dir=run_dir, config=config, dataset=load_dataset(config), seeds={},
                              preflight=summary, started=""))
    resolved = load_config(run_dir / "config" / "resolved.yaml")
    assert resolved.validation.cross_validation_folds is None
    assert preflight(resolved, load_dataset(resolved))["cross_validation_folds"] is None
    edit_yaml(work / "config.yaml", lambda c: c["validation"].update(cross_validation_folds=5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = load_config(work / "config.yaml")
        with pytest.raises(ConfigError, match="for cross-validation"):
            preflight(config, load_dataset(config))
