from __future__ import annotations

import json
import random
import warnings

import numpy as np
import pytest

from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import TrainingData, load_dataset
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeError, PocketknifeWarning
from bayesian_pocketknife.runner import check_inputs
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

from .conftest import EXAMPLE, edit_yaml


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
    with pytest.raises(ConfigError, match="raise validation.cross_validation_folds or lower pca_components$"):
        check_cross_validation_feasible(5, 9, 2, 3, required=True)  # emulator_inflation: cross_validated needs it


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


def _dependent_outputs(seed, n=30, extra=True):
    """Runs of three observables, with their sum and mean (nothing new) if ``extra``."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    Y = np.column_stack([np.sin(3 * X[:, 0]), X[:, 1] ** 2, X[:, 0] * X[:, 1]])
    if extra:
        Y = np.column_stack([Y, Y.sum(axis=1), Y.mean(axis=1)])
    return TrainingData(tuple(f"d{i:02d}" for i in range(n)), ("a", "b"), tuple("uvwxy"[: Y.shape[1]]), X, Y)


def _holdout(training, k, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = validate_holdout(training, PCAGPSettings(pca_components=k, optimizer_restarts=0), 0.2, split_seed=1,
                                  fit_seed=2, **kwargs)
    return result, [str(w.message) for w in caught]


def test_nothing_truncated_is_no_truncation_error():
    """As many components as there are independent observables: the residuals are rounding errors."""
    for seed in range(8):
        result, messages = _holdout(_dependent_outputs(seed), 3)
        assert not any("truncation" in m for m in messages), seed
        assert result.metrics["truncation"]["energy_ratio"] is None and result.metrics["truncation"]["rank"] == 0
        assert result.emulator.metadata()["truncation"]["rank"] == 0
        assert result.by_observable["truncation_heldout_over_predicted"].isna().all()
    result, _ = _holdout(_dependent_outputs(0), 2)
    assert result.metrics["truncation"]["rank"] == 1 and result.metrics["truncation"]["energy_ratio"] > 0


def test_as_many_components_as_the_runs_allow_leave_no_estimate_of_the_truncation_error(dataset):
    training = dataset.training_data().subset(dataset.design_ids[:8])  # 6 of them to fit with
    result, messages = _holdout(training, 5)
    (message,) = [m for m in messages if "truncation" in m]
    assert "5 PCA components reproduce the 6 training runs exactly" in message and "Use fewer components" in message
    assert "times the training-residual estimate" not in message and "consider more components" not in message
    assert result.metrics["truncation"]["energy_ratio"] is None


def test_the_holdout_checks_the_measurement_covariance_before_the_fit(dataset, monkeypatch):
    import bayesian_pocketknife.validation as validation

    monkeypatch.setattr(validation, "make_emulator", lambda *args, **kwargs: pytest.fail("fitted"))
    training, m = dataset.training_data(), dataset.n_observable
    for cov, message in ((np.eye(m - 1), "covariance has shape"), (np.triu(np.ones((m, m))), "not symmetric"),
                         (np.ones((m, m)), "not positive definite")):
        with pytest.raises(InputError, match=message):
            _holdout(training, 2, measurement_cov=cov)


def test_the_overconfidence_check_does_not_depend_on_the_units():
    """Cross sections in cm2 beside yields: standard deviations 1e18 apart."""
    from bayesian_pocketknife.validation import _likelihood_chi2

    rng = np.random.default_rng(3)
    A, B, e = rng.normal(size=(12, 12)), rng.normal(size=(12, 4)), rng.normal(size=12)
    C, S = A @ A.T, B @ B.T
    units = np.where(np.arange(12) % 2, 1e-16, 1e2)
    expected, got = _likelihood_chi2(e, S, C), _likelihood_chi2(e * units, S * np.outer(units, units), C * np.outer(units, units))
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, rel=1e-9), key


# --------------------------------------------------------------------------- training subsets that vary everything


def _write_design(example_dir, toy, design, **validation):
    """The synthetic example on ``design``."""
    ids = [f"d{i}" for i in range(len(design))]
    (example_dir / "design.csv").write_text("design_id,theta_1,theta_2\n" + "".join(
        f"{i},{a!r},{b!r}\n" for i, (a, b) in zip(ids, np.asarray(design).tolist())))
    rows = [f"{i},{o},{v!r}" for i, values in zip(ids, toy.simulator(np.asarray(design)).tolist())
            for o, v in zip(toy.OBSERVABLE_IDS, values)]
    (example_dir / "simulations.csv").write_text("design_id,observable_id,value\n" + "\n".join(rows) + "\n")

    def change(config):
        config["emulator"]["settings"].update(pca_components=1, optimizer_restarts=0)
        config["inference"]["settings"].update(nwalkers=8, nsteps=200, discard=50)
        config["predictions"] = {"posterior_draws": 20}
        config["sensitivity"] = {"enabled": False}
        config["validation"].update(validation)

    edit_yaml(example_dir / "config.yaml", change)
    return example_dir / "config.yaml"


def _one_at_a_time(n=5):
    """theta_2 differs in a single run: without it the training runs do not vary theta_2."""
    return np.vstack([np.column_stack([np.linspace(0.1, 0.9, n), np.full(n, 1.0)]), [[0.5, 1.8]]])


def test_a_holdout_that_leaves_a_parameter_constant_is_refused_by_name(example_dir, toy):
    """It passed `bpk validate` and stopped `bpk run` in its second stage, without a word on the hold-out."""
    messages = {}
    for seed in range(12):
        config = _write_design(example_dir, toy, _one_at_a_time(), seed=seed, cross_validation_folds=None)
        try:
            _checked(config)
        except ConfigError as error:
            messages[seed] = str(error)
    assert 0 < len(messages) < 12  # one run of six is held out: about 1 seed in 6
    for message in messages.values():
        assert "the holdout (validation.fraction = 0.2) leaves runs" in message
        assert "parameter(s) constant over the training runs: ['theta_2']" in message and "validation.seed" in message


def _checked(config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return check_inputs(config).summary


def test_folds_that_leave_a_parameter_constant(example_dir, toy):
    """Every cross-validation holds that run out once: folds asked for are refused, the default ones are skipped."""
    seed = next(s for s in range(12) if "d5" not in holdout_split([f"d{i}" for i in range(6)], 0.2, s)[1])
    config = _write_design(example_dir, toy, _one_at_a_time(), seed=seed)
    summary = _checked(config)
    assert summary["cross_validation_folds"] is None and summary["cross_validation_skipped_as_infeasible"]
    config = _write_design(example_dir, toy, _one_at_a_time(), seed=seed, cross_validation_folds=3)
    with pytest.raises(ConfigError, match=r"fold . of validation.cross_validation_folds = 3 leaves runs .*theta_2"):
        _checked(config)


def test_an_observable_that_only_one_run_changes(example_dir, toy):
    config = _write_design(example_dir, toy, toy.design_points(10), cross_validation_folds=5)
    _checked(config)
    lines = (example_dir / "simulations.csv").read_text().splitlines()
    flat = [line if not line.split(",")[1] == "scalar_a" else line.rsplit(",", 1)[0] + (",2.0" if line.startswith("d3,") else ",0.1")
            for line in lines]
    (example_dir / "simulations.csv").write_text("\n".join(flat) + "\n")
    with pytest.raises(ConfigError, match=r"observable\(s\) constant over the training runs: \['scalar_a'\]"):
        _checked(config)


def test_a_closure_fold_that_leaves_a_parameter_constant(example_dir, toy):
    from bayesian_pocketknife.closure import closure_preflight

    config = load_config(_write_design(example_dir, toy, _one_at_a_time(9), cross_validation_folds=None))
    config = config.model_copy(update={"closure": config.closure.model_copy(update={"folds": 3, "mocks": 9})})
    with pytest.raises(ConfigError, match=r"fold . of closure.folds = 3 leaves runs .*theta_2.*run.seed"):
        closure_preflight(config, load_dataset(config), None)


def test_a_comparison_says_which_fold_it_cannot_fit(example_dir, toy):
    from bayesian_pocketknife.comparison import run_comparison

    config = _write_design(example_dir, toy, _one_at_a_time(9), cross_validation_folds=3)
    edit_yaml(config, lambda c: c.update(comparison={"emulators": [{"name": "best fit"}]}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(PocketknifeError, match=r"best fit: fold . of .*folds = 3 leaves runs .*theta_2"):
            run_comparison(config)  # its only emulator


@pytest.mark.parametrize("command", ["run", "sensitivity", "compare-emulators"])
def test_the_archived_configuration_runs_whichever_command_wrote_it(example_dir, toy, command):
    """With 4 runs the default 5 folds are skipped; the archive of a command that does not cross-validate said 5,
    which `bpk run` then refused."""
    from bayesian_pocketknife.cli import main

    config = _write_design(example_dir, toy, [[0.1, 0.5], [0.9, 1.0], [0.4, 1.9], [0.6, 0.2]])
    edit_yaml(config, lambda c: c["run"].update(output_root=str(example_dir / "results")))
    main([command, str(config)])
    (archived,) = (example_dir / "results").glob("*/*/config/resolved.yaml")
    assert load_config(archived).validation.cross_validation_folds is None
    assert _checked(archived)["cross_validation_folds"] is None
