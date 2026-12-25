"""Training noise estimated from replicates (banks or bootstrap replicates):
``inputs.simulation_replicates`` with ``training_noise: design_correlated_standard_errors``."""

from __future__ import annotations

import importlib.util
import json
import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from bayesian_pocketknife.closure import BankHoldout, mock_problem, resolve_held_out_banks, run_closure
from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import (
    MIN_REPLICATES,
    TrainingData,
    _replicate_noise,
    load_dataset,
    load_simulation_replicates,
    read_saved_table,
)
from bayesian_pocketknife.emulator import PCAGPEmulator
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeWarning
from bayesian_pocketknife.runner import run_analysis

from .conftest import ROOT, edit_yaml

CRN = ROOT / "examples" / "synthetic_crn"
SHARED = "design_correlated_standard_errors"


@pytest.fixture(scope="module")
def crn():
    spec = importlib.util.spec_from_file_location("crn_generate_replicates", CRN / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def rep_dir(crn, tmp_path: Path) -> Path:
    """The CRN example as 120 banks."""
    out = tmp_path / "replicates"
    crn.write_example(out, replicates=120)
    return out


def _read(path):
    with h5py.File(path, "r") as handle:
        return ([v.decode() for v in handle["design_id"][()]], [v.decode() for v in handle["observable_id"][()]],
                handle["replicates"][()], dict(handle.attrs))


def _write(path, designs, observables, replicates, kind="banks", **attrs):
    with h5py.File(path, "w") as handle:
        handle.create_dataset("design_id", data=np.array(designs, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("observable_id", data=np.array(observables, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("replicates", data=replicates)
        if kind is not None:
            handle.attrs["kind"] = kind
        for key, value in attrs.items():
            handle.attrs[key] = value


def _fit(training, seed=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        settings = PCAGPSettings(pca_components=3, optimizer_restarts=1, training_noise=SHARED)
        return PCAGPEmulator(settings, seed=seed).fit(training)


# --------------------------------------------------------------------------- loading


@pytest.mark.parametrize("kind, scale", [("banks", lambda R: np.sqrt(R * (R - 1))), ("bootstrap", lambda R: np.sqrt(R - 1))])
def test_standard_errors_and_factor_from_replicates(rep_dir, kind, scale):
    path = rep_dir / "simulation_replicates.h5"
    designs, observables, cube, _ = _read(path)
    _write(path, designs, observables, cube, kind=kind)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PocketknifeWarning)  # 3 replicates per point: no warning
        dataset = load_dataset(load_config(rep_dir / "config.yaml"))
    R = cube.shape[2]
    deviations = cube - cube.mean(axis=2, keepdims=True)
    np.testing.assert_allclose(dataset.simulation_noise_factor, deviations / scale(R))
    np.testing.assert_allclose(dataset.simulation_se, np.linalg.norm(deviations, axis=2) / scale(R))
    np.testing.assert_allclose(dataset.simulations, cube.mean(axis=2), rtol=1e-13)
    assert dataset.simulation_replicates.kind == kind
    np.testing.assert_array_equal(dataset.simulation_replicates.replicates, cube)
    info = dataset.simulation_corr_info
    assert info["source"] == "replicates" and info["kind"] == kind and info["n_replicates"] == R
    assert info["recommended_minimum_replicates"] == MIN_REPLICATES
    assert 0.5 < info["mean_between_design_point_correlation"]["median"] < 1


def test_replicates_are_equivalent_to_the_factor_they_imply(rep_dir, tmp_path):
    """The same emulator as a factor file and standard_error column built by hand from the banks."""
    dataset = load_dataset(load_config(rep_dir / "config.yaml"))
    by_hand = tmp_path / "by_hand"
    by_hand.mkdir()
    for name in ("parameters.yaml", "design.csv", "observables.csv", "measurements.csv", "truth.yaml"):
        (by_hand / name).write_bytes((rep_dir / name).read_bytes())
    table = pd.read_csv(rep_dir / "simulations.csv", dtype={"design_id": str, "observable_id": str})
    rows = {d: i for i, d in enumerate(dataset.design_ids)}
    cols = {o: j for j, o in enumerate(dataset.observable_ids)}
    table["standard_error"] = [repr(float(dataset.simulation_se[rows[d], cols[o]]))
                               for d, o in zip(table["design_id"], table["observable_id"])]
    table.to_csv(by_hand / "simulations.csv", index=False)
    with h5py.File(by_hand / "simulation_correlation.h5", "w") as handle:
        handle.create_dataset("design_id", data=np.array(dataset.design_ids, dtype=object), dtype=h5py.string_dtype())
        handle.create_dataset("observable_id", data=np.array(dataset.observable_ids, dtype=object),
                              dtype=h5py.string_dtype())
        handle.create_dataset("factor", data=dataset.simulation_noise_factor)
    (by_hand / "config.yaml").write_bytes((CRN / "config.yaml").read_bytes())
    other = load_dataset(load_config(by_hand / "config.yaml"))
    np.testing.assert_allclose(other.simulation_noise_factor, dataset.simulation_noise_factor, rtol=1e-12)
    points = np.array([[0.2, 0.4], [0.6, 1.5]])
    a, b = _fit(dataset.training_data()).predict(points), _fit(other.training_data()).predict(points)
    np.testing.assert_allclose(b.mean, a.mean, rtol=1e-6)
    np.testing.assert_allclose(b.cov, a.cov, rtol=1e-5, atol=1e-7 * np.abs(a.cov).max())


def test_file_order_and_replicate_order_do_not_matter(rep_dir):
    path = rep_dir / "simulation_replicates.h5"
    reference = load_dataset(load_config(rep_dir / "config.yaml"))
    designs, observables, cube, _ = _read(path)
    rng = np.random.default_rng(4)
    d, o, r = (rng.permutation(k) for k in cube.shape)
    _write(path, [designs[i] for i in d], [observables[j] for j in o], cube[d][:, o][:, :, r])
    shuffled = load_dataset(load_config(rep_dir / "config.yaml"))
    np.testing.assert_allclose(shuffled.simulation_se, reference.simulation_se, rtol=1e-12)
    np.testing.assert_allclose(shuffled.simulation_noise_factor, reference.simulation_noise_factor[:, :, r], rtol=1e-12,
                               atol=1e-15)


def _no_kind(d, o, c):
    return (d, o, c), {"kind": None}


def _bad_kind(d, o, c):
    return (d, o, c), {"kind": "jackknife"}


def _extra_attribute(d, o, c):
    return (d, o, c), {"seed": 3}


def _one_replicate(d, o, c):
    return (d, o, c[:, :, :1]), {}


def _nan(d, o, c):
    c = c.copy()
    c[1, 2, 3] = np.nan
    return (d, o, c), {}


def _missing_design(d, o, c):
    return (d[1:], o, c[1:]), {}


@pytest.mark.parametrize(
    "mutate, message",
    [
        (_no_kind, "attribute 'kind' must be one of.*missing"),
        (_bad_kind, "got 'jackknife'"),
        (_extra_attribute, "unsupported root attribute"),
        (_one_replicate, "at least 2 replicates"),
        (_nan, "non-finite replicates"),
        (_missing_design, "every design_id is required"),
    ],
)
def test_invalid_replicate_files_are_rejected(rep_dir, mutate, message):
    path = rep_dir / "simulation_replicates.h5"
    designs, observables, cube, _ = _read(path)
    arrays, attrs = mutate(designs, observables, cube)
    _write(path, *arrays, **{"kind": "banks", **attrs})
    with pytest.raises(InputError, match=message):
        load_dataset(load_config(rep_dir / "config.yaml"))


def test_standard_errors_must_not_be_given_twice(rep_dir):
    table = pd.read_csv(rep_dir / "simulations.csv", dtype=str)
    table["standard_error"] = "0.1"
    table.to_csv(rep_dir / "simulations.csv", index=False)
    with pytest.raises(InputError, match="estimated from the replicates, so remove the 'standard_error' column"):
        load_dataset(load_config(rep_dir / "config.yaml"))


def test_configuration_rules(rep_dir):
    def both(config):
        config["inputs"]["simulation_correlation"] = "simulation_correlation.h5"

    def independent(config):
        config["emulator"]["settings"]["training_noise"] = "independent_standard_errors"

    def neither(config):
        del config["inputs"]["simulation_replicates"]

    for change, message in ((both, "not both"), (independent, "replicates are supported for"),
                            (neither, r"simulation_correlation is not given.*simulation_replicates")):
        path = rep_dir / f"{change.__name__}.yaml"
        path.write_bytes((rep_dir / "config.yaml").read_bytes())
        edit_yaml(path, change)
        with pytest.raises(ConfigError, match=message):
            load_config(path)


def test_too_few_replicates_and_mismatched_values_warn(crn, tmp_path):
    out = tmp_path / "few"
    crn.write_example(out, replicates=10)
    with pytest.warns(PocketknifeWarning, match="10 replicates. The noise factor is estimated from 9 deviations.*at least 20"):
        load_dataset(load_config(out / "config.yaml"))
    table = pd.read_csv(out / "simulations.csv", dtype=str)
    table.loc[5, "value"] = "100.0"
    table.to_csv(out / "simulations.csv", index=False)
    with pytest.warns(PocketknifeWarning) as caught:
        dataset = load_dataset(load_config(out / "config.yaml"))
    messages = [str(w.message) for w in caught]
    assert any("1 of 360 simulated values lie more than 4 standard errors" in m for m in messages)
    assert any("from 9 deviations, too few" in m for m in messages)
    assert dataset.simulation_corr_info["value_vs_replicate_mean"]["n_beyond"] == 1


def test_the_banks_variant_sets_its_own_noise_treatment(tmp_path):
    """The example's configuration may have been edited as its README suggests (independent noise)."""
    here = tmp_path / "edited"
    shutil.copytree(CRN, here, ignore=shutil.ignore_patterns("results", "__pycache__"))

    def independent(config):
        del config["inputs"]["simulation_correlation"]
        config["emulator"]["settings"]["training_noise"] = "independent_standard_errors"

    edit_yaml(here / "config.yaml", independent)
    spec = importlib.util.spec_from_file_location("crn_generate_edited", here / "generate.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    generator.write_example(tmp_path / "banks", replicates=24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = load_config(tmp_path / "banks" / "config.yaml")
        assert load_dataset(config).simulation_noise_factor.shape[2] == 24
    assert config.emulator.settings.training_noise == "design_correlated_standard_errors"


@pytest.mark.parametrize("replicates", [24, 32])
def test_identical_replicates_have_no_noise(crn, tmp_path, replicates):
    """A deterministic simulator's banks: the mean of 24 equal numbers is off by rounding, which passed for a
    standard error of 1e-17 and values "more than 4 standard errors" from their mean."""
    out = tmp_path / "same"
    crn.write_example(out, replicates=replicates)
    designs, observables, _, _ = _read(out / "simulation_replicates.h5")
    table = read_saved_table(out / "simulations.csv")
    values = table.set_index(["design_id", "observable_id"])["value"]
    same = np.array([[np.full(replicates, values[d, o]) for o in observables] for d in designs])
    _write(out / "simulation_replicates.h5", designs, observables, same)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dataset = load_dataset(load_config(out / "config.yaml"))
    assert not any("standard errors from the mean" in str(w.message) for w in caught)
    assert np.all(dataset.simulation_se == 0) and np.all(dataset.simulation_noise_factor == 0)


def test_run_from_replicates(rep_dir, tmp_path):
    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}
        config["sensitivity"] = {"samples": 256, "constraint_points": 20}

    edit_yaml(rep_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(rep_dir / "config.yaml")
    assert record.status == "completed"
    assert (record.run_dir / "inputs" / "simulation_replicates.h5").is_file()
    assert "estimated from 120 banks" in (record.run_dir / "summary.md").read_text()


# --------------------------------------------------------------------------- calibration


@pytest.mark.slow
def test_twenty_banks_suffice(crn, tmp_path):
    """Monte Carlo over bank realizations: the latent emulator is calibrated against the true simulator with
    20 banks for 40 design points, and its covariance overconfident with 10 (the treatment before
    0.9 needed 3 banks per design point)."""
    design = crn.design_points()
    n = len(design)
    test = crn.design_points(30, seed=5)
    truth = crn.simulator(test)
    ids = [f"d{i:03d}" for i in range(n)]
    observables = list(crn.OBSERVABLE_IDS)
    rms, chi2 = {}, {}
    for R in (10, MIN_REPLICATES):
        z, full = [], []
        for rep in range(8):
            banks = crn.simulate_replicates(design, R, seed=1000 + rep)
            path = tmp_path / f"r{R}_{rep}.h5"
            _write(path, ids, observables, banks)
            values = banks.mean(axis=2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimate = load_simulation_replicates(path, observables, ids, values)
            training = TrainingData(design_ids=tuple(ids), parameter_names=("theta_1", "theta_2"),
                                    observable_ids=tuple(observables), design=design, outputs=values,
                                    output_se=estimate.standard_error, output_noise_factor=estimate.noise_factor)
            prediction = _fit(training, seed=rep).predict(test)
            error = truth - prediction.mean
            z.append(error / prediction.sd)
            full.append(np.mean([e @ np.linalg.solve(c, e) for e, c in zip(error, prediction.cov)]) / len(observables))
        rms[R], chi2[R] = float(np.sqrt(np.mean(np.square(z)))), float(np.mean(full))
    # Measured: 20 banks rms z 1.03, full chi2/m 1.01; 10 banks 1.05 and 1.89.
    assert rms[MIN_REPLICATES] < 1.15
    assert chi2[MIN_REPLICATES] < 1.3
    assert chi2[10] > chi2[MIN_REPLICATES] + 0.3


# --------------------------------------------------------------------------- closure from held-out banks


def test_bank_groups_are_disjoint_and_seeded():
    plan = BankHoldout.plan(20, 3, seed=7)
    assert len(plan.groups) == 6 and all(len(g) == 3 for g in plan.groups)
    flat = [b for g in plan.groups for b in g]
    assert len(set(flat)) == len(flat) and set(flat) <= set(range(20))
    assert plan == BankHoldout.plan(20, 3, seed=7) and plan != BankHoldout.plan(20, 3, seed=8)


def test_leave_group_out_training_data_and_targets(rep_dir):
    """Noise from the banks: the emulator sees the mean of the other banks and their own noise estimate;
    the mock's data are the held-out banks' mean, with a covariance estimated without them."""
    dataset = load_dataset(load_config(rep_dir / "config.yaml"))
    banks = dataset.bank_values.replicates
    B = banks.shape[2]
    plan = BankHoldout.plan(B, 4, seed=1)
    held = list(plan.groups[2])
    rest = [b for b in range(B) if b not in held]
    ids = list(dataset.design_ids[5:])
    training = plan.training(dataset, 2, ids)
    np.testing.assert_allclose(training.outputs, banks[5:][:, :, rest].mean(axis=2), rtol=1e-12)
    deviations = banks[5:][:, :, rest] - banks[5:][:, :, rest].mean(axis=2, keepdims=True)
    np.testing.assert_allclose(training.output_noise_factor, deviations / np.sqrt(len(rest) * (len(rest) - 1)),
                               rtol=1e-10, atol=1e-15)
    # In the memory order that a worker process receives: in another one the sums round differently.
    assert plan.noise_factor(dataset, 2).flags.c_contiguous
    value, cov = plan.target(dataset, 2, 3)
    np.testing.assert_allclose(value, banks[3][:, held].mean(axis=1), rtol=1e-12)
    single_bank = np.cov(banks[3][:, rest])  # covariance of one bank, from the other banks only
    np.testing.assert_allclose(cov, single_bank / len(held), rtol=1e-10)


def test_leave_group_out_with_a_supplied_factor(rep_dir):
    """Noise from a factor (or bootstrap): it is rescaled for the B - g remaining banks, and the mock's
    data have B / g times the analysis's noise covariance."""
    dataset = load_dataset(load_config(rep_dir / "config.yaml"))
    banks = dataset.bank_values
    from dataclasses import replace

    supplied = replace(dataset, simulation_replicates=None, simulation_banks=banks)
    assert not supplied.noise_from_banks and supplied.bank_values is banks
    B, g = banks.replicates.shape[2], 10
    plan = BankHoldout.plan(B, g, seed=1)
    training = plan.training(supplied, 0, list(dataset.design_ids))
    np.testing.assert_allclose(training.output_noise_factor, dataset.simulation_noise_factor * np.sqrt(B / (B - g)))
    _, cov = plan.target(supplied, 0, 7)
    F = dataset.simulation_noise_factor[7]
    np.testing.assert_allclose(cov, B / g * F @ F.T, rtol=1e-12)


def test_leave_group_out_with_independent_runs(rep_dir):
    """The same scaling of the runs' own noise covariances, when the supplied factor has no column in common to two
    runs (the dataset then holds a correlation matrix per run)."""
    from dataclasses import replace

    dataset = load_dataset(load_config(rep_dir / "config.yaml"))
    n, m = dataset.simulations.shape
    corr = np.broadcast_to(np.full((m, m), 0.3) + 0.7 * np.eye(m), (n, m, m))
    independent = replace(dataset, simulation_replicates=None, simulation_banks=dataset.bank_values,
                          simulation_noise_factor=None, simulation_corr=corr)
    banks = dataset.bank_values.replicates
    B, g = banks.shape[2], 10
    plan = BankHoldout.plan(B, g, seed=1)
    training = plan.training(independent, 0, list(dataset.design_ids))
    held = list(plan.groups[0])
    np.testing.assert_allclose(training.outputs, np.delete(banks, held, axis=2).mean(axis=2), rtol=1e-10)
    np.testing.assert_allclose(training.output_se, dataset.simulation_se * np.sqrt(B / (B - g)))
    assert training.output_noise_factor is None and training.output_corr is not None
    value, cov = plan.target(independent, 0, 7)
    np.testing.assert_allclose(value, banks[7][:, held].mean(axis=1))
    se = dataset.simulation_se[7]
    np.testing.assert_allclose(cov, B / g * corr[7] * np.outer(se, se), rtol=1e-12)


def test_mocks_from_held_out_banks_use_the_latent_emulator(rep_dir):
    dataset = load_dataset(load_config(rep_dir / "config.yaml"))
    emulator = _fit(dataset.training_data())
    value, noise = np.full(dataset.n_observable, 2.0), np.eye(dataset.n_observable) * 0.3
    problem, truth = mock_problem(dataset, emulator, 4, np.random.default_rng(0), target=(value, noise))
    assert problem.emulator is emulator
    np.testing.assert_allclose(problem.measurement_cov, dataset.measurement_cov + noise)
    np.testing.assert_allclose(truth, dataset.design[4])
    expected = value + np.linalg.cholesky(dataset.measurement_cov) @ np.random.default_rng(0).standard_normal(
        dataset.n_observable)
    np.testing.assert_allclose(problem.data, expected)


def test_held_out_bank_settings(rep_dir, tmp_path):
    def set_banks(value):
        def change(config):
            config["closure"]["held_out_banks"] = value
        return change

    config = load_config(rep_dir / "config.yaml")
    dataset = load_dataset(config)
    # Automatic: r = median simulation variance / measurement variance; round(1 / r) groups, at least 5.
    r = np.median(dataset.simulation_se**2 / np.diag(dataset.measurement_cov))
    groups = max(5, round(1 / r))
    assert resolve_held_out_banks(config, dataset) == 120 // groups
    edit_yaml(rep_dir / "config.yaml", set_banks(119))
    with pytest.raises(ConfigError, match="leaves 1 of 120 banks.*at least 2"):
        resolve_held_out_banks(load_config(rep_dir / "config.yaml"), dataset)
    edit_yaml(rep_dir / "config.yaml", set_banks(0))
    assert resolve_held_out_banks(load_config(rep_dir / "config.yaml"), dataset) == 0
    crn_config = load_config(CRN / "config.yaml")
    assert resolve_held_out_banks(crn_config, load_dataset(crn_config)) == 0  # no banks
    edit_yaml(rep_dir / "config.yaml", set_banks(2))
    from dataclasses import replace

    with pytest.raises(ConfigError, match="needs per-bank values"):
        resolve_held_out_banks(load_config(rep_dir / "config.yaml"), replace(dataset, simulation_replicates=None))


def test_bank_input_rules(rep_dir, tmp_path):
    path = rep_dir / "config.yaml"
    edit_yaml(path, lambda c: c["inputs"].update(simulation_banks="simulation_replicates.h5"))
    with pytest.raises(InputError, match="already holds banks"):
        load_dataset(load_config(path))
    designs, observables, cube, _ = _read(rep_dir / "simulation_replicates.h5")
    _write(rep_dir / "bootstrap.h5", designs, observables, cube, kind="bootstrap")
    edit_yaml(path, lambda c: c["inputs"].update(simulation_replicates="bootstrap.h5", simulation_banks="bootstrap.h5"))
    with pytest.raises(InputError, match="needs per-bank values"):
        load_dataset(load_config(path))
    edit_yaml(path, lambda c: (c["inputs"].pop("simulation_replicates"), c["inputs"].pop("simulation_banks"),
                               c["inputs"].update(simulation_banks="x.h5"),
                               c["emulator"]["settings"].update(training_noise="deterministic")))
    with pytest.raises(ConfigError, match="per-bank values are used only with"):
        load_config(path)


def test_closure_study_from_held_out_banks(rep_dir, tmp_path):
    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["likelihood"]["emulator_uncertainty"] = False
        config["closure"] = {"mocks": 4, "held_out_banks": 30,
                             "inference": {"nwalkers": 8, "nsteps": 120, "discard": 40}}

    edit_yaml(rep_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_closure(rep_dir / "config.yaml")
    assert record.status == "completed"
    folds = pd.read_csv(record.run_dir / "closure" / "folds.csv")
    mocks = pd.read_csv(record.run_dir / "closure" / "mocks.csv", dtype={"held_out_banks": str})
    assert sorted(folds.loc[folds["mock"] >= 0, "bank_group"]) == [0, 1, 2, 3]
    assert all(len(banks.split()) == 30 for banks in mocks["held_out_banks"])
    assert (record.run_dir / "closure" / "held_out_banks.json").is_file()
    summary = (record.run_dir / "summary.md").read_text()
    assert "from 30 held-out bank(s) of 120" in summary
    # Uncertainty off: the ignored error is measured with the held-out-bank emulators; the caveat says the
    # mocks contain it, diluted by their own noise (not that they cannot show it).
    assert record.ignored_noise["n_points"] == 4
    assert (record.run_dir / "closure" / "ignored_shared_noise_error.json").is_file()
    assert "The held-out-bank mocks contain this error" in summary and "cannot show the error" not in summary
    # 4 groups (< 5); each mock's noise estimate has 90 banks, enough:
    assert "only 4 groups" in summary and "the study is pessimistic" not in summary


def test_emulator_fit_warnings_reach_the_closure_record_with_several_jobs(rep_dir, tmp_path):
    """Emulators fitted in worker processes: their warnings are re-raised in the folds stage."""

    def change(config):
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["pca_components"] = 6  # the last component has no learnable signal
        config["closure"] = {"mocks": 2, "held_out_banks": 30, "inference": {"nwalkers": 8, "nsteps": 60, "discard": 20}}

    edit_yaml(rep_dir / "config.yaml", change)
    records = {}
    for jobs in (1, 2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            records[jobs] = run_closure(rep_dir / "config.yaml", jobs=jobs)

    def fit_warnings(record):
        status = json.loads((record.run_dir / "status.json").read_text())
        return sorted(w["message"] for w in status["warnings"]
                      if w["stage"] == "folds" and not w["message"].startswith("closure:"))

    assert fit_warnings(records[1]), "the test needs a fit that warns (pca_components 6)"
    assert fit_warnings(records[2]) == fit_warnings(records[1])


def test_damaged_replicate_files_are_named(rep_dir):
    path = rep_dir / "simulation_replicates.h5"
    with h5py.File(path, "a") as handle:
        cube = handle["replicates"][()]
        del handle["replicates"]
        handle["replicates"] = h5py.SoftLink("/nowhere")
    with pytest.raises(InputError, match="simulation_replicates.h5: cannot read its datasets"):
        load_dataset(load_config(rep_dir / "config.yaml"))
    with h5py.File(path, "a") as handle:
        del handle["replicates"]
        handle.create_dataset("replicates", data=h5py.Empty("f8"))
    with pytest.raises(InputError, match="has shape None"):
        load_dataset(load_config(rep_dir / "config.yaml"))
    assert cube.ndim == 3


def test_an_observable_without_noise_is_no_mismatch():
    """The mean of equal banks is the value up to rounding: with a standard error of 0 that looked like an error."""
    values = np.array([[34.7283, 0.5], [35.1912, 0.6], [30.25, 0.7]])
    rng = np.random.default_rng(1)
    banks = np.repeat(values[:, :, None], 30, axis=2)
    banks[:, 1] += 0.01 * rng.normal(size=(3, 30))
    rounded = np.column_stack([values[:, 0] * (1 + 4e-16), banks[:, 1].mean(axis=1)])
    args = (Path("replicates.h5"), banks, {"kind": "banks"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = _replicate_noise(*args, rounded, ["d0", "d1", "d2"], ["still", "noisy"])[3]
    assert np.all(z[:, 0] == 0)
    rounded[2, 1] += 0.02
    with pytest.warns(PocketknifeWarning, match="1 of 6 simulated values.*largest: d2/noisy"):
        _replicate_noise(*args, rounded, ["d0", "d1", "d2"], ["still", "noisy"])
