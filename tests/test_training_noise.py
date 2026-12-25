"""Training noise: ``training_noise: independent_standard_errors`` (known per-value standard errors)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.data import TrainingData, load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeError
from bayesian_pocketknife.runner import run_analysis
from bayesian_pocketknife.validation import validate_holdout

from .conftest import edit_text, edit_yaml

NOISY = PCAGPSettings(pca_components=3, optimizer_restarts=1, training_noise="independent_standard_errors")
EXACT = PCAGPSettings(pca_components=3, optimizer_restarts=1)
CORRELATED = NOISY.model_copy(update={"training_noise": "correlated_standard_errors"})


def _fit(settings, training, seed=7):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PCAGPEmulator(settings, seed=seed).fit(training)


def _training(design, outputs, se=None, corr=None):
    n, m = outputs.shape
    return TrainingData(
        design_ids=tuple(f"d{i:03d}" for i in range(n)),
        parameter_names=("theta_1", "theta_2"),
        observable_ids=tuple(f"o{j}" for j in range(m)),
        design=design,
        outputs=outputs,
        output_se=se,
        output_corr=corr,
    )


def _ar1(m, rho):
    """Correlation rho^|i - j| (neighbouring observables strongly correlated, like shared bin edges)."""
    index = np.arange(m)
    return rho ** np.abs(index[:, None] - index[None, :])


def _correlated_noise(rng, se, corr):
    """Draws with covariance diag(se_i) corr diag(se_i) for every row i of se."""
    return (rng.normal(size=se.shape) @ np.linalg.cholesky(corr).T) * se


@pytest.fixture(scope="module")
def noisy_toy(toy):
    """Toy-simulator design with relative + absolute noise of known standard error."""
    design = toy.design_points(60, seed=11)
    latent = toy.simulator(design)
    se = 0.02 * np.abs(latent) + 0.01
    noisy = latent + np.random.default_rng(5).normal(size=latent.shape) * se
    return design, latent, noisy, se


# ----------------------------------------------------------------------------- inputs


def _add_se_column(example_dir, toy, rng_seed=3):
    """Add noise and a standard_error column to the example's simulations.csv."""
    table = pd.read_csv(example_dir / "simulations.csv")
    se = 0.01 * np.abs(table["value"]) + 0.005
    table["value"] = table["value"] + np.random.default_rng(rng_seed).normal(size=len(table)) * se
    table["standard_error"] = se
    table.to_csv(example_dir / "simulations.csv", index=False)


def _set_noisy(config):
    config["emulator"]["settings"]["training_noise"] = "independent_standard_errors"


def _write_correlation(example_dir, matrix, name="simulation_correlation.csv"):
    ids = pd.read_csv(example_dir / "observables.csv")["observable_id"].tolist()
    rows = ["observable_id_i,observable_id_j,correlation"]
    rows += [f"{a},{b},{float(matrix[i, j])!r}" for i, a in enumerate(ids) for j, b in enumerate(ids)]
    (example_dir / name).write_text("\n".join(rows) + "\n")


def _set_correlated(config):
    config["emulator"]["settings"]["training_noise"] = "correlated_standard_errors"
    config["inputs"]["simulation_correlation"] = "simulation_correlation.csv"


def test_noisy_mode_loads_standard_errors(example_dir, toy):
    _add_se_column(example_dir, toy)
    edit_yaml(example_dir / "config.yaml", _set_noisy)
    dataset = load_dataset(load_config(example_dir / "config.yaml"))
    assert dataset.simulation_se.shape == dataset.simulations.shape
    assert np.all(dataset.simulation_se > 0)
    training = dataset.training_data()
    sub = training.subset(training.design_ids[3:7])
    np.testing.assert_array_equal(sub.output_se, dataset.simulation_se[3:7])
    # Row order does not matter.
    lines = (example_dir / "simulations.csv").read_text().splitlines()
    (example_dir / "simulations.csv").write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
    shuffled = load_dataset(load_config(example_dir / "config.yaml"))
    np.testing.assert_array_equal(shuffled.simulation_se, dataset.simulation_se)


def test_standard_error_column_rejected_in_deterministic_mode(example_dir, toy):
    _add_se_column(example_dir, toy)
    with pytest.raises(InputError, match="set training_noise: independent_standard_errors"):
        load_dataset(load_config(example_dir / "config.yaml"))


def test_noisy_mode_requires_standard_errors(example_dir):
    edit_yaml(example_dir / "config.yaml", _set_noisy)
    with pytest.raises(InputError, match="standard_error"):
        load_dataset(load_config(example_dir / "config.yaml"))


def test_negative_standard_error_rejected(example_dir, toy):
    _add_se_column(example_dir, toy)
    edit_yaml(example_dir / "config.yaml", _set_noisy)
    edit_text(example_dir / "simulations.csv", lambda ls: [ls[0], ls[1].rsplit(",", 1)[0] + ",-0.1", *ls[2:]])
    with pytest.raises(InputError, match="non-negative"):
        load_dataset(load_config(example_dir / "config.yaml"))


def test_mode_and_data_must_agree(noisy_toy):
    design, _, noisy, se = noisy_toy
    with pytest.raises(PocketknifeError, match="requires simulation standard errors"):
        _fit(NOISY, _training(design, noisy))
    with pytest.raises(PocketknifeError, match="must not be ignored"):
        _fit(EXACT, _training(design, noisy, se))


# ----------------------------------------------------------------------------- emulator


def test_zero_noise_reproduces_deterministic_fit(noisy_toy):
    design, latent, _, _ = noisy_toy
    exact = _fit(EXACT, _training(design, latent))
    zero = _fit(NOISY, _training(design, latent, np.zeros_like(latent)))
    points = design[:10] + 0.01
    a, b = exact.predict(points), zero.predict(points)
    np.testing.assert_allclose(b.mean, a.mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(b.cov, a.cov, rtol=1e-7, atol=1e-12 * np.abs(a.cov).max())


def test_projected_noise_variances_match_monte_carlo(noisy_toy):
    design, latent, noisy, se = noisy_toy
    emulator = _fit(NOISY, _training(design, noisy, se))
    rng = np.random.default_rng(9)
    point, point_se = latent[4], se[4]
    draws = point + rng.normal(size=(200_000, len(point))) * point_se
    scores, residuals = emulator.transform_outputs(draws)
    np.testing.assert_allclose(scores.var(axis=0), emulator.component_noise_variance(point_se)[0], rtol=0.02)
    np.testing.assert_allclose(residuals.var(axis=0), emulator.residual_noise_variance(point_se)[0], rtol=0.02)


def test_gp_observation_noise_is_projected_noise_in_normalized_units(noisy_toy):
    design, _, noisy, se = noisy_toy
    emulator = _fit(NOISY, _training(design, noisy, se))
    scores, _ = emulator.transform_outputs(noisy)
    projected = emulator.component_noise_variance(se)
    for j, gp in enumerate(emulator._state["gps"]):
        expected = NOISY.jitter + projected[:, j] / scores[:, j].var()
        np.testing.assert_allclose(gp.alpha, expected, rtol=1e-12)


def test_noisy_fit_smooths_noise_and_predicts_latent_mean(noisy_toy):
    design, latent, noisy, se = noisy_toy
    # k = 5 captures the latent outputs (truncation error ~0), so errors at the design points are noise.
    noisy_fit = _fit(NOISY.model_copy(update={"pca_components": 5}), _training(design, noisy, se))
    interpolating = _fit(EXACT.model_copy(update={"pca_components": 5}), _training(design, noisy))
    # At the training points the deterministic fit reproduces the (retained part of the) noise; the
    # noisy fit removes most of it.
    rms_noisy = np.sqrt(np.mean(((noisy_fit.predict(design).mean - latent) / se) ** 2))
    rms_interp = np.sqrt(np.mean(((interpolating.predict(design).mean - latent) / se) ** 2))
    assert rms_noisy < 0.7
    assert rms_noisy < 0.8 * rms_interp
    # Away from the design, the predicted latent-mean uncertainty is calibrated against the latent truth.
    toy_points = np.random.default_rng(1).uniform([0, 0], [1, 2], size=(200, 2))
    from .conftest import _load_toy

    truth = _load_toy().simulator(toy_points)
    pred = noisy_fit.predict(toy_points)
    z = (truth - pred.mean) / pred.sd
    assert 0.6 < np.sqrt(np.mean(z**2)) < 1.5


def test_truncation_noise_is_removed(toy):
    # Latent outputs of exact rank 2 (after centering) in 6 observables: the true truncation error with
    # k = 2 is zero, so the raw training-residual covariance is pure noise.
    rng = np.random.default_rng(2)
    design = toy.design_points(80, seed=4)
    basis = rng.normal(size=(2, 6))
    latent = np.column_stack([np.sin(2 * design[:, 0]), design[:, 1] ** 2]) @ basis + 3.0
    se = np.full_like(latent, 0.05)
    noisy = latent + rng.normal(size=latent.shape) * se
    settings = NOISY.model_copy(update={"pca_components": 2})
    emulator = _fit(settings, _training(design, noisy, se))
    info = emulator.metadata()["training_noise"]
    assert info["truncation_trace_corrected"] < 0.2 * info["truncation_trace_uncorrected"]
    # Held-out noisy values: residual energy is explained by the target noise, so the ratio is ~1.
    test_design = toy.design_points(200, seed=99)
    test_latent = np.column_stack([np.sin(2 * test_design[:, 0]), test_design[:, 1] ** 2]) @ basis + 3.0
    test_se = np.full_like(test_latent, 0.05)
    test_noisy = test_latent + rng.normal(size=test_latent.shape) * test_se
    _, residual = emulator.transform_outputs(test_noisy)
    expected = np.trace(emulator.truncation_cov_standardized) + emulator.residual_noise_variance(test_se).sum(1).mean()
    assert 0.8 < (residual**2).sum(axis=1).mean() / expected < 1.25


def test_save_load_roundtrip_noisy(noisy_toy, tmp_path):
    design, _, noisy, se = noisy_toy
    emulator = _fit(NOISY, _training(design, noisy, se))
    emulator.save(tmp_path / "emu")
    loaded = PCAGPEmulator.load(tmp_path / "emu")
    points = design[:5] + 0.02
    np.testing.assert_array_equal(loaded.predict(points).mean, emulator.predict(points).mean)
    assert loaded.training_noise == "independent_standard_errors"
    assert "latent simulator mean" in loaded.predict(points).semantics


# ----------------------------------------------------------------------------- validation


def test_holdout_z_scores_include_target_noise(noisy_toy):
    design, _, noisy, se = noisy_toy
    result = validate_holdout(_training(design, noisy, se), NOISY, fraction=0.25, split_seed=3, fit_seed=1)
    table = result.predictions_table()
    assert np.all(table["simulated_se"] > 0)
    expected_z = (table["simulated"] - table["predicted_mean"]) / np.sqrt(
        table["predicted_sd"] ** 2 + table["simulated_se"] ** 2
    )
    np.testing.assert_allclose(table["z"], expected_z)
    metrics = result.metrics
    assert metrics["training_noise"] == "independent_standard_errors"
    assert 0.5 < metrics["marginal"]["rms_z"] < 1.6
    assert "expected_target_noise_energy_standardized" in metrics["truncation"]


# ----------------------------------------------------------------------------- pipeline


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["independent_standard_errors", "correlated_standard_errors"])
def test_noisy_pipeline_runs(example_dir, toy, tmp_path, mode):
    _add_se_column(example_dir, toy)
    correlated = mode == "correlated_standard_errors"
    if correlated:
        _write_correlation(example_dir, _ar1(9, 0.5))

    def change(config):
        _set_correlated(config) if correlated else _set_noisy(config)
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}

    edit_yaml(example_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(load_config(example_dir / "config.yaml"))
    assert record.status == "completed"
    summary = (record.run_dir / "summary.md").read_text()
    assert f"Training noise: `{mode}`" in summary
    assert "(section _section" not in summary and "fixed per-point GP observation noise" in summary
    if correlated:
        assert "supplied correlation between observables" in summary
        assert (record.run_dir / "inputs" / "simulation_correlation.csv").is_file()
        assert (record.run_dir / "data" / "simulation_correlation_info.json").is_file()
        metadata = (record.run_dir / "emulator" / "metadata.json").read_text()
        assert '"noise_correlation"' in metadata
    else:
        assert "independent between observables and design points" in summary
    predictions = pd.read_csv(record.run_dir / "validation" / "predictions.csv")
    assert np.all(predictions["simulated_se"] > 0)
    assert "standard_error" in (record.run_dir / "inputs" / "simulations.csv").read_text().splitlines()[0]


# ----------------------------------------------------------------------------- correlated noise


def test_correlation_config_must_agree(example_dir, toy):
    _add_se_column(example_dir, toy)
    _write_correlation(example_dir, _ar1(9, 0.5))
    edit_yaml(example_dir / "config.yaml", lambda c: c["emulator"]["settings"].update(
        training_noise="correlated_standard_errors"))
    with pytest.raises(ConfigError, match="inputs.simulation_correlation is not given"):
        load_config(example_dir / "config.yaml")
    edit_yaml(example_dir / "config.yaml", lambda c: (_set_correlated(c), _set_noisy(c)))
    with pytest.raises(ConfigError, match="set it to 'correlated_standard_errors'"):
        load_config(example_dir / "config.yaml")


def test_correlated_mode_loads_correlation(example_dir, toy):
    _add_se_column(example_dir, toy)
    matrix = _ar1(9, 0.6)
    _write_correlation(example_dir, matrix)
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    dataset = load_dataset(load_config(example_dir / "config.yaml"))
    np.testing.assert_array_equal(dataset.simulation_corr, matrix)
    assert dataset.simulation_corr_info["max_abs_offdiagonal"] == pytest.approx(0.6)
    training = dataset.training_data()
    np.testing.assert_array_equal(training.subset(training.design_ids[:5]).output_corr, matrix)


def _bad_unit_diagonal(m):
    m = m.copy()
    m[2, 2] = 0.9
    return m


def _bad_asymmetric(m):
    m = m.copy()
    m[0, 1] += 1e-3
    return m


def _bad_out_of_range(m):
    m = m.copy()
    m[0, 1] = m[1, 0] = 1.2
    return m


def _bad_not_psd(m):
    m = np.eye(len(m))
    m[0, 1] = m[1, 0] = m[1, 2] = m[2, 1] = 0.9
    m[0, 2] = m[2, 0] = -0.9
    return m


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (_bad_unit_diagonal, "diagonal correlations must be 1"),
        (_bad_asymmetric, "not symmetric"),
        (_bad_out_of_range, "outside \\[-1, 1\\]"),
        (_bad_not_psd, "not positive semidefinite"),
    ],
)
def test_invalid_correlation_rejected(example_dir, toy, corrupt, message):
    _add_se_column(example_dir, toy)
    _write_correlation(example_dir, corrupt(_ar1(9, 0.5)))
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    with pytest.raises(InputError, match=message):
        load_dataset(load_config(example_dir / "config.yaml"))


def test_incomplete_correlation_rejected(example_dir, toy):
    _add_se_column(example_dir, toy)
    _write_correlation(example_dir, _ar1(9, 0.5))
    edit_text(example_dir / "simulation_correlation.csv", lambda ls: ls[:-1])
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    with pytest.raises(InputError, match="every ordered observable pair"):
        load_dataset(load_config(example_dir / "config.yaml"))


def test_identity_correlation_matches_independent_mode(noisy_toy):
    design, _, noisy, se = noisy_toy
    independent = _fit(NOISY, _training(design, noisy, se))
    identity = _fit(CORRELATED, _training(design, noisy, se, np.eye(noisy.shape[1])))
    np.testing.assert_allclose(identity.component_noise_variance(se), independent.component_noise_variance(se),
                               rtol=1e-12)
    np.testing.assert_allclose(identity.residual_noise_variance(se), independent.residual_noise_variance(se),
                               rtol=1e-12, atol=1e-15)
    # The two code paths differ in the last bits of the GP noise; the hyperparameter optimizer
    # amplifies that to ~1e-7 relative in the predictions.
    points = design[:8] + 0.01
    np.testing.assert_allclose(identity.predict(points).mean, independent.predict(points).mean, rtol=1e-6)
    np.testing.assert_allclose(identity.predict(points).cov, independent.predict(points).cov, rtol=1e-5, atol=1e-9)


def test_correlated_projected_noise_matches_monte_carlo(noisy_toy):
    design, latent, noisy, se = noisy_toy
    corr = _ar1(noisy.shape[1], 0.8)
    emulator = _fit(CORRELATED, _training(design, noisy, se, corr))
    rng = np.random.default_rng(13)
    point, point_se = latent[4], se[4]
    draws = point + _correlated_noise(rng, np.tile(point_se, (200_000, 1)), corr)
    scores, residuals = emulator.transform_outputs(draws)
    np.testing.assert_allclose(scores.var(axis=0), emulator.component_noise_variance(point_se)[0], rtol=0.02)
    np.testing.assert_allclose(residuals.var(axis=0), emulator.residual_noise_variance(point_se)[0], rtol=0.02)


def test_correlated_truncation_noise_is_removed(toy):
    # As test_truncation_noise_is_removed, with strongly correlated noise.  The held-out residual energy
    # cannot tell the noise models apart (whatever noise is not subtracted stays in the truncation
    # covariance, which then accounts for it); the attribution differs: the independent model leaves
    # noise in S_trunc, inflating the predicted latent uncertainty.
    rng = np.random.default_rng(2)
    m, corr = 6, _ar1(6, 0.9)
    basis = rng.normal(size=(2, m))

    def latent(design):
        return np.column_stack([np.sin(2 * design[:, 0]), design[:, 1] ** 2]) @ basis + 3.0

    design, test_design = toy.design_points(80, seed=4), toy.design_points(300, seed=99)
    se, test_se = np.full((80, m), 0.05), np.full((300, m), 0.05)
    noisy = latent(design) + _correlated_noise(rng, se, corr)
    test_noisy = latent(test_design) + _correlated_noise(rng, test_se, corr)
    ratios, kept = {}, {}
    for name, settings, matrix in [("correlated", CORRELATED, corr), ("independent", NOISY, None)]:
        emulator = _fit(settings.model_copy(update={"pca_components": 2}), _training(design, noisy, se, matrix))
        _, residual = emulator.transform_outputs(test_noisy)
        expected = np.trace(emulator.truncation_cov_standardized) + emulator.residual_noise_variance(test_se).sum(1).mean()
        ratios[name] = (residual**2).sum(axis=1).mean() / expected
        info = emulator.metadata()["training_noise"]
        kept[name] = info["truncation_trace_corrected"] / info["truncation_trace_uncorrected"]
    assert 0.8 < ratios["correlated"] < 1.25
    assert kept["correlated"] < 0.05  # true truncation error is zero
    assert kept["independent"] > 0.3  # correlated noise misattributed to truncation


def test_correlated_holdout_expected_noise_term(noisy_toy):
    design, _, noisy, se = noisy_toy
    corr = _ar1(noisy.shape[1], 0.7)
    meas_cov = np.diag((0.05 * np.abs(noisy.mean(axis=0)) + 0.02) ** 2)
    result = validate_holdout(
        _training(design, noisy, se, corr), CORRELATED, fraction=0.25, split_seed=3, fit_seed=1, measurement_cov=meas_cov
    )
    test_se = result.test.output_se
    C_inv = np.linalg.inv(meas_cov)
    expected = np.mean([np.trace(C_inv @ (np.diag(s) @ corr @ np.diag(s))) for s in test_se]) / len(corr)
    assert result.metrics["error_vs_measurement"]["expected_from_target_noise"] == pytest.approx(expected, rel=1e-10)


def test_trento_example_inputs_are_valid():
    """The checked-in TRENTo example (examples/trento_pbpb) loads and passes the preflight checks."""
    from bayesian_pocketknife.runner import check_inputs

    from .conftest import ROOT

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = check_inputs(ROOT / "examples" / "trento_pbpb" / "config.yaml")
    summary = result.summary
    assert (summary["n_parameter"], summary["n_observable"], summary["n_design"]) == (7, 35, 200)
    assert summary["training_noise"] == "correlated_standard_errors"
    assert result.dataset.simulation_corr_info["min_eigenvalue"] > 0
    assert result.dataset.measurement_cov_mode == "full"


# ----------------------------------------------------------------------------- per-point correlation


def _varying_correlations(n, m, seed=0):
    """One valid AR(1) correlation per design point, with rho varying over the design."""
    rhos = np.random.default_rng(seed).uniform(0.1, 0.9, size=n)
    return np.stack([_ar1(m, rho) for rho in rhos])


def _write_point_correlations(example_dir, matrices, design_ids=None):
    ids = pd.read_csv(example_dir / "observables.csv")["observable_id"].tolist()
    if design_ids is None:
        design_ids = sorted(pd.read_csv(example_dir / "design.csv", dtype=str)["design_id"])
    rows = ["design_id,observable_id_i,observable_id_j,correlation"]
    rows += [f"{d},{a},{b},{float(R[i, j])!r}" for d, R in zip(design_ids, matrices)
             for i, a in enumerate(ids) for j, b in enumerate(ids)]
    (example_dir / "simulation_correlation.csv").write_text("\n".join(rows) + "\n")


def test_per_point_correlation_loads_in_design_order(example_dir, toy):
    _add_se_column(example_dir, toy)
    matrices = _varying_correlations(50, 9)
    _write_point_correlations(example_dir, matrices)
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    dataset = load_dataset(load_config(example_dir / "config.yaml"))
    np.testing.assert_allclose(dataset.simulation_corr, matrices)
    info = dataset.simulation_corr_info
    assert info["per_design_point"] and info["design_points"] == 50 and info["max_spread_over_design"] > 0.5
    training = dataset.training_data()
    sub = training.subset([training.design_ids[k] for k in (7, 3, 12)])
    np.testing.assert_allclose(sub.output_corr, matrices[[3, 7, 12]])
    # Row order does not matter.
    edit_text(example_dir / "simulation_correlation.csv", lambda ls: [ls[0], *reversed(ls[1:])])
    np.testing.assert_array_equal(load_dataset(load_config(example_dir / "config.yaml")).simulation_corr,
                                  dataset.simulation_corr)


def _drop_design_point(lines):
    return [line for line in lines if not line.startswith("d007,")]


def _duplicate_row(lines):
    return [*lines, lines[5]]


def _unknown_design(lines):
    return [*lines, "zzz" + lines[1][lines[1].index(","):]]


def _not_psd_at_one_point(lines):
    # d004: corr(curve_00, curve_02) = -0.9 with the AR(1) neighbours left positive.
    out = []
    for line in lines:
        d, a, b, _ = line.split(",") if line.count(",") == 3 else (None, None, None, None)
        out.append(f"{d},{a},{b},-0.9" if d == "d004" and {a, b} == {"curve_00", "curve_02"} else line)
    return out


@pytest.mark.parametrize("mutate, message", [
    (_drop_design_point, "for every design point"),
    (_duplicate_row, "duplicate"),
    (_unknown_design, "zzz"),
    (_not_psd_at_one_point, "design point 'd004': correlation matrix is not positive semidefinite"),
], ids=["missing point", "duplicate row", "unknown design id", "not psd at one point"])
def test_invalid_per_point_correlation_rejected(example_dir, toy, mutate, message):
    _add_se_column(example_dir, toy)
    _write_point_correlations(example_dir, np.stack([_ar1(9, 0.9)] * 50))
    edit_text(example_dir / "simulation_correlation.csv", mutate)
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    with pytest.raises(InputError) as error:
        load_dataset(load_config(example_dir / "config.yaml"))
    assert message in str(error.value)


def test_identical_per_point_correlations_match_shared(noisy_toy):
    design, _, noisy, se = noisy_toy
    corr = _ar1(noisy.shape[1], 0.7)
    shared = _fit(CORRELATED, _training(design, noisy, se, corr))
    per_point = _fit(CORRELATED, _training(design, noisy, se, np.stack([corr] * len(design))))
    info_shared = shared.metadata()["training_noise"]
    info_point = per_point.metadata()["training_noise"]
    assert info_point["truncation_trace_corrected"] == pytest.approx(info_shared["truncation_trace_corrected"],
                                                                     rel=1e-12)
    points = design[:8] + 0.01
    np.testing.assert_allclose(per_point.predict(points).mean, shared.predict(points).mean, rtol=1e-6)
    np.testing.assert_allclose(per_point.predict(points).cov, shared.predict(points).cov, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(per_point.component_noise_variance(se[:5], np.stack([corr] * 5)),
                               shared.component_noise_variance(se[:5]), rtol=1e-12)
    with pytest.raises(PocketknifeError, match="pass the targets' own correlation"):
        per_point.component_noise_variance(se[:5])


def test_per_point_noise_terms_match_explicit_sums(noisy_toy):
    """GP noise and truncation correction use each point's own correlation."""
    from bayesian_pocketknife.emulator import _mean_noise_covariance, _projected_noise_variance

    design, _, noisy, se = noisy_toy
    n, m = noisy.shape
    corrs = _varying_correlations(n, m, seed=4)
    rng = np.random.default_rng(1)
    A, M = rng.uniform(0.1, 1.0, size=(n, m)), rng.normal(size=(3, m))
    explicit = np.array([[M[r] @ np.diag(A[i]) @ corrs[i] @ np.diag(A[i]) @ M[r] for r in range(3)] for i in range(n)])
    np.testing.assert_allclose(_projected_noise_variance(A, M, corrs), explicit, rtol=1e-12)
    mean_noise = np.mean([np.diag(A[i]) @ corrs[i] @ np.diag(A[i]) for i in range(n)], axis=0)
    np.testing.assert_allclose(_mean_noise_covariance(A, corrs), mean_noise, rtol=1e-12)


def test_per_point_holdout_uses_each_targets_correlation(noisy_toy):
    design, _, noisy, se = noisy_toy
    corrs = _varying_correlations(*noisy.shape, seed=2)
    meas_cov = np.diag((0.05 * np.abs(noisy.mean(axis=0)) + 0.02) ** 2)
    training = _training(design, noisy, se, corrs)
    result = validate_holdout(training, CORRELATED, fraction=0.25, split_seed=3, fit_seed=1, measurement_cov=meas_cov)
    rows = [training.design_ids.index(d) for d in result.test.design_ids]
    C_inv = np.linalg.inv(meas_cov)
    expected = np.mean([np.trace(C_inv @ (np.diag(se[i]) @ corrs[i] @ np.diag(se[i]))) for i in rows]) / noisy.shape[1]
    assert result.metrics["error_vs_measurement"]["expected_from_target_noise"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.slow
def test_per_point_correlation_pipeline_runs(example_dir, toy, tmp_path):
    _add_se_column(example_dir, toy)
    _write_point_correlations(example_dir, _varying_correlations(50, 9))

    def change(config):
        _set_correlated(config)
        config["run"]["output_root"] = str(tmp_path / "results")
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}

    edit_yaml(example_dir / "config.yaml", change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(load_config(example_dir / "config.yaml"))
    assert record.status == "completed"
    assert "one matrix per design point" in (record.run_dir / "summary.md").read_text()
    metadata = (record.run_dir / "emulator" / "metadata.json").read_text()
    assert "per-design-point matrices" in metadata and '"shared_by_all_design_points": false' in metadata


def test_proportional_observables_have_a_correlation_of_one(example_dir, toy):
    """cov / (sd sd') of two observables that are multiples of each other is 1.0000000000000002 as often as 1."""
    _add_se_column(example_dir, toy)
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    rng = np.random.default_rng(0)
    factor = rng.normal(size=(9, 30))
    factor[6] = 1.7 * factor[5]
    cov = factor @ factor.T
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    corr[5, 6] = corr[6, 5] = 1 + 4e-16
    np.fill_diagonal(corr, 1.0)
    _write_correlation(example_dir, corr)
    loaded = load_dataset(load_config(example_dir / "config.yaml")).simulation_corr
    assert loaded.max() == 1.0 and loaded[5, 6] == 1.0
    corr[5, 6] = corr[6, 5] = 1 + 1e-6
    _write_correlation(example_dir, corr)
    with pytest.raises(InputError, match=r"is 1\.000001, outside \[-1, 1\]"):
        load_dataset(load_config(example_dir / "config.yaml"))


def test_a_rounded_semidefinite_correlation_asks_for_more_digits(example_dir, toy):
    _add_se_column(example_dir, toy)
    edit_yaml(example_dir / "config.yaml", _set_correlated)
    corr = np.corrcoef(np.random.default_rng(1).normal(size=(9, 5)))  # fewer samples than observables: rank 4
    _write_correlation(example_dir, np.round(corr, 6))
    with pytest.raises(InputError, match="not positive semidefinite.*at least 10 digits"):
        load_dataset(load_config(example_dir / "config.yaml"))
    _write_correlation(example_dir, np.round(corr, 10))
    load_dataset(load_config(example_dir / "config.yaml"))
