"""End-to-end runs of the synthetic example (small budgets) and its closure against the exact posterior."""

from __future__ import annotations

import json
import warnings

import yaml

import numpy as np
import pytest

import bayesian_pocketknife.runner as runner
from bayesian_pocketknife.cli import main
from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator
from bayesian_pocketknife.likelihood import Problem, UniformPrior, gaussian_loglike
from bayesian_pocketknife.runner import run_analysis

from .conftest import EXAMPLE, edit_yaml

EXPECTED_FILES = [
    "config/original.yaml", "config/resolved.yaml", "provenance.json", "status.json", "summary.md", "run.log",
    "coverage.json", "data/ordering.json", "data/observables.csv", "data/measurement_covariance_info.json",
    "inputs/parameters.yaml", "inputs/design.csv", "inputs/observables.csv", "inputs/simulations.csv",
    "inputs/measurements.csv", "inputs/truth.yaml",
    "emulator/model.joblib", "emulator/metadata.json", "emulator_validation/model.joblib",
    "validation/split.csv", "validation/predictions.csv", "validation/predictions.npz", "validation/metrics.json",
    "validation/cross_validation.csv",
    "inference/chain.h5", "inference/settings.json", "inference/diagnostics.json", "inference/closure.json",
    "inference/posterior_samples.csv", "inference/posterior_summary.csv", "inference/extrapolation.json",
    "predictions/posterior_predictive.csv", "predictions/posterior_predictive_draws.npz",
    "figures/design_coverage.png", "figures/validation.png", "figures/trace.png", "figures/corner.png",
    "figures/model_vs_measurement.png",
    "sensitivity/sobol_indices.csv", "sensitivity/constraints.csv", "sensitivity/observables.csv",
    "sensitivity/sobol_bounds.csv", "sensitivity/info.json", "sensitivity/derivatives.csv",
    "figures/sensitivity_sobol.png", "figures/sensitivity_sobol_observables.png", "figures/sensitivity_constraints.png",
    "figures/sensitivity_constraints_observables.png", "figures/sensitivity_derivatives.png",
]


def _small_budget(config_path, output_root):
    def change(config):
        config["run"]["output_root"] = str(output_root)
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        config["predictions"] = {"posterior_draws": 50}

    edit_yaml(config_path, change)
    return config_path


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("pipeline")
    example = work / "example"
    import shutil

    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    config = _small_budget(example / "config.yaml", work / "results")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(config)
    return record, config, work


def test_run_writes_all_outputs(first_run):
    record, _, _ = first_run
    for name in EXPECTED_FILES:
        assert (record.run_dir / name).is_file(), name
    status = json.loads((record.run_dir / "status.json").read_text())
    assert status["status"] == "completed"
    assert set(status["timings_seconds"]) == {"archive", "coverage", "validation", "emulator", "inference",
                                              "predictive", "sensitivity", "report"}
    summary = (record.run_dir / "summary.md").read_text()
    assert "- Status: completed" in summary and "Closure check" in summary
    assert "Cross-validation (5 folds, all 50 points)" in summary
    assert not any("cross-validated" in w["message"] for w in record.warnings)
    provenance = json.loads((record.run_dir / "provenance.json").read_text())
    assert provenance["inputs"]["design"]["sha256"] == runner._sha256(record.config.input_paths()["design"])
    assert provenance["packages"]["emcee"]
    ordering = json.loads((record.run_dir / "data" / "ordering.json").read_text())
    assert ordering["parameters"] == ["theta_1", "theta_2"]
    # Short budget: the sampler diagnostics must flag it.
    assert any("sampler diagnostic" in w["message"] for w in record.warnings)


def test_each_run_gets_a_new_directory(first_run):
    record, config, _ = first_run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = run_analysis(config)
    assert again.run_dir != record.run_dir
    assert again.run_dir.parent == record.run_dir.parent


def test_rerun_from_resolved_config_reproduces_results(first_run):
    record, _, _ = first_run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rerun = run_analysis(record.run_dir / "config" / "resolved.yaml")
    for name in ["inference/posterior_samples.csv", "validation/predictions.csv", "validation/split.csv",
                 "predictions/posterior_predictive.csv"]:
        assert (rerun.run_dir / name).read_bytes() == (record.run_dir / name).read_bytes(), name
    original = json.loads((record.run_dir / "provenance.json").read_text())["inputs"]
    repeated = json.loads((rerun.run_dir / "provenance.json").read_text())["inputs"]
    assert {k: v["sha256"] for k, v in original.items()} == {k: v["sha256"] for k, v in repeated.items()}


def test_failed_run_is_marked_and_summarized(first_run, monkeypatch):
    _, config, _ = first_run

    def explode(*args, **kwargs):
        raise RuntimeError("sampler exploded")

    monkeypatch.setattr(runner, "run_emcee", explode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="sampler exploded"):
            run_analysis(config)
    run_dirs = sorted((config.parent.parent / "results" / "synthetic_example").iterdir())
    failed = run_dirs[-1]
    status = json.loads((failed / "status.json").read_text())
    assert status["status"] == "failed" and status["failed_stage"] == "inference"
    assert "**failed**" in (failed / "summary.md").read_text()
    assert "sampler exploded" in (failed / "run.log").read_text()


def test_cli_validate_and_errors(first_run, tmp_path, capsys):
    _, config, _ = first_run
    assert main(["validate", str(config)]) == 0
    out = capsys.readouterr().out
    assert "inputs and configuration are valid" in out
    assert "walker initialization: prior; sampler flags: warn" in out
    bad = tmp_path / "bad.yaml"
    bad.write_text(config.read_text().replace("kernel: matern52", "kernel: rbf"))
    assert main(["validate", str(bad)]) == 2
    assert "not supported in this version" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_emulator_posterior_matches_exact_simulator_posterior(toy):
    """Closure on the example: emulator-based posterior vs. the posterior with the true simulator (grid)."""
    config = load_config(EXAMPLE / "config.yaml")
    data = load_dataset(config)
    seeds = runner.derive_seeds(config.run.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emulator = PCAGPEmulator(config.emulator.settings, seed=seeds["emulator_final"]).fit(data.training_data())
    problem = Problem(UniformPrior.from_parameters(data.parameters), emulator, data.measurement, data.measurement_cov)
    grid = np.array(np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 2, 201), indexing="ij")).reshape(2, -1).T

    def moments(log_like):
        weights = np.exp(log_like - log_like.max())
        weights /= weights.sum()
        mean = weights @ grid
        sd = np.sqrt(weights @ (grid - mean) ** 2)
        return mean, sd

    exact_mean, exact_sd = moments(gaussian_loglike(data.measurement, toy.simulator(grid), data.measurement_cov))
    emu_mean, emu_sd = moments(np.concatenate([problem.log_likelihood(grid[i:i + 5000])
                                               for i in range(0, len(grid), 5000)]))
    assert np.all(np.abs(emu_mean - exact_mean) < 0.5 * exact_sd)
    assert np.all((emu_sd / exact_sd > 0.8) & (emu_sd / exact_sd < 1.4))
    # The noise-free exact posterior is centred on the truth (checks data/likelihood plumbing).
    truth = data.truth_vector()
    clean_mean, clean_sd = moments(gaussian_loglike(toy.simulator(truth)[0], toy.simulator(grid), data.measurement_cov))
    assert np.all(np.abs(clean_mean - truth) < 0.05 * clean_sd)


def _variant(config, name, change):
    """A copy of the run configuration next to it (so relative input paths still resolve)."""
    path = config.parent / name
    path.write_text(config.read_text())
    edit_yaml(path, change)
    return path


def _new_run_dir(output_root, before):
    after = set((output_root / "synthetic_example").iterdir())
    (new,) = after - before
    return new


def test_failing_sampler_checks_stop_the_run(first_run, capsys):
    record, config, _ = first_run
    assert record.inference.diagnostics["flags"]  # the small budget trips the autocorrelation checks
    failing = _variant(config, "config_fail.yaml",
                       lambda c: c["inference"]["settings"].update(on_diagnostic_flags="fail"))
    output_root = record.run_dir.parent.parent
    before = set((output_root / "synthetic_example").iterdir())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["run", str(failing)]) == 3
    err = capsys.readouterr().err
    assert "sampler checks failed" in err and "autocorrelation times" in err
    run_dir = _new_run_dir(output_root, before)
    status = json.loads((run_dir / "status.json").read_text())
    assert status["status"] == "failed" and status["failed_stage"] == "inference"
    assert status["error"].startswith("SamplerCheckError")
    for name in ["inference/chain.h5", "inference/diagnostics.json", "inference/posterior_summary.csv",
                 "figures/trace.png"]:
        assert (run_dir / name).is_file(), name
    assert not (run_dir / "predictions").exists()
    summary = (run_dir / "summary.md").read_text()
    assert "**failed**" in summary and "shown for diagnosis only" in summary and "figures/trace.png" in summary


def test_optimized_initialization_in_a_run(first_run):
    record, config, _ = first_run
    optimized = _variant(config, "config_optimized.yaml", lambda c: c["inference"]["settings"].update(
        initialization="optimized", optimization={"candidates": 256, "starts": 4}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = run_analysis(optimized)
    settings = json.loads((run.run_dir / "inference" / "settings.json").read_text())
    assert settings["initialization"] == "optimized" and settings["optimization"]["starts"] == 4
    diagnostics = json.loads((run.run_dir / "inference" / "diagnostics.json").read_text())
    assert diagnostics["initialization"]["method"] == "optimized"
    assert "walkers started near the best posterior optimum" in (run.run_dir / "summary.md").read_text()
    resolved = yaml.safe_load((run.run_dir / "config" / "resolved.yaml").read_text())
    assert resolved["inference"]["settings"]["optimization"] == {"candidates": 256, "starts": 4, "window": 20.0,
                                                                 "initial_scale": 0.02}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = run_analysis(run.run_dir / "config" / "resolved.yaml")
    np.testing.assert_array_equal(again.inference.chain, run.inference.chain)
