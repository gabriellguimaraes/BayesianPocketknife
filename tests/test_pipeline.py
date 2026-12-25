"""End-to-end runs of the synthetic example (small budgets) and its closure against the exact posterior."""

from __future__ import annotations

import copy
import json
import shutil
import warnings
from pathlib import Path

import yaml

import numpy as np
import pandas as pd
import pytest

import bayesian_pocketknife.runner as runner
from bayesian_pocketknife.cli import main
from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.data import load_dataset
from bayesian_pocketknife.emulator import PCAGPEmulator
from bayesian_pocketknife.jsonio import json_text
from bayesian_pocketknife.likelihood import Problem, UniformPrior, gaussian_loglike
from bayesian_pocketknife.report import _describe_initialization, _section_emulator, markdown_table, write_summary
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
    assert "(section _section" not in summary

    def refuse(name):
        raise AssertionError(f"{name} is not valid JSON")

    for path in record.run_dir.rglob("*.json"):
        json.loads(path.read_text(), parse_constant=refuse)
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
    assert "walker initialization: optimized; sampler flags: warn" in out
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


def test_the_report_tells_of_a_fit_that_one_optimizer_run_found(first_run, monkeypatch):
    record, _, _ = first_run
    metadata = copy.deepcopy(record.emulator.metadata())
    fits = metadata["gaussian_processes"]
    for gp in fits:
        gp["optimizer_runs"] = [{"negative_log_marginal_likelihood": value} for value in (1.0, 1.05, 9.0)]
    monkeypatch.setattr(record.emulator, "metadata", lambda: metadata)
    assert "only one optimizer run" not in "\n".join(_section_emulator(record))
    fits[1]["optimizer_runs"][1]["negative_log_marginal_likelihood"] = 1.5
    text = "\n".join(_section_emulator(record))
    assert "for 1 of the 3 components (2) only one optimizer run reached the best hyperparameters found" in text
    assert "seldom means that a much better fit was missed" in text


def test_the_report_tells_of_optima_behind_a_dip(first_run):
    info = dict(first_run[0].inference.diagnostics["initialization"])
    assert info["method"] == "optimized" and info["separate_optima"] == []
    assert "behind a dip" not in _describe_initialization(info)
    shares = [{"share_of_samples": 0.033, "expected_share_of_samples": 0.031}]
    text = _describe_initialization({**info, "separate_optima": shares})
    assert "behind a dip" in text and "3.3% of the samples" in text and "about 3.1%" in text
    del info["separate_optima"]  # a run of an earlier version
    assert "near the best posterior optimum" in _describe_initialization(info)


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


# --------------------------------------------------------------------------- reports


def test_json_text_writes_no_number_that_json_lacks():
    data = {"a": float("nan"), "b": [np.inf, -np.inf, 1.5], "c": np.array([1.0, np.nan]), "d": np.float64("inf"),
            "e": (np.int64(3), np.bool_(True)), "f": Path("x"), "g": None}
    text = json_text(data, default=str)
    assert text.endswith("}\n")
    assert json.loads(text) == {"a": None, "b": [None, None, 1.5], "c": [1.0, None], "d": None, "e": [3, True],
                                "f": "x", "g": None}
    assert json.loads(json_text({"a": object()}, default=lambda value: float("nan"))) == {"a": None}


def test_names_stay_in_their_cell_of_a_table():
    table = markdown_table(pd.DataFrame({"observable": ["dN/d|eta|", "<pT>"], "0.2 < |y| < 1": ["<0.01", 1.0]}))
    assert table.splitlines() == [r"| observable | 0.2 < \|y\| < 1 |", "| --- | --- |", r"| dN/d\|eta\| | <0.01 |",
                                  r"| \<pT> | 1 |"]


def test_the_summary_says_when_the_emulator_covariance_is_left_out(first_run, tmp_path):
    record, _, _ = first_run
    texts = {}
    for uncertainty in (True, False):
        changed = copy.copy(record)
        changed.run_dir = tmp_path
        likelihood = record.config.likelihood.model_copy(update={"emulator_uncertainty": uncertainty,
                                                                 "emulator_inflation": 1.0})
        changed.config = record.config.model_copy(update={"likelihood": likelihood})
        texts[uncertainty] = write_summary(changed).read_text()
    assert "C_measurement + C_emulator(theta)" in texts[True] and "parameter and emulator uncertainty" in texts[True]
    assert "multiplies the emulator covariance" in texts[True]
    for claim in ("C_measurement + C_emulator(theta)", "parameter and emulator uncertainty",
                  "multiplies the emulator covariance"):
        assert claim not in texts[False]
    assert "the emulator mean is taken as exact" in texts[False] and "the parameter uncertainty only" in texts[False]


@pytest.fixture(scope="module")
def one_parameter_run(tmp_path_factory):
    """One parameter with a truth, two observables and both components kept, second-order indices asked for."""
    work = tmp_path_factory.mktemp("one_parameter")
    x = (np.arange(16) + 0.5) / 16
    values = {"flow": 1 + np.sin(2 * x), "size": 3 - x**2}
    files = {
        "parameters.yaml": yaml.safe_dump({"schema_version": 1, "parameters": [
            {"name": "eta", "label": "eta", "unit": "none",
             "prior": {"distribution": "uniform", "minimum": 0.0, "maximum": 1.0}}]}),
        "truth.yaml": yaml.safe_dump({"schema_version": 1, "parameters": {"eta": 0.4}}),
        "design.csv": "design_id,eta\n" + "".join(f"d{i:02d},{v}\n" for i, v in enumerate(x)),
        "observables.csv": "observable_id,label,unit,group,x\n" + "".join(f"{o},{o},none,g,0\n" for o in values),
        "simulations.csv": "design_id,observable_id,value\n" + "".join(
            f"d{i:02d},{o},{v[i]!r}\n" for i in range(len(x)) for o, v in
            ((o, [float(a) for a in v]) for o, v in values.items())),
        "measurements.csv": "observable_id,value,standard_error\n"
        f"flow,{1 + np.sin(0.8)},0.03\nsize,{3 - 0.16},0.03\n",
    }
    for name, text in files.items():
        (work / name).write_text(text)
    config = _small_budget(shutil.copy(EXAMPLE / "config.yaml", work / "config.yaml"), work / "results")

    def change(config):
        config["emulator"]["settings"]["pca_components"] = 2
        config["sensitivity"] = {"samples": 64, "bootstrap": 10, "second_order": True}

    edit_yaml(config, change)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_analysis(config)


def test_a_run_with_one_parameter_and_a_truth(one_parameter_run):
    record = one_parameter_run
    assert record.status == "completed"
    assert (record.run_dir / "figures" / "corner.png").is_file()
    table = pd.read_csv(record.run_dir / "sensitivity" / "sobol_second_order.csv")
    assert len(table) == 0 and {"parameter_1", "parameter_2", "S2"} <= set(table.columns)


def test_no_truncation_ratio_when_every_component_is_kept(one_parameter_run):
    metrics = one_parameter_run.validation.metrics
    assert metrics["truncation"]["energy_ratio"] is None
    assert not any("truncation" in message for message in metrics["warnings"])
    summary = (one_parameter_run.run_dir / "summary.md").read_text()
    assert "PCA truncation: n/a (every component is kept)" in summary and "nan" not in summary


# --------------------------------------------------------------------------- places, provenance, the command line


@pytest.mark.parametrize("command", ["run", "closure", "sensitivity", "compare-emulators"])
def test_a_place_that_cannot_be_written_is_a_clear_error(example_dir, tmp_path, capsys, command):
    (tmp_path / "file").write_text("")  # stands in the way, also for root
    assert main([command, str(example_dir / "config.yaml"), "--output-root", str(tmp_path / "file" / "results")]) == 2
    assert "choose another place with --output-root" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_repository_of_another_project_is_not_the_code_revision(tmp_path, monkeypatch):
    """BPK installed in an environment inside the repository of an analysis."""
    import subprocess

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=x", "-c", "user.email=x@example.org", *args],
                       check=True, capture_output=True)

    package = tmp_path / ".venv" / "bayesian_pocketknife"
    package.mkdir(parents=True)
    (package / "runner.py").write_text("")
    (tmp_path / "analysis.py").write_text("")
    git("init")
    git("add", "analysis.py")
    git("commit", "-m", "an analysis")
    monkeypatch.setattr(runner, "__file__", str(package / "runner.py"))
    assert runner.code_revision() == {"available": False, "reason": "package source is not in a git clone"}
    git("add", "-f", ".venv")
    git("commit", "-m", "and now a clone")
    assert runner.code_revision()["available"]


def test_a_run_leaves_the_loggers_level_alone(first_run, tmp_path):
    import logging

    _, config, _ = first_run
    logger = logging.getLogger("bayesian_pocketknife")
    before = logger.level
    try:
        for level in (logging.NOTSET, logging.ERROR, logging.DEBUG):
            logger.setLevel(level)
            with runner._logging_to(tmp_path):
                assert logger.isEnabledFor(logging.INFO)
                logger.info("at level %s", level)
            assert logger.level == level
    finally:
        logger.setLevel(before)
    assert len((tmp_path / "run.log").read_text().splitlines()) == 3


def _bpk(code: str, **environment):
    """``code`` in a new Python, whose logging and encoding are its own."""
    import os
    import subprocess
    import sys

    return subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "OPENBLAS_NUM_THREADS": "1", **environment})


def test_the_command_shows_only_warnings_of_other_libraries():
    done = _bpk("""
import logging
from bayesian_pocketknife import cli, runner

def check(path):
    logging.getLogger("GP").info("one of three lines per fit")
    logging.getLogger("GP").warning("a warning of GPy")
    logging.getLogger("bayesian_pocketknife").info("progress")
    raise KeyboardInterrupt

runner.check_inputs = check
raise SystemExit(cli.main(["validate", "config.yaml"]))
""")
    assert done.returncode == 4, done.stderr
    assert "a warning of GPy" in done.stderr and "progress" in done.stderr and "three lines" not in done.stderr
    assert "interrupted before anything was written" in done.stderr and "Traceback" not in done.stderr


def test_a_run_in_a_terminal_without_unicode(first_run, tmp_path):
    """The summary could not be written after all the sampling, and `validate` could not print the names."""
    import locale

    _, config, _ = first_run
    example = tmp_path / "example"
    shutil.copytree(config.parent, example)
    text = (example / "observables.csv").read_text(encoding="utf-8")
    (example / "observables.csv").write_text(text.replace(",curve,", ",\u27e8pT\u27e9,"), encoding="utf-8")
    parameters = (example / "parameters.yaml").read_text(encoding="utf-8")
    assert "theta_1" in parameters and locale
    edit_yaml(example / "config.yaml", lambda c: (c["run"].update(output_root=str(tmp_path / "results")),
                                                  c["validation"].update(cross_validation_folds=None)))
    done = _bpk(f"""
import locale
from bayesian_pocketknife.cli import main
assert "UTF" not in locale.getpreferredencoding(False).upper(), locale.getpreferredencoding(False)
raise SystemExit(main(["run", {str(example / 'config.yaml')!r}]))
""", LC_ALL="C", PYTHONCOERCECLOCALE="0", PYTHONUTF8="0", PYTHONIOENCODING="ascii")
    assert done.returncode == 0, done.stderr[-2000:]
    (run_dir,) = (tmp_path / "results" / "synthetic_example").iterdir()
    assert "\u27e8pT\u27e9" in (run_dir / "summary.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- figures


def test_figures_with_a_label_that_matplotlib_cannot_draw(first_run, tmp_path):
    r"""\textrm is LaTeX that Matplotlib's formulas lack: the figures are drawn with the label as it is written."""
    _, config, _ = first_run
    example = tmp_path / "example"
    shutil.copytree(config.parent, example)
    parameters = yaml.safe_load((example / "parameters.yaml").read_text())
    parameters["parameters"][0]["label"] = r"$\tau_{\textrm{fs}}$"
    (example / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    edit_yaml(example / "config.yaml", lambda c: (c["run"].update(output_root=str(tmp_path / "results")),
                                                  c["validation"].update(cross_validation_folds=None)))
    record = run_analysis(example / "config.yaml")
    assert record.status == "completed" and {"corner.png", "trace.png"} <= set(record.figures)
    said = [w["message"] for w in record.warnings if "Matplotlib could not draw" in w["message"]]
    assert said and all("shown as they are written" in m for m in said)


def test_a_notebooks_own_figures_stay_open(first_run, tmp_path):
    """BPK chose pyplot's file-only back end and closed every open figure."""
    import matplotlib
    import matplotlib.pyplot as plt

    from bayesian_pocketknife.report import make_figures

    record, _, _ = first_run
    before = matplotlib.get_backend()
    own = plt.figure()
    try:
        copied = copy.copy(record)
        copied.run_dir = tmp_path
        assert "corner.png" in make_figures(copied)
        assert plt.get_fignums() == [own.number] and matplotlib.get_backend() == before
    finally:
        plt.close(own)


@pytest.mark.parametrize("value, sd, least, expected", [
    (172.539, 0.254, 3, "172.54"), (1869.66, 0.05, 4, "1869.660"), (1.0350, 0.0058, 3, "1.0350"), (0.123456, 0.2, 4, "0.1235"),
    (12345.678, 300.0, 4, "12350"), (0.0, 0.1, 4, "0"), (1.5, 0.0, 4, "1.5"), (1.5, float("nan"), 4, "1.5")])
def test_a_value_is_printed_with_the_digits_its_sd_needs(value, sd, least, expected):
    from bayesian_pocketknife.report import _with_sd

    assert float(_with_sd(value, sd, least)) == pytest.approx(float(expected), abs=1e-12)


@pytest.mark.parametrize("x, digits, expected", [
    (0.05, 2, "0.050"), (0.0333, 2, "0.033"), (1234.6, 4, "1235"), (1234.6, 2, "1235"), (-2.5, 2, "-2.5"), (0.0, 3, "0"),
    (1.234e-5, 2, r"1.2 \times 10^{-5}"), (-3e7, 3, r"-3.00 \times 10^{7}")])
def test_the_numbers_of_a_corner_title(x, digits, expected):
    from bayesian_pocketknife.report import _math_number

    assert _math_number(x, digits) == expected


def test_a_narrow_posterior_far_from_zero_is_readable(example_dir, tmp_path, monkeypatch):
    """Four digits of theta_1 = 1000.35 +- 0.02: the mean, all quantiles and the truth read 1000."""
    from bayesian_pocketknife import report

    design = pd.read_csv(example_dir / "design.csv")
    design.assign(theta_1=design["theta_1"] + 1000).to_csv(example_dir / "design.csv", index=False)

    def shift(c):
        for name in ("minimum", "maximum"):
            c["parameters"][0]["prior"][name] += 1000
    edit_yaml(example_dir / "parameters.yaml", shift)
    edit_yaml(example_dir / "truth.yaml", lambda c: c["parameters"].update(theta_1=c["parameters"]["theta_1"] + 1000))

    def quick(c):
        c["run"]["output_root"] = str(tmp_path / "results")
        c["inference"]["settings"].update(nsteps=400, discard=100)
        c["sensitivity"] = {"enabled": False}
        c["validation"]["cross_validation_folds"] = None
    edit_yaml(example_dir / "config.yaml", quick)
    drawings = {}
    original = report.save
    monkeypatch.setattr(report, "save", lambda fig, path: drawings.update({path.name: fig}) or original(fig, path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = run_analysis(example_dir / "config.yaml")
    row = record.inference.summary_table().set_index("parameter").loc["theta_1"]
    [line] = [ln for ln in (record.run_dir / "summary.md").read_text().split("### Posterior")[1].splitlines()
              if ln.startswith("| theta_1 |")]
    printed = [float(cell) for cell in line.strip("| ").split(" | ")[1:7]]
    exact = [*row[["mean", "sd", "q025", "q500", "q975"]], 1000.35]
    np.testing.assert_allclose(printed, exact, atol=0.05 * row["sd"])
    title = drawings["corner.png"].axes[0].get_title()
    assert title.startswith("theta_1 = ") and f"{row['q500']:.2f}" in title


def test_corner_titles_of_a_single_parameter(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bayesian_pocketknife import report

    x = np.random.default_rng(0).normal(172.539, 0.254, size=(5000, 1))
    parameter = SimpleNamespace(name="m_top", label="m_top", unit="GeV")
    dataset = SimpleNamespace(n_parameter=1, parameters=(parameter,), parameter_names=("m_top",), truth=None,
                              truth_vector=lambda: np.array([172.5]))
    record = SimpleNamespace(dataset=dataset, inference=SimpleNamespace(flat_samples=lambda: x))
    drawings = []
    monkeypatch.setattr(report, "save", lambda fig, path: drawings.append(fig))
    report.plot_corner(record, tmp_path / "corner.png")
    assert drawings[0].axes[0].get_title().startswith("m_top = ${172.5")
    drawings[0].savefig(tmp_path / "corner.png")
