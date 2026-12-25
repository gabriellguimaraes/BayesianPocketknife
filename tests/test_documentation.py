"""The documentation agrees with the code: links, configuration snippets, commands, Python examples and versions, and
the output files and Python names that every 1.x version keeps."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import re
import shlex
import shutil
import textwrap
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

import bayesian_pocketknife as bpk
from bayesian_pocketknife.cli import build_parser
from bayesian_pocketknife.config import config_from_mapping
from bayesian_pocketknife.data import _ParameterFile

from .conftest import EXAMPLE, ROOT, edit_yaml

MANUAL = sorted((ROOT / "manual").glob("*.md"))
PAGES = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "AGENT_GUIDE.md", *MANUAL,
         *sorted((ROOT / "examples").glob("*/README.md")), ROOT / "tests" / "compatibility" / "README.md"]


def name(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def blocks(path: Path, language: str) -> list[str]:
    """The page's code blocks of a language, without the indentation of the list they may be in."""
    found = re.findall(rf"^( *)```{language}\n(.*?)^\1```", path.read_text(encoding="utf-8"), re.M | re.S)
    return [textwrap.dedent(text) for _, text in found]


def anchors(path: Path) -> set[str]:
    """The names GitHub gives the page's headings."""
    text = re.sub(r"^( *)```.*?^\1```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    seen: dict[str, int] = {}
    out = set()
    for heading in re.findall(r"^#+ +(.*?) *$", text, re.M):
        heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).lower()
        anchor = re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")
        out.add(anchor + (f"-{seen[anchor]}" if anchor in seen else ""))
        seen[anchor] = seen.get(anchor, 0) + 1
    return out


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_links(page):
    text = re.sub(r"^( *)```.*?^\1```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        file, _, anchor = target.partition("#")
        path = (page.parent / file).resolve() if file else page
        if not path.exists() or (anchor and anchor not in anchors(path)):
            broken.append(target)
    assert not broken


def test_the_readme_lists_every_page():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    table = text[text.index("## Documentation"):text.index("## Compatibility")]
    assert sorted(re.findall(r"\(manual/(\w+\.md)\)", table)) == [page.name for page in MANUAL]


# --------------------------------------------------------------------------- configuration snippets


def merged(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


SNIPPETS = [(page, i, text) for page in [ROOT / "README.md", ROOT / "AGENT_GUIDE.md", *MANUAL]
            for i, text in enumerate(blocks(page, "yaml"))]


@pytest.mark.parametrize("page, number, text", SNIPPETS, ids=[f"{name(p)}-{i}" for p, i, _ in SNIPPETS])
def test_configuration_snippets(page, number, text, tmp_path):
    """Each is a parameter file, a truth file, or valid once added to the README's complete configuration."""
    snippet = yaml.safe_load(text)
    if isinstance(snippet.get("parameters"), list):
        _ParameterFile.model_validate(snippet)
    elif "parameters" in snippet:
        assert set(snippet) == {"schema_version", "parameters"} and all(
            isinstance(value, float | int) for value in snippet["parameters"].values())
    else:
        complete = yaml.safe_load(blocks(ROOT / "README.md", "yaml")[0])
        config_from_mapping(merged(complete, snippet), tmp_path)


# --------------------------------------------------------------------------- commands


def subcommands() -> dict[str, argparse.ArgumentParser]:
    parser = build_parser()
    return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices


def test_every_command_and_option_is_documented():
    text = (ROOT / "manual" / "running.md").read_text(encoding="utf-8")
    table = text[text.index("## Commands"):text.index("`CONFIG` is the path")]
    for command, parser in subcommands().items():
        rows = [row for row in table.splitlines() if row.startswith(f"| `bpk {command} ")]
        assert rows, command
        options = {o for action in parser._actions for o in action.option_strings if o.startswith("--")} - {"--help"}
        assert set(re.findall(r"--[a-z-]+", " ".join(rows))) == options, command


def test_the_commands_shown_are_valid():
    parser = build_parser()
    shown = 0
    for page in PAGES:
        for block in blocks(page, "bash"):
            for line in block.splitlines():
                line = re.sub(r"<[^>]*>", "x", line)  # <run directory>
                words = shlex.split(line, comments=True)
                program = next((i for i, w in enumerate(words) if Path(w).name == "bpk"), None)
                if program is None or words[program + 1] == "--version":
                    continue
                parser.parse_args(words[program + 1:])  # exits if it is not valid
                shown += 1
    assert shown > 20


# --------------------------------------------------------------------------- Python


def documented_functions() -> dict[str, str]:
    """The commands as functions, with their arguments as documented."""
    text = (ROOT / "manual" / "python_api.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^\| `(\w+)\((.*?)\)` \|", text[:text.index("## Step by step")], re.M))


def test_python_functions_have_the_documented_arguments():
    documented = documented_functions()
    assert len(documented) == 6
    for function, arguments in documented.items():
        signature = [f"{p.name}" + ("" if p.default is p.empty else f"={p.default!r}")
                     for p in inspect.signature(getattr(bpk, function)).parameters.values()]
        assert ", ".join(signature) == arguments, function


def test_calls_have_the_arguments_of_the_code():
    """The calls that the page mentions in its text; those of its examples are run."""
    text = (ROOT / "manual" / "python_api.md").read_text(encoding="utf-8").replace("\n", " ")
    text = re.sub(r"```.*?```", "", text)
    holders = [bpk, bpk.PCAGPEmulator, bpk.Problem, bpk.SamplerResult, bpk.PosteriorPredictive, bpk.Dataset]
    checked = 0
    for name, given in re.findall(r"`(?:\w+\.)?(\w+)\(([^`]*)\)`", text):
        found = [inspect.signature(getattr(holder, name)) for holder in holders if hasattr(holder, name)]
        assert found, name
        names = re.findall(r"(\w+)(?:=[^,]+)?(?:, |$)", given)
        accepted = [[p for p in signature.parameters if p != "self"] for signature in found]
        assert any([p for p in parameters if p in names] == names for parameters in accepted), f"{name}({given})"
        checked += bool(names)
    assert checked > 12


def test_python_names_exist():
    """Every name of the package that the page mentions, and the attributes of its results."""
    text = (ROOT / "manual" / "python_api.md").read_text(encoding="utf-8")
    assert {n for n in re.findall(r"bpk\.(\w+)", text) if not hasattr(bpk, n)} == set()
    for error in re.findall(r"`(\w+(?:Error|Interrupted|Warning))`", text):
        assert error in bpk.__all__ or error in ("KeyboardInterrupt", "ValueError"), error
    assert {n for n in bpk.__all__ if not hasattr(bpk, n)} == set()


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> Path:
    """A folder with the synthetic example at a small budget, where the documentation expects it."""
    work = tmp_path_factory.mktemp("documentation")
    example = work / "examples" / "synthetic"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))

    def change(config):
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=150, discard=50)
        config["predictions"] = {"posterior_draws": 50}
        config["sensitivity"] = {"samples": 64, "emulator_draws": 5, "draw_samples": 32, "constraint_points": 20}

    edit_yaml(example / "config.yaml", change)
    return work


def test_python_examples_run(small, monkeypatch):
    monkeypatch.chdir(small)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    code = blocks(ROOT / "manual" / "python_api.md", "python")
    assert len(code) == 3
    for text in code:
        text = re.sub(r"nsteps=\d+, discard=\d+", "nsteps=100, discard=20", text).replace("nsteps=10000", "nsteps=200")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(text, "python_api.md", "exec"), {"__name__": "example"})


def test_noise_files_written_as_documented(tmp_path, monkeypatch):
    """The snippets of manual/training_noise.md that write the HDF5 files."""
    monkeypatch.chdir(tmp_path)
    n, m = 4, 3
    rng = np.random.default_rng(0)
    root = rng.normal(size=(n * m, n * m))
    names = {"np": np, "h5py": h5py, "n": n, "m": m, "C": root @ root.T,
             "design_ids": [f"d{i}" for i in range(n)], "observable_ids": [f"o{i}" for i in range(m)],
             "replicates": rng.normal(size=(n, m, 5))}
    for text in blocks(ROOT / "manual" / "training_noise.md", "python"):
        exec(compile(text, "training_noise.md", "exec"), names)
    np.testing.assert_allclose(names["factor"].reshape(n * m, -1) @ names["factor"].reshape(n * m, -1).T, names["C"])


# --------------------------------------------------------------------------- outputs

QUANTILES = ["q025", "q050", "q160", "q500", "q840", "q950", "q975"]
#: The files, columns and keys (dotted; <name>: one per parameter) that every 1.x version writes.  Add to these lists,
#: never remove or rename.
COMMON = {
    "status.json": ["status", "failed_stage", "error", "warnings", "timings_seconds", "study"],
    "summary.md": [],
    "run.log": [],
    "figures/": [],
    "config/original.yaml": [],
    "config/resolved.yaml": [],
    "inputs/": [],
    "data/ordering.json": ["parameters", "observables", "design_ids"],
    "data/observables.csv": [],
    "provenance.json": ["inputs", "packages", "seeds", "command", "python", "platform"],
}
RUN = {
    "inference/posterior_samples.csv": ["<name>", "log_prob", "log_likelihood", "step", "walker"],
    "inference/posterior_summary.csv": ["parameter", "mean", "sd", *QUANTILES, "truth", "truth_percentile",
                                        "truth_in_68", "truth_in_95"],
    "inference/diagnostics.json": ["flags", "effective_sample_size", "autocorrelation_time", "acceptance_fraction",
                                   "walker_log_posterior_gap", "initialization"],
    "inference/settings.json": [],
    "inference/extrapolation.json": ["fraction_outside_training_bounds"],
    "inference/closure.json": ["hpd_level_of_truth", "inside_95_hpd"],
    "inference/chain.h5": [],
    "predictions/posterior_predictive.csv": ["observable_id", "level", "mean", "sd", *QUANTILES, "measured",
                                             "measurement_sd"],
    "predictions/posterior_predictive_draws.npz": ["parameters", "emulator_mean", "latent", "replicate",
                                                   "observable_ids"],
    "emulator/": [],
    "emulator_validation/": [],
    "coverage.json": ["prior_fraction_far_from_design"],
    "validation/metrics.json": [
        "marginal.rms_z", "retained_components.ratio", "retained_components.verdict", "truncation.energy_ratio",
        "error_vs_measurement.mean_chi2_per_observable", "cross_validation.likelihood_chi2_per_observable",
        "cross_validation.excess_z", "cross_validation.emulator_inflation.factor",
        "cross_validation.emulator_inflation.factor_se", "cross_validation.emulator_inflation.applied", "warnings"],
    "validation/split.csv": ["design_id", "subset"],
    "validation/predictions.csv": ["design_id", "observable_id", "simulated", "simulated_se", "predicted_mean",
                                   "predicted_sd", "z"],
    "validation/metrics_by_observable.csv": ["observable_id", "rmse", "rmse_over_training_sd",
                                             "rmse_over_measurement_sd", "mean_predicted_sd", "rms_z"],
    "validation/cross_validation.csv": ["design_id", "fold", "likelihood_chi2_per_observable"],
}
SENSITIVITY = {
    "sensitivity/sobol_indices.csv": ["kind", "output", "parameter", "S1", "ST", "S1_conf", "ST_conf", "S1_draws_low",
                                      "S1_draws_high", "ST_draws_low", "ST_draws_high"],
    "sensitivity/constraints.csv": ["kind", "unit", "subset", "parameter", "method", "sd", "sd_over_prior_sd",
                                    "sd_over_sd_all"],
    "sensitivity/derivatives.csv": ["observable_id", "parameter", "response", "response_spread"],
    "sensitivity/observables.csv": ["observable_id", "prior_sd_over_measurement_sd", "emulator_variance_share"],
    "sensitivity/sobol_bounds.csv": ["parameter", "lower", "upper", "clipped_fraction"],
}
CLOSURE = {
    "closure/calibration.json": ["quantities", "binomial_band_95", "n_mocks", "effective_mocks",
                                 "mocks_with_sampler_flags", "flags", "linear"],
    "closure/mocks.csv": ["mock", "design_id", "fold", "truth_<name>", "mean_<name>", "sd_<name>", "quantile_<name>",
                          "hpd_level", "prior_weight", "emulator_inflation", "n_flags", "flags", "tau_max",
                          "walker_gap_max", "acceptance_mean"],
    "closure/folds.csv": ["design_id", "fold", "inside_prior", "mock"],
}
#: Written only with an option; the tests of that option read them.
CONDITIONAL = {
    "closure/validation_check.json": ["joint.factor", "joint.factor_interval", "applied_factor"],
    "closure/validation_points.csv": [], "closure/held_out_banks.json": [], "closure/emulator_inflation.json": [],
    "closure/ignored_shared_noise_error.json": [],
}
COMPARISON = {
    "emulators.csv": ["emulator", "error", "noise", "stated_error", "factor_needed", "factor_joint",
                      "factor_joint_low", "factor_joint_high", "components", "fit_seconds", "predict_milliseconds",
                      "failed"],
    "comparison.json": [],
    "figures/emulators.png": [],
}
#: By command; the lists of a run also hold for `bpk resume`.
OUTPUTS = {
    "run": {**COMMON, **RUN, **SENSITIVITY},
    "closure": {**COMMON, **CLOSURE, **CONDITIONAL},
    "sensitivity": {**COMMON, "emulator/": [], **SENSITIVITY},
    "compare-emulators": {**COMMON, **COMPARISON},
}


def names_in(path: Path) -> set[str]:
    """The columns of a table, or the keys of a JSON file or an archive of arrays (dotted where nested)."""
    if path.suffix == ".csv":
        return set(pd.read_csv(path, nrows=0).columns)
    if path.suffix == ".npz":
        return set(np.load(path).files)
    found = set()

    def walk(value, prefix=""):
        if isinstance(value, dict):
            for key, item in value.items():
                found.add(prefix + key)
                walk(item, f"{prefix}{key}.")

    walk(json.loads(path.read_text()))
    return found


def missing(run_dir: Path, promised: dict[str, list[str]]) -> list[str]:
    """The promised files, columns and keys that a run directory does not have."""
    parameters = json.loads((run_dir / "data" / "ordering.json").read_text())["parameters"]
    out = [file for file in promised if not (run_dir / file).exists()]
    for file, names in promised.items():
        if names and file not in out:
            found = names_in(run_dir / file)
            out += [f"{file}: {n}" for n in names if not {n.replace("<name>", p) for p in parameters} <= found]
    return out


def test_the_documented_outputs_are_the_promised_ones():
    text = (ROOT / "manual" / "outputs.md").read_text(encoding="utf-8")
    promised = {file: names for files in OUTPUTS.values() for file, names in files.items()}
    in_tables = {n for cell in re.findall(r"^\| ([^|]*) \|", text, re.M) for n in re.findall(r"`([^`]+)`", cell)
                 if re.search(r"/$|\.\w+$", n) and not n.startswith(("<", "bpk", *promised["validation/metrics.json"]))}
    assert in_tables == set(promised)
    code = set(re.findall(r"`([^`]+)`", text))
    undocumented = [f"{file}: {n}" for file, names in promised.items() for n in names
                    if n not in code and n != "<name>"]
    assert not undocumented


@pytest.fixture(scope="module")
def finished(small):
    """A run, a closure study and a comparison of emulators, at a small budget."""
    config = small / "examples" / "synthetic" / "config.yaml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (bpk.run_analysis(config, output_root=small / "run"),
                bpk.run_closure(config, output_root=small / "run", mocks=4),
                bpk.run_comparison(config, output_root=small / "run"))


@pytest.mark.slow
def test_a_run_writes_the_promised_outputs(finished):
    record, study, comparison = finished
    assert missing(record.run_dir, OUTPUTS["run"]) == []
    assert missing(study.run_dir, OUTPUTS["closure"]) == list(CONDITIONAL)
    quantities = json.loads((study.run_dir / "closure" / "calibration.json").read_text())["quantities"]
    assert set(quantities) == {*record.dataset.parameter_names, "joint"}
    for quantity, entry in quantities.items():
        assert {"coverage", "uniformity_p_value", "verdict"} <= set(entry)
        assert quantity == "joint" or "mean_standardized_bias" in entry
    assert missing(comparison.run_dir, OUTPUTS["compare-emulators"]) == []


@pytest.mark.slow
def test_results_have_the_documented_attributes(finished):
    record, study, comparison = finished
    text = (ROOT / "manual" / "python_api.md").read_text(encoding="utf-8")

    def table(after: str) -> list[str]:
        """The names in the first column of the table that follows this text."""
        rows = text[text.index(after):].split("\n\n")[1].splitlines()[2:]
        return [n for row in rows for n in re.findall(r"`(\w+)", row.split("|")[1])]

    attributes = table("They return a record of the run")
    assert len(attributes) == 11 and all(hasattr(record, n) for n in attributes)
    samples = table("(`bpk.SamplerResult`)")
    assert len(samples) == 7 and all(hasattr(record.inference, n) for n in samples)
    assert {"flags", "effective_sample_size"} <= set(record.inference.diagnostics)
    inputs = text[text.index("- **`load_dataset`**"):text.index("- **`make_emulator`**")]
    names = set(re.findall(r"`(\w+)", inputs)) - {"load_dataset"}
    assert len(names) == 11 and all(hasattr(record.dataset, n) for n in names)
    assert record.dataset.simulation_noise_factor is None

    assert list(record.predictive.summary_table().columns) == RUN["predictions/posterior_predictive.csv"]
    assert set(record.predictive.draws) == {"emulator_mean", "latent", "replicate"}
    assert record.validation.metrics and len(record.validation.by_observable) == 9
    assert len(record.validation.cross_validation) == 50
    assert len(record.sensitivity.constraints) and len(record.sensitivity.responses)
    assert len(record.sensitivity.sobol.indices)
    assert len(study.mocks) == 4 and study.calibration["n_mocks"] == 4
    assert len(comparison.comparison.table) >= 4


# --------------------------------------------------------------------------- versions


def test_versions_agree():
    version = bpk.__version__
    pyproject, citation, changelog, readme, guide = ((ROOT / name).read_text(encoding="utf-8") for name in (
        "pyproject.toml", "CITATION.cff", "CHANGELOG.md", "README.md", "AGENT_GUIDE.md"))
    citation = yaml.safe_load(citation)
    assert f'\nversion = "{version}"\n' in pyproject
    assert str(citation["version"]) == version
    assert f"\n## {version} ({citation['date-released']})\n" in changelog
    assert f"\nVersion {version}. " in guide and f"# bpk {version}\n" in guide
    for page in (readme, guide):  # the released version that their pip commands install
        assert set(re.findall(r"@v(\d+\.\d+\.\d+)", page)) == {version}
