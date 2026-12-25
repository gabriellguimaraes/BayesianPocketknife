"""Every 1.x version keeps what the earlier ones promised: tests/compatibility/README.md explains the stored folders.

``python -m tests.test_compatibility v1.1`` writes ``promises.json`` and ``results.json`` of a new folder.
"""

from __future__ import annotations

import inspect
import json
import os
import runpy
import shlex
import shutil
import sys
import tempfile
import warnings
from collections.abc import Iterable
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

import bayesian_pocketknife as bpk
from bayesian_pocketknife.cli import main
from bayesian_pocketknife.config import SETTINGS_CLASSES

from .test_documentation import OUTPUTS, documented_functions, missing, subcommands
from .test_master_config import choices, configuration_options, constraints, options, parameter_file_options

STORED = Path(__file__).resolve().parent / "compatibility"
VERSIONS = sorted((folder.name for folder in STORED.glob("v*")), key=lambda v: [int(n) for n in v[1:].split(".")])
#: How far a posterior may be from the stored one: its mean in stored sds, and the ratio of the sds. The chains are
#: short: another random seed changes them by up to half of this.
MEAN, SD = 0.25, 1.25
LIBRARIES = {"gpy": "GPy", "surmise": "surmise", "emukit": "emukit"}  # needed by the configurations of these names


def read(version: str, file: str) -> dict:
    text = (STORED / version / file).read_text(encoding="utf-8")
    return json.loads(text) if file.endswith(".json") else yaml.safe_load(text)


# --------------------------------------------------------------------------- what is promised


def table(fields: Iterable[tuple[str, FieldInfo]]) -> dict[str, dict]:
    """Each option: required or its default, its choices, and the limits of its values."""
    out = {}
    for path, field in fields:
        entry = {"required": True} if field.is_required() else {
            "default": to_jsonable_python(field.get_default(call_default_factory=True))}
        limits = {name: getattr(limit, name) for limit in constraints(field)
                  for name in ("ge", "gt", "le", "lt", "min_length", "max_length", "pattern")
                  if getattr(limit, name, None) is not None}
        out[path] = {**entry, **({"choices": found} if (found := choices(field.annotation)) else {}),
                     **({"limits": limits} if limits else {})}
    return out


def arguments(function: str) -> str:
    parameters = inspect.signature(getattr(bpk, function)).parameters.values()
    return ", ".join(p.name if p.default is p.empty else f"{p.name}={p.default!r}" for p in parameters)


def promises() -> dict[str, dict]:
    """What the code promises now."""
    return {
        "options": {
            "configuration": table(configuration_options().items()),
            **{f"emulator.settings of {backend}": table(options(settings))
               for backend, settings in SETTINGS_CLASSES.items() if backend != "sklearn"},
            "parameter file": table(parameter_file_options().items())},
        "commands": {command: sorted({o for action in parser._actions for o in action.option_strings
                                      if o.startswith("--")} - {"--help"})
                     for command, parser in subcommands().items()},
        "outputs": OUTPUTS,
        "python": {function: arguments(function) for function in documented_functions()},
    }


def kept(old, new) -> bool:
    """Whether a default is the same, apart from options that were added to a section."""
    if isinstance(old, dict) and isinstance(new, dict):
        return all(key in new and kept(value, new[key]) for key, value in old.items())
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(map(kept, old, new))
    return old == new


def tighter(new: dict, old: dict) -> bool:
    """Whether the new limits refuse a value that the old ones allow."""
    def lower(x):
        return max((x.get("ge", -float("inf")), 0), (x.get("gt", -float("inf")), 1), (x.get("min_length", 0), 0))

    def upper(x):
        return min((x.get("le", float("inf")), 1), (x.get("lt", float("inf")), 0),
                   (x.get("max_length", float("inf")), 1))

    return lower(new) > lower(old) or upper(new) < upper(old) or new.get("pattern") not in (None, old.get("pattern"))


def broken(old: dict[str, dict], new: dict[str, dict]) -> list[str]:
    """The promises of a stored version that no longer hold."""
    problems = []
    for file, stored in old["options"].items():
        now = new["options"][file]
        for path, option in stored.items():
            if path not in now:
                problems.append(f"{file}: {path} is gone")
                continue
            found = now[path]
            if "default" in option and not ("default" in found and kept(option["default"], found["default"])):
                problems.append(f"{file}: {path} had the default {option['default']!r}, now {found}")
            if lost := [c for c in option.get("choices", []) if c not in found.get("choices", [])]:
                problems.append(f"{file}: {path} no longer has the choice(s) {lost}")
            if tighter(found.get("limits", {}), option.get("limits", {})):
                problems.append(f"{file}: {path} had the limits {option.get('limits')}, now {found['limits']}")
        problems += [f"{file}: {path} is new and required" for path, option in now.items()
                     if path not in stored and "required" in option and path.rpartition(".")[0] in ("", *stored)]
    for command, stored in old["commands"].items():
        problems += [f"bpk {command} no longer has {o}" for o in stored if o not in new["commands"].get(command, [])]
    for command, stored in old["outputs"].items():
        now = new["outputs"].get(command, {})
        problems += [f"bpk {command} no longer promises {file} {name}" for file, names in stored.items()
                     for name in ["", *names] if file not in now or name not in ["", *now[file]]]
    for function, stored in old["python"].items():
        found = arguments(function) if hasattr(bpk, function) else None
        if found is None or not (found + ", ").startswith(stored + ", ") or not all(
                "=" in added for added in found[len(stored) + 2:].split(", ") if added):
            problems.append(f"bpk.{function} had the arguments ({stored}), now ({found})")
    return problems


@pytest.mark.parametrize("version", VERSIONS)
def test_promises_are_kept(version):
    problems = broken(read(version, "promises.json"), promises())
    assert not problems, "\n" + "\n".join(problems)


def test_new_promises_are_stored():
    """What a version adds is promised from then on."""
    assert json.loads(json.dumps(promises())) == read(VERSIONS[-1], "promises.json"), (
        "options, commands, outputs or Python functions were added: store them (tests/compatibility/README.md)")


# --------------------------------------------------------------------------- what the stored configurations give


def run_commands(version: str, configuration: str, folder: Path) -> dict[str, dict]:
    """The exit status and the results of a configuration's commands, run in a copy of the version's folder."""
    shutil.copytree(STORED / version, folder / version)
    here = Path.cwd()
    os.chdir(folder / version)
    try:
        out, runs = {}, []
        for command in read(version, "commands.yaml")[configuration]:
            words = [{"OUT": "results", "RUN": runs[0] if runs else None}.get(w, w) for w in shlex.split(command)[1:]]
            result = out[command] = {"exit": main([str(word) for word in words])}
            for directory in sorted(set(Path("results").glob("*/*")) - set(runs)):
                runs.append(directory)
                kind = {"resume": "run"}.get(words[0], words[0])
                result["absent"] = missing(directory, OUTPUTS[kind])
                assert "(section " not in (directory / "summary.md").read_text(encoding="utf-8"), "a report part failed"
                summary = directory / "inference" / "posterior_summary.csv"
                if summary.exists() and result["exit"] == 0:
                    result["posterior"] = {row["parameter"]: [float(f"{row[n]:.5g}") for n in ("mean", "sd")]
                                           for _, row in pd.read_csv(summary).iterrows()}
        return out
    finally:
        os.chdir(here)


def disagreements(found: dict[str, dict], stored: dict[str, dict]) -> list[str]:
    """Where the results differ by more than the sampling error, or lack something that was written."""
    problems = []
    for command, old in stored.items():
        new = found[command]
        if new["exit"] != old["exit"]:
            problems.append(f"{command}: exit status {new['exit']}, not {old['exit']}")
        if lost := [name for name in new.get("absent", []) if name not in old.get("absent", [])]:
            problems.append(f"{command}: no longer writes {lost}")
        for parameter, (mean, sd) in old.get("posterior", {}).items():
            new_mean, new_sd = new.get("posterior", {}).get(parameter, (float("nan"), float("nan")))
            if not (abs(new_mean - mean) < MEAN * sd and 1 / SD < new_sd / sd < SD):
                problems.append(f"{command}: {parameter} = {new_mean:.4g} +- {new_sd:.4g}, not {mean:.4g} +- {sd:.4g}")
    return problems


@pytest.mark.slow
@pytest.mark.parametrize("version, configuration", [(v, c) for v in VERSIONS for c in read(v, "commands.yaml")])
def test_a_stored_configuration_gives_its_results(version, configuration, tmp_path, monkeypatch):
    if library := LIBRARIES.get(configuration.partition("_")[0]):
        pytest.importorskip(library)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = run_commands(version, configuration, tmp_path)
    problems = disagreements(found, read(version, "results.json")[configuration])
    assert not problems, "\n" + "\n".join(problems)


@pytest.mark.slow
@pytest.mark.parametrize("version", [v for v in VERSIONS if (STORED / v / "python_api.py").exists()])
def test_the_stored_python_script_runs(version, tmp_path, monkeypatch):
    shutil.copytree(STORED / version, tmp_path / version)
    monkeypatch.chdir(tmp_path / version)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runpy.run_path("python_api.py")


def store(version: str) -> None:
    """Write the promises of the code as it is now, and the results of the version's configurations."""
    if absent := [name for name in LIBRARIES.values() if find_spec(name) is None]:
        sys.exit(f"install these libraries first: {', '.join(absent)}")

    def text(content, depth=3, indent=""):
        """JSON with a line for every entry down to this depth."""
        if not depth or not isinstance(content, dict):
            return json.dumps(content)
        entries = (f"{indent}  {json.dumps(key)}: {text(value, depth - 1, indent + '  ')}"
                   for key, value in content.items())
        return "{\n" + ",\n".join(entries) + f"\n{indent}}}"

    def write(file, content):
        (STORED / version / file).write_text(text(content) + "\n", encoding="utf-8")

    write("promises.json", promises())
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write("results.json", {name: run_commands(version, name, Path(folder) / name)
                               for name in read(version, "commands.yaml")})


if __name__ == "__main__":
    store(sys.argv[1])
