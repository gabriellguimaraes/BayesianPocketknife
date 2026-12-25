"""examples/master_config.yaml and master_parameters.yaml show every option there is, as the code has it.

They are read twice: as YAML, and line by line (:func:`shown`) with the explanation above each option and the
options that are switched off (``#key: value``).
"""

from __future__ import annotations

import copy
import re
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, get_args, get_origin

import annotated_types
import pytest
import yaml
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from bayesian_pocketknife.config import (
    SETTINGS_CLASSES,
    Config,
    EmulatorConfig,
    GPySettings,
    PCAGPSettings,
    SurmiseSettings,
    config_from_mapping,
    load_config,
)
from bayesian_pocketknife.data import _ParameterFile
from bayesian_pocketknife.errors import ConfigError
from bayesian_pocketknife.runner import check_inputs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONFIG, PARAMETERS = EXAMPLES / "master_config.yaml", EXAMPLES / "master_parameters.yaml"

#: What each switched-off option needs elsewhere, as its explanation says.
OFF = {
    "emulator": {},  # surmise's section
    "emulator.settings.averaging": {"emulator.settings.hyperparameters": "averaged"},
    "emulator.settings.multifidelity": {"inputs.source_design": "a.csv", "inputs.source_simulations": "b.csv"},
    "inference.settings.moves": {},
    "closure.inference": {},
    "comparison.emulators": {},
}


class Shown(NamedTuple):
    path: str  # dotted; the entries of a list have no number
    value: str
    explanation: tuple[str, ...]  # the lines above it, without the "#"
    off: str | None  # the switched-off option it belongs to


def shown(file: Path) -> list[Shown]:
    """Every option of the file, switched-off ones included.

    A switched-off option starts with ``#key`` or ``#- key`` and goes on while lines start with "#"."""
    out: list[Shown] = []
    parents: list[tuple[int, str]] = []
    explanation: list[str] = []
    off, after_key = None, False
    for line in file.read_text(encoding="utf-8").splitlines():
        commented = re.match(r"^( *)#(.*)$", line)
        starts = commented is not None and re.match(r"(- )?\w+:", commented[2]) is not None
        if commented and (starts or off is not None):
            line = commented[1] + commented[2]
        else:
            off = None
        if text := re.match(r"^ *#(.*)$", line):
            explanation = [*([] if after_key else explanation), text[1]]
            after_key = False
        elif key := re.match(r"^( *)(- )?(\w+):(?: (.*))?$", line):
            if key[2] and after_key:  # another entry of a list: the explanation above is not its own
                explanation = []
            indent = len(key[1]) + len(key[2] or "")
            parents = [p for p in parents if p[0] < indent]
            path = ".".join([*(name for _, name in parents), key[3]])
            if starts and off is None:
                off = path.rpartition(".")[0] if key[2] else path  # "#- key": one more entry of a list
            parents.append((indent, key[3]))
            out.append(Shown(path, (key[4] or "").strip(), tuple(explanation), off))
            after_key = True
        else:
            assert not line.strip(), f"not understood: {line!r}"
            explanation = []
    return out


def switched_off(file: Path) -> dict[str, Any]:
    """The value of each switched-off option (one more entry of a list: a list of one)."""
    names = dict.fromkeys(option.off for option in shown(file) if option.off is not None)
    blocks = re.findall(r"^ *#(?:- )?\w+:.*(?:\n *#.*)*", file.read_text(encoding="utf-8"), re.M)
    values = [yaml.safe_load(re.sub(r"^( *)#", r"\1", block, flags=re.M)) for block in blocks]
    return {name: value[name.rpartition(".")[2]] if isinstance(value, dict) else value
            for name, value in zip(names, values, strict=True)}


def with_changes(mapping: dict, changes: dict[str, Any]) -> dict:
    mapping = copy.deepcopy(mapping)
    for path, value in changes.items():
        *parents, name = path.split(".")
        inner = mapping
        for parent in parents:
            inner = inner[parent]
        inner[name] = value
    return mapping


def models(annotation: Any) -> list[type[BaseModel]]:
    """The sections inside a field's type."""
    if get_origin(annotation) is None and isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [model for inner in get_args(annotation) for model in models(inner)]


def choices(annotation: Any) -> list[str | bool]:
    """The fixed values inside a field's type (schema_version, a number, is not a choice)."""
    if annotation is bool:
        return [True, False]
    if get_origin(annotation) is Literal:
        return [value for value in get_args(annotation) if isinstance(value, str)]
    return [value for inner in get_args(annotation) for value in choices(inner)]


def constraints(field: FieldInfo) -> list[Any]:
    """The limits of a field's numbers and lengths, also those inside its type."""

    def inside(annotation):
        inner = get_args(annotation)
        if get_origin(annotation) is Annotated:
            for extra in inner[1:]:
                yield from extra.metadata if isinstance(extra, FieldInfo) else [extra]
        for arg in inner[:1] if get_origin(annotation) is Annotated else inner:
            yield from inside(arg)

    return [*field.metadata, *inside(field.annotation)]


def limits(field: FieldInfo) -> list[str]:
    """How an explanation words the limits of a field's numbers (those of a count, 0 or 1, are not needed)."""
    words = []
    for limit in constraints(field):
        if isinstance(limit, annotated_types.Ge) and (limit.ge > 1 or isinstance(limit.ge, float)):
            words.append(f"at least {limit.ge:g}")
        elif isinstance(limit, annotated_types.Gt):
            words.append(f"above {limit.gt:g}")
        elif isinstance(limit, annotated_types.Le):
            words.append(f"at most {limit.le:g}")
        elif isinstance(limit, annotated_types.Lt):
            words.append(f"below {limit.lt:g}")
        elif isinstance(limit, annotated_types.MaxLen):
            words.append(f"at most {limit.max_length}")
    return words


def options(model: type[BaseModel], prefix: str = "") -> list[tuple[str, FieldInfo]]:
    """Every option of a section and of the sections in it, with its dotted path."""
    out = []
    for name, field in model.model_fields.items():
        out.append((prefix + name, field))
        for inner in models(field.annotation):
            out += options(inner, f"{prefix}{name}.")
    return out


def configuration_options() -> dict[str, FieldInfo]:
    """Every option of a configuration, with the emulator settings of BPK's own emulator."""
    out = {path: field for path, field in options(Config) if not path.startswith("emulator.")}
    out.update(options(EmulatorConfig, "emulator."))
    # The schema has a class per library.
    out["emulator.backend"] = FieldInfo.from_annotated_attribute(Literal[tuple(SETTINGS_CLASSES)], "sklearn")
    return out


def parameter_file_options() -> dict[str, FieldInfo]:
    """Every option of a parameter file, with the shape of the prior in the names of its options."""
    out, shape = {}, ""
    for path, field in options(_ParameterFile):  # three priors, which share option names
        if path == "parameters.prior.distribution":
            shape, = get_args(field.annotation)
        out[path.replace("prior.", f"prior({shape}).")] = field
    return out


def check_explained(expected: list[tuple[str, FieldInfo]], found: list[Shown]) -> None:
    """Every option is there and nothing else, at its default, with its choices and limits explained."""
    problems = []
    sections = {path for path, field in expected if models(field.annotation)}
    paths = [path for path, _ in expected]
    problems += [f"{path}: not shown" for path in paths if path not in {option.path for option in found}]
    problems += [f"{option.path}: no such option" for option in found if option.path not in paths]
    for path, field in expected:
        for option in (option for option in found if option.path == path):
            text = "\n".join(option.explanation)
            if not option.value and path in sections:  # a section, or the switched-off form of an option
                continue
            if not text:
                if not any(other.path == path and other.explanation for other in found):
                    problems.append(f"{path}: not explained")
                continue
            if field.is_required() != text.lstrip().startswith("Required"):
                problems.append(f"{path}: {'required' if field.is_required() else 'not required'}")
            value, default = yaml.safe_load(option.value), field.get_default(call_default_factory=True)
            if not field.is_required() and option.off is None and value != default:
                problems.append(f"{path}: shown as {value!r}, but the default is {default!r}")
            allowed = {str(v).lower() if isinstance(v, bool) else str(v): v for v in choices(field.annotation)}
            listed = re.findall(r"^   (\S+(?: number)?)(?: {2,}(.*))?$", text, re.M)
            if allowed and (gone := {name for name, _ in listed} - set(allowed) - {"a number"}):
                problems.append(f"{path}: {gone} are no choices")
            if len(allowed) > 1 and (missing := set(allowed) - {name for name, _ in listed}):
                problems.append(f"{path}: the choice(s) {missing} are not explained")
            marked = [allowed.get(name) for name, words in listed if words.startswith("(default)")]
            if len(allowed) > 1 and marked != ([] if field.is_required() or default is None else [default]):
                problems.append(f"{path}: marked as default: {marked}, but it is {default!r}")
            problems += [f"{path}: {words!r} is not said" for words in limits(field) if words not in text]
    assert not problems, "\n" + "\n".join(problems)


def test_the_master_configuration_is_valid():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_inputs(CONFIG)


def test_every_option_of_the_configuration_is_explained():
    found = shown(CONFIG)
    check_explained(list(configuration_options().items()), [option for option in found if option.off != "emulator"])

    # surmise's settings
    surmise = [o for o in found if o.off == "emulator" and o.path.startswith("emulator.settings.")]
    others = [name for name in SurmiseSettings.model_fields
              if f"emulator.settings.{name}" not in {option.path for option in surmise}]
    settings = switched_off(CONFIG)["emulator"]["settings"]
    refused = {"output_scaling": "measurement_sd", "optimizer_restarts": 5, "jitter": 1e-6, "multifidelity": {},
               "hyperparameters": "averaged", "averaging": {}}
    assert sorted(others) == sorted(refused)  # left out, because surmise refuses them:
    for name, value in refused.items():
        changes = {name: value, **({"hyperparameters": "averaged"} if name == "averaging" else {})}
        with pytest.raises(ConfigError, match="is not an option of backend surmise"):
            config_from_mapping(with_changes(yaml.safe_load(CONFIG.read_text()), {
                "emulator": {"backend": "surmise", "settings": {**settings, **changes}}}))
    check_explained([(f"emulator.settings.{name}", field) for name, field in SurmiseSettings.model_fields.items()
                     if name not in others], surmise)
    # gpy has scikit-learn's options, as the file says.
    assert {n: f.default for n, f in GPySettings.model_fields.items()} == {
        n: f.default for n, f in PCAGPSettings.model_fields.items()}


def test_every_option_of_the_parameter_file_is_explained():
    found, expected = shown(PARAMETERS), options(_ParameterFile)  # three priors, which share option names
    assert {option.path for option in found} == {path for path, _ in expected}
    explained = {option.path: "\n".join(option.explanation) for option in reversed(found) if option.explanation}
    for path, field in expected:
        assert explained.get(path), path
        for choice in choices(field.annotation):
            assert re.search(rf"^   {choice}  ", explained[path], re.M), f"{path}: {choice} is not explained"
    shapes = {p["prior"]["distribution"] for p in yaml.safe_load(PARAMETERS.read_text())["parameters"]}
    assert shapes == {"uniform", "normal", "lognormal"}


def test_switched_off_options_work_as_explained():
    base, blocks = yaml.safe_load(CONFIG.read_text()), switched_off(CONFIG)
    assert set(blocks) == set(OFF)
    default = config_from_mapping(base).resolved()
    for path, value in blocks.items():
        if path == "inference.settings.moves":
            value = [*base["inference"]["settings"]["moves"], *value]
        if OFF[path]:  # without the other choice, it is refused
            with pytest.raises(ConfigError):
                config_from_mapping(with_changes(base, {path: value}))
        config = config_from_mapping(with_changes(base, {**OFF[path], path: value}))
        if path in ("emulator.settings.averaging", "emulator.settings.multifidelity"):
            # The values shown are the defaults.
            left_out = config_from_mapping(with_changes(base, {**OFF[path], path: {}}))
            assert config.resolved() == left_out.resolved() != default
    gpy = config_from_mapping(with_changes(base, {"emulator.backend": "gpy"}))
    assert isinstance(gpy.emulator.settings, GPySettings)


def test_switched_off_entries_of_the_parameter_file(tmp_path):
    text = PARAMETERS.read_text()
    (tmp_path / "parameters.yaml").write_text(re.sub(r"^( *)#(?=(- )?\w+:|  \w+:)", r"\1", text, flags=re.M))
    everything = yaml.safe_load((tmp_path / "parameters.yaml").read_text())
    assert everything["parameters"][2]["prior"] == {
        "distribution": "lognormal", "median": 1.0, "sigma": 0.05, "minimum": 0.8, "maximum": 1.25}
    assert everything["parameters"][2]["scales"] == [
        {"group": "curve", "power": 1.0}, {"observables": ["scalar_a"], "power": 2.0}]
    config = yaml.safe_load(CONFIG.read_text())
    config["inputs"] = {name: value if value is None else str(EXAMPLES / value) for name, value in config["inputs"].items()}
    config["inputs"]["parameters"] = "parameters.yaml"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    check_inputs(tmp_path / "config.yaml")
    assert load_config(tmp_path / "config.yaml").resolved()["emulator"] == load_config(CONFIG).resolved()["emulator"]
