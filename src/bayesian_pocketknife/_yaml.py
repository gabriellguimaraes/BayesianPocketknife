"""Strict YAML loading.

PyYAML's ``safe_load`` silently keeps the last of duplicated mapping keys and,
following YAML 1.1, loads numbers such as ``1e-3`` (no decimal point) as
strings.  Both behaviours would hide mistakes in configuration files, so this
loader rejects duplicate keys and reads exponent-only floats as numbers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys and reads ``1e-3`` as a float."""


def _construct_mapping(loader: StrictLoader, node: yaml.MappingNode, deep: bool = False):
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
StrictLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


def load_yaml(path: Path) -> Any:
    """Load a YAML file with :class:`StrictLoader`.

    Raises ``yaml.YAMLError`` (with file position) on syntax errors, duplicate keys or
    text that is not UTF-8; callers convert it into a domain-specific error.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            return yaml.load(handle, Loader=StrictLoader)  # noqa: S506 - SafeLoader subclass
    except UnicodeDecodeError as error:
        raise yaml.YAMLError(f"the file is not UTF-8 text ({error}); save it as UTF-8") from None


def dump_yaml(data: Any, path: Path) -> None:
    """Write plain data as block-style YAML, preserving key order."""
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, default_flow_style=False, allow_unicode=True)
