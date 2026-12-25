"""Strict YAML loading.

PyYAML's ``safe_load`` silently keeps the last of duplicated mapping keys and,
following YAML 1.1, loads numbers such as ``1e-3`` (no decimal point) as
strings.  Both behaviours would hide mistakes in configuration files, so this
loader rejects duplicate keys and reads exponent-only floats as numbers.
:func:`dump_yaml` quotes the texts that this loader would read as numbers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys and reads ``1e-3`` as a float."""

    def compose_mapping_node(self, anchor):
        # Checked here, before merge keys (<<) are expanded: a mapping may replace a value that it merges in.
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if (key.tag, key.value) in seen:
                    raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key.value!r}", key.start_mark)
                seen.add((key.tag, key.value))
        return node


class StrictDumper(yaml.SafeDumper):
    """SafeDumper that quotes a text which :class:`StrictLoader` would read as a number, such as a run named 1e6."""


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
                             lambda loader, node: loader.construct_mapping(node, deep=True))
for _class in (StrictLoader, StrictDumper):
    _class.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
        list("-+0123456789"),
    )


def load_yaml(path: Path) -> Any:
    """Load a YAML file with :class:`StrictLoader`.

    Raises ``yaml.YAMLError`` (with file position) on syntax errors, duplicate keys,
    values that cannot be read or text that is not UTF-8; callers convert it into a
    domain-specific error.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            return yaml.load(handle, Loader=StrictLoader)  # noqa: S506 - SafeLoader subclass
    except UnicodeDecodeError as error:
        raise yaml.YAMLError(f"the file is not UTF-8 text ({error}); save it as UTF-8") from None
    except ValueError as error:  # an impossible date
        raise yaml.YAMLError(f"a value cannot be read ({error}); put it in quotes if it is a text") from None


def dump_yaml(data: Any, path: Path) -> None:
    """Write plain data as block-style YAML, preserving key order."""
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(data, handle, Dumper=StrictDumper, sort_keys=False, default_flow_style=False, allow_unicode=True)
