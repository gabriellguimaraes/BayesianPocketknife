"""JSON text that every parser reads: numbers without a JSON form (NaN, infinities) are written as null."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np


def json_text(data: Any, default: Callable[[Any], Any] | None = None) -> str:
    """``data`` as indented JSON ending in a newline, NaN and infinities as null.

    NumPy arrays and scalars become lists and numbers; ``default`` converts other types, as in
    :func:`json.dumps`.
    """
    convert = None if default is None else lambda value: _plain(default(value))
    return json.dumps(_plain(data), indent=2, default=convert, allow_nan=False) + "\n"


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """A path beside ``path`` to write to, which takes the place of ``path`` at the end: a process that is killed, or
    whose disk is full, never leaves half a file."""
    partial = path.with_name(path.name + ".partial")
    yield partial
    os.replace(partial, path)


def write_json(path: Path, data: Any, default: Callable[[Any], Any] | None = None) -> None:
    """Write :func:`json_text` of ``data`` to ``path``."""
    with replacing(path) as partial:
        partial.write_text(json_text(data, default), encoding="utf-8")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


__all__ = ["json_text", "replacing", "write_json"]
