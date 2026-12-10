from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Callable

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "synthetic"


def _load_toy():
    spec = importlib.util.spec_from_file_location("synthetic_generate", EXAMPLE / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def toy():
    """The synthetic example's generator module (toy simulator and constants)."""
    return _load_toy()


@pytest.fixture
def example_dir(tmp_path: Path) -> Path:
    """A writable copy of the checked-in synthetic example."""
    out = tmp_path / "example"
    shutil.copytree(EXAMPLE, out, ignore=shutil.ignore_patterns("results", "__pycache__"))
    return out


def edit_yaml(path: Path, mutate: Callable[[dict], None]) -> None:
    data = yaml.safe_load(path.read_text())
    mutate(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def edit_text(path: Path, mutate: Callable[[list[str]], list[str]]) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join(mutate(lines)) + "\n")
