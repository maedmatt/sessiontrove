"""Tests for harness discovery in :mod:`sessiontrove.registry`."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from sessiontrove import harnesses
from sessiontrove.registry import load_harnesses

_HARNESS_MODULE = """
from pathlib import Path

from sessiontrove.harness import Harness, Source


class Antigravity(Harness):
    name = "{name}"

    def sources(self, home, environ):
        return (
            Source(
                path=home / ".antigravity/conversations",
                target=Path("conversations"),
                patterns=("*.jsonl",),
            ),
        )


HARNESS = Antigravity()
"""


@pytest.fixture
def add_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[str, str], None]]:
    """Return a function that adds a module file to the harnesses package."""
    monkeypatch.setattr(harnesses, "__path__", [*harnesses.__path__, str(tmp_path)])
    added: list[str] = []

    def add_module_file(module: str, source: str) -> None:
        (tmp_path / f"{module}.py").write_text(source, encoding="utf-8")
        added.append(f"{harnesses.__name__}.{module}")

    yield add_module_file
    for module_name in added:
        sys.modules.pop(module_name, None)


def test_loads_the_harness_of_every_module_in_name_order() -> None:
    """Each module of the package contributes one harness, sorted by name."""
    names = [harness.name for harness in load_harnesses()]

    assert names == sorted(names)
    assert {"claude-code", "codex", "omp", "openclaw", "pi"} <= set(names)


def test_new_module_file_adds_a_harness(add_module: Callable[[str, str], None]) -> None:
    """A new file in the package is loaded without any other change."""
    add_module("antigravity", _HARNESS_MODULE.format(name="antigravity"))

    assert "antigravity" in [harness.name for harness in load_harnesses()]


def test_underscore_module_is_not_a_harness(
    add_module: Callable[[str, str], None],
) -> None:
    """A module for shared code needs no ``HARNESS`` constant."""
    num_harnesses = len(load_harnesses())
    add_module("_shared", "LINE_LIMIT = 65536\n")

    assert len(load_harnesses()) == num_harnesses


def test_module_without_harness_constant_is_rejected(
    add_module: Callable[[str, str], None],
) -> None:
    """A harness module that defines no ``HARNESS`` names itself in the error."""
    add_module("broken", "NAME = 'broken'\n")

    with pytest.raises(TypeError, match="harnesses.broken must define HARNESS"):
        load_harnesses()


def test_duplicate_harness_name_is_rejected(
    add_module: Callable[[str, str], None],
) -> None:
    """Two modules cannot archive into the same directory."""
    add_module("zz_copy", _HARNESS_MODULE.format(name="codex"))

    with pytest.raises(ValueError, match="uses the harness name 'codex'"):
        load_harnesses()
