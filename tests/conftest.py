"""Builders shared by the test modules."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from sessiontrove.harness import Harness, Source

MACHINE = "macbookpro-m4"


class StubHarness(Harness):
    """A harness with a fixed name and fixed sources."""

    def __init__(self, name: str, sources: Sequence[Source]) -> None:
        self.name = name
        self._sources = sources

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        return self._sources


@pytest.fixture
def machine() -> str:
    """Machine name used for the archive directory."""
    return MACHINE


@pytest.fixture
def write() -> Callable[..., None]:
    """Return a function that writes a file and creates its parent directories."""

    def write_file(path: Path, content: str = "data") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    return write_file


@pytest.fixture
def list_files() -> Callable[[Path], set[str]]:
    """Return a function that lists the files below a directory as posix paths."""

    def list_relative_files(directory: Path) -> set[str]:
        return {
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file()
        }

    return list_relative_files


@pytest.fixture
def make_harness() -> Callable[..., Harness]:
    """Return a function that builds a harness from a name and its sources."""

    def build_harness(name: str, *sources: Source) -> Harness:
        return StubHarness(name, sources)

    return build_harness
