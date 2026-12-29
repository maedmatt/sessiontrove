"""Builders shared by the test modules."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.registry import load_harnesses
from sessiontrove.schedule import collect_environ

MACHINE = "macbookpro-m4"


class StubHarness(Harness):
    """A harness with a fixed name and fixed sources."""

    def __init__(self, name: str, sources: Sequence[Source]) -> None:
        self.name = name
        self._sources = sources

    def sources(self, host: Host) -> Sequence[Source]:
        return self._sources


@pytest.fixture(autouse=True)
def empty_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keep every test away from the real sessions of the person who runs it."""
    home = tmp_path_factory.mktemp("home")
    host = Host(home=home, environ=os.environ, platform=sys.platform)
    for name in collect_environ(load_harnesses(), host):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SESSIONTROVE_ARCHIVE", raising=False)
    monkeypatch.setenv("HOME", str(home))
    return home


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
