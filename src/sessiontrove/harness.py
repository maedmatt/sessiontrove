"""The interface that every supported harness implements.

A harness is a program that runs a coding agent and stores its sessions on disk,
such as Claude Code or Codex. Each harness has one module in
:mod:`sessiontrove.harnesses`. The module subclasses :class:`Harness` and assigns
an instance to the module constant ``HARNESS``. No other file changes when a
harness is added: :func:`sessiontrove.registry.load_harnesses` imports every
module of that package.
"""

from __future__ import annotations

import os
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_SAFE_DIRECTORY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True, kw_only=True)
class Host:
    """The computer whose sessions are archived, as a harness sees it."""

    home: Path
    """Home directory of the user."""

    environ: Mapping[str, str] = field(default_factory=dict)
    """Environment variables. Some harnesses read one that moves their data."""

    platform: str = sys.platform
    """Value of ``sys.platform``, for harnesses whose data location depends on it."""

    @classmethod
    def current(cls) -> Host:
        """Return the host that this process runs on."""
        return cls(home=Path.home(), environ=os.environ, platform=sys.platform)

    def resolve_directory(self, variable: str, default: Path) -> Path:
        """Return the directory that ``variable`` names, or ``default`` if blank.

        A leading ``~`` in the variable stands for ``home``.
        """
        override = self.environ.get(variable, "").strip()
        if not override:
            return default
        if override == "~" or override.startswith(("~/", "~\\")):
            return self.home / override[2:]
        return Path(override)


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """One file or directory tree in which a harness stores session data."""

    path: Path
    """File or directory on this machine. A path that does not exist is skipped."""

    target: Path
    """Location in the archive, relative to ``<archive>/<machine>/<harness name>``."""

    patterns: tuple[str, ...] = ("*",)
    """Globs that select the files to copy.

    A glob without ``/`` is matched against the file name. A glob with ``/`` is
    matched against the path relative to ``path``, and ``*`` also matches ``/``.
    """

    exclude_patterns: tuple[str, ...] = ()
    """Globs for files to skip, with the matching rules of ``patterns``.

    A glob that ends in ``/*`` excludes whole directories. Such a directory is
    not read at all, so it may be large or unreadable.
    """

    kind: Literal["file", "sqlite"] = "file"
    """How a selected file is copied.

    ``file`` copies the bytes. ``sqlite`` treats each selected file as a SQLite
    database and copies it with the SQLite backup API, which includes the
    changes that are still in the write-ahead log.
    """

    def __post_init__(self) -> None:
        if self.target.is_absolute() or ".." in self.target.parts:
            raise ValueError(
                f"target must be a relative path without '..', got {self.target}. "
                "It is joined to the directory of the harness in the archive."
            )


class Harness(ABC):
    """One harness: its name and the places where it stores session data."""

    name: str
    """Directory of the harness inside ``<archive>/<machine>``, such as ``codex``."""

    @abstractmethod
    def sources(self, host: Host) -> Sequence[Source]:
        """Return every place where this harness stores session data on ``host``."""


def check_directory_name(label: str, name: str) -> None:
    """Raise unless ``name`` is safe to use as a single directory name."""
    if not _SAFE_DIRECTORY_NAME.fullmatch(name):
        raise ValueError(
            f"{label} must start with a letter or number and contain only "
            "letters, numbers, dots, dashes, and underscores"
        )
