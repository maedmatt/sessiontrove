"""The interface that every supported harness implements.

A harness is a program that runs a coding agent and stores its sessions on disk,
such as Claude Code or Codex. Each harness has one module in
:mod:`sessiontrove.harnesses`. The module subclasses :class:`Harness` and assigns
an instance to the module constant ``HARNESS``. No other file changes when a
harness is added: :func:`sessiontrove.registry.load_harnesses` imports every
module of that package.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """One file or directory tree in which a harness stores session data."""

    path: Path
    """File or directory on this machine. A path that does not exist is skipped."""

    target: Path
    """Location in the archive, relative to ``<archive>/<machine>/<harness name>``."""

    patterns: tuple[str, ...]
    """Globs matched against the file name. A file is copied when one matches."""

    exclude_patterns: tuple[str, ...] = ()
    """Globs matched against the file name. A file is skipped when one matches."""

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
    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        """Return every place where this harness stores session data.

        Args:
          home: Home directory of the user whose sessions are archived.
          environ: Environment variables. Some harnesses read a variable that
            moves their data directory.
        """


def resolve_directory(environ: Mapping[str, str], variable: str, default: Path) -> Path:
    """Return the directory that ``variable`` names, or ``default`` when it is blank."""
    override = environ.get(variable, "").strip()
    return Path(override or default).expanduser()
