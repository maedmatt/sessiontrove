"""The interface that every supported harness implements.

A harness is a program that runs a coding agent and stores its sessions on disk,
such as Claude Code or Codex. Each harness has one module in
:mod:`sessiontrove.harnesses`. The module subclasses :class:`Harness` and assigns
an instance to the module constant ``HARNESS``. No other file changes when a
harness is added: :func:`sessiontrove.registry.load_harnesses` imports every
module of that package.

The interface has two sides. :meth:`Harness.sources` names the files that the
``archive`` command copies. :meth:`Harness.find`, :meth:`Harness.parse`, and
:meth:`Harness.asset` read archived sessions for the viewer. The reading side
has defaults, so a harness that the viewer cannot read implements ``sources``
only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]
"""A JSON object: one record of a session file, or data sent to the viewer page."""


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


@dataclass(frozen=True, slots=True)
class SessionRef:
    """The location of one archived session, as :meth:`Harness.find` reports it."""

    path: Path
    """File that holds the session."""

    key: str = ""
    """Identifier of the session inside ``path``, for a file that holds several."""


@dataclass(frozen=True, slots=True)
class Asset:
    """One attachment file of a session that the viewer may serve."""

    path: Path
    """File to send."""

    content_type: str
    """Value of the ``Content-Type`` header."""

    name: str
    """File name shown to the user."""


class Harness(ABC):
    """One harness: its name, where it stores sessions, and how to read them."""

    name: str
    """Directory of the harness inside ``<archive>/<machine>``, such as ``codex``."""

    @abstractmethod
    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        """Return every place where this harness stores session data.

        A harness whose sessions the ``archive`` command does not copy returns
        an empty tuple.

        Args:
          home: Home directory of the user whose sessions are archived.
          environ: Environment variables. Some harnesses read a variable that
            moves their data directory.
        """

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        """Return a summary and a reference for every session below ``root``.

        ``root`` is the directory given to the ``view`` command: an archive, or
        one machine directory of an archive. The summary is one row of the
        session list. Its ``id`` must be unique in the archive, ``agent`` is
        the harness name, and ``machine`` is the machine directory or ``""``.
        The other keys are optional: ``name``, ``session_id``, ``title``,
        ``preview``, ``started`` (ISO 8601), ``cwd``, and ``size`` in bytes.

        The default is for a harness that the viewer cannot read: it finds
        nothing.
        """
        return []

    def parse(self, session: SessionRef) -> JsonObject:
        """Return one session as the records that the viewer page renders.

        The result has the keys ``agent`` (the harness name), ``meta``, and
        ``records``. Each record has ``id``, ``parentId``, ``timestamp``, and a
        ``kind`` such as ``user``, ``assistant``, or ``tool_result``. A record
        that the harness does not recognize has the kind ``unknown`` and
        carries the original data under ``raw``.

        Raises:
          OSError: The session file cannot be read.
        """
        raise NotImplementedError(
            f"{type(self).__name__} returns sessions from find() and must "
            "implement parse()."
        )

    def asset(self, session: SessionRef, filename: str) -> Asset | None:
        """Return the attachment ``filename`` of a session, or None to refuse it.

        ``filename`` comes from the browser. An implementation must check that
        the file belongs to the session before it returns it.
        """
        return None


def resolve_directory(environ: Mapping[str, str], variable: str, default: Path) -> Path:
    """Return the directory that ``variable`` names, or ``default`` when it is blank."""
    override = environ.get(variable, "").strip()
    return Path(override or default).expanduser()


def list_machine_dirs(root: Path) -> list[tuple[str, Path]]:
    """Return ``(machine, directory)`` pairs in which :meth:`Harness.find` searches.

    ``root`` may be an archive, which holds one directory per machine, or one
    machine directory. The result therefore starts with ``root`` itself under
    the machine name ``""`` and continues with its subdirectories in name
    order. Symlinks are left out.
    """
    found = [("", root)]
    if root.is_dir():
        found += [
            (child.name, child)
            for child in sorted(root.iterdir())
            if child.is_dir() and not child.is_symlink()
        ]
    return found
