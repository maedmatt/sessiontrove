"""The interface that every supported harness implements.

A harness is a program that runs a coding agent and stores its sessions on disk,
such as Claude Code or Codex. Each harness has one module in
:mod:`sessiontrove.harnesses`. The module subclasses :class:`Harness` and assigns
an instance to the module constant ``HARNESS``. No other file changes when a
harness is added: :func:`sessiontrove.registry.load_harnesses` imports every
module of that package.

The interface has two sides. :meth:`Harness.sources` names the files that the
``archive`` command copies. :meth:`Harness.find_sessions`,
:meth:`Harness.store_dirs`, :meth:`Harness.parse`, :meth:`Harness.context`, and
:meth:`Harness.asset` read archived sessions for the viewer. The reading side has
defaults, so a harness that the viewer cannot read implements ``sources`` only.
"""

from __future__ import annotations

import os
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sessiontrove.records import Session, SessionContext, Transcript

JsonObject = dict[str, Any]
"""A JSON object read from a harness file."""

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

    is_file: bool = False
    """Whether ``path`` is a single file rather than a directory tree."""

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
    def sources(self, host: Host) -> Sequence[Source]:
        """Return every place where this harness stores session data on ``host``.

        A harness whose sessions the ``archive`` command does not copy returns
        an empty tuple.
        """

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        """Yield every session stored inside ``store_dir``.

        ``store_dir`` is one harness directory of one machine, such as
        ``<archive>/<machine>/<harness name>``. :func:`sessiontrove.scan.scan_archive`
        handles machine directories, skips symlinked store directories and
        yielded session files, and fills in ``id``, ``agent``, and ``machine``.
        Use helpers from :mod:`sessiontrove.harnesses._common` so linked
        subdirectories inside ``store_dir`` are skipped too.

        The default is for a harness that the viewer cannot read: it yields
        nothing.
        """
        return iter(())

    def store_dirs(self, root: Path) -> Iterator[tuple[str, Path]] | None:
        """Yield ``(machine, store_dir)`` pairs for non-standard layouts, or None.

        Returning None tells :func:`sessiontrove.scan.scan_archive` to search
        ``<machine>/<name>`` below ``root``. Override only when a harness keeps
        sessions outside that layout, such as ChatGPT exports.
        """
        return None

    def parse(self, session: Session) -> Transcript:
        """Return one session as a :class:`Transcript` for the viewer page.

        Raises:
          OSError: The session file cannot be read.
        """
        raise NotImplementedError(
            f"{type(self).__name__} returns sessions from find_sessions() and "
            "must implement parse()."
        )

    def context(self, session: Session) -> SessionContext:
        """Return the texts that the harness added to a session, in file order.

        Examples are the system prompt, instruction files, and skill lists. Only
        what the harness saved can be returned. The default returns a note that
        added texts are not read for this harness.

        Raises:
          OSError: The session cannot be read.
        """
        return SessionContext(
            note=f"Sessiontrove does not read added context for {self.name}."
        )

    def asset(self, session: Session, filename: str) -> Asset | None:
        """Return the attachment ``filename`` of a session, or None to refuse it.

        ``filename`` comes from the browser. An implementation must check that
        the file belongs to the session before it returns it.
        """
        return None


def check_directory_name(label: str, name: str) -> None:
    """Raise unless ``name`` is safe to use as a single directory name."""
    if not _SAFE_DIRECTORY_NAME.fullmatch(name):
        raise ValueError(
            f"{label} must start with a letter or number and contain only "
            "letters, numbers, dots, dashes, and underscores"
        )
