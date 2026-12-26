"""Copy the session files of each harness into a per-machine archive."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sessiontrove.file_copy import ArchiveWriter
from sessiontrove.harness import Harness, Host, Source, check_directory_name
from sessiontrove.source_files import list_source_files


@dataclass(frozen=True, slots=True)
class Failure:
    """One file or harness that could not be archived."""

    harness: str
    """Name of the harness."""

    path: Path | None
    """File or directory that failed, when the error names one."""

    reason: str
    """Message of the error."""


@dataclass(slots=True)
class ArchiveReport:
    """Outcome of one :func:`archive` run."""

    machine_dir: Path
    """Directory that holds the archive of this machine."""

    num_copied: dict[str, int] = field(default_factory=dict)
    """Number of files copied per harness that has session data on this machine."""

    num_previous_kept: dict[str, int] = field(default_factory=dict)
    """Number of previous archived copies kept per harness."""

    failures: list[Failure] = field(default_factory=list)
    """Files and harnesses that were skipped because of an error."""

    warnings: list[str] = field(default_factory=list)
    """Problems that did not stop any file from being archived."""


def archive(
    destination: Path,
    machine: str,
    harnesses: Sequence[Harness],
    *,
    host: Host | None = None,
    dry_run: bool = False,
) -> ArchiveReport:
    """Copy the new and changed session files of ``harnesses`` into the archive.

    Files go to ``destination/machine/<harness name>``. A file is copied when
    its size or modification time differs from the archived copy. Nothing is
    ever deleted from the archive. An error on one file is recorded in the
    report and the run continues with the next file.

    Args:
      destination: Archive directory, created with mode 0700 when missing.
      machine: Directory name that keeps this machine apart from the others.
      harnesses: Harnesses whose sessions are copied.
      host: Computer that the harnesses search. Defaults to the current one.
      dry_run: Count the files that a run would copy, and write nothing.
    """
    check_directory_name("machine", machine)
    for harness in harnesses:
        check_directory_name(f"harness name {harness.name!r}", harness.name)
    host = Host.current() if host is None else host
    # The real path is used from here on. Removing ".." from the text of a path
    # would name another directory when a symlink comes before it.
    destination = Path(os.path.realpath(destination.expanduser()))
    report = ArchiveReport(machine_dir=destination / machine)

    sources = _collect_sources(harnesses, host, report)
    _check_destination(report.machine_dir, sources)
    present = _select_present(sources, report)
    if not present:
        return report
    with ArchiveWriter(
        report.machine_dir, dry_run=dry_run, warnings=report.warnings
    ) as writer:
        for name, source in present:
            report.num_copied.setdefault(name, 0)
            report.num_previous_kept.setdefault(name, 0)

            def record_failure(error: OSError, name: str = name) -> None:
                report.failures.append(_to_failure(name, error))

            for path, relative in list_source_files(source, record_failure):
                try:
                    outcome = writer.copy(path, name, relative, source.kind)
                    report.num_copied[name] += outcome.copied
                    report.num_previous_kept[name] += outcome.kept_previous
                except (OSError, sqlite3.Error) as error:
                    # A harness may delete a file after it was listed. That file
                    # is no longer part of the sessions, so it is not a failure.
                    if not _is_missing(path):
                        report.failures.append(_to_failure(name, error, path))
    return report


def _collect_sources(
    harnesses: Sequence[Harness], host: Host, report: ArchiveReport
) -> list[tuple[str, Source]]:
    """Return ``(harness name, source)`` pairs, recording harnesses that fail."""
    sources: list[tuple[str, Source]] = []
    for harness in harnesses:
        try:
            sources += [(harness.name, source) for source in harness.sources(host)]
        except OSError as error:
            report.failures.append(_to_failure(harness.name, error))
    return sources


def _select_present(
    sources: Sequence[tuple[str, Source]], report: ArchiveReport
) -> list[tuple[str, Source]]:
    """Return the sources whose path exists, recording those that cannot be read."""
    present: list[tuple[str, Source]] = []
    for name, source in sources:
        try:
            os.stat(source.path)
        except FileNotFoundError, NotADirectoryError:
            continue
        except OSError as error:
            report.failures.append(_to_failure(name, error, source.path))
            continue
        present.append((name, source))
    return present


def _to_failure(name: str, error: Exception, path: Path | None = None) -> Failure:
    """Return the failure record for ``error``, with the path it is about."""
    if path is None and isinstance(error, OSError) and error.filename:
        path = Path(os.fsdecode(error.filename))
    if isinstance(error, OSError) and error.strerror:
        return Failure(name, path, error.strerror)
    return Failure(name, path, str(error) or type(error).__name__)


def _is_missing(path: Path) -> bool:
    """Return whether nothing exists at ``path``, not even a symlink."""
    try:
        os.lstat(path)
    except FileNotFoundError, NotADirectoryError:
        return True
    except OSError:
        return False
    return False


def _read_identity(path: Path) -> tuple[int, int] | None:
    """Return the device and inode of ``path``, or None when it cannot be read."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def _read_ancestor_identities(path: Path) -> set[tuple[int, int]]:
    """Return the identity of ``path`` and of each directory that contains it.

    Checks both ``path`` as given and after resolving symlinks, so a symlink
    pointing into or out of the archive is still caught. Paths that do not
    exist yet have no identity and are left out.
    """
    real_path = Path(os.path.realpath(path))
    candidates = (path, *path.parents, real_path, *real_path.parents)
    identities = (_read_identity(item) for item in candidates)
    return {identity for identity in identities if identity is not None}


def _check_destination(
    machine_dir: Path, sources: Sequence[tuple[str, Source]]
) -> None:
    """Raise when the archive and an existing source overlap.

    Paths are compared by device and inode, so a symlink or a different
    spelling of a name on a case-insensitive filesystem does not hide a match.
    """
    archive_identities = _read_ancestor_identities(machine_dir)
    archive_roots = {
        identity
        for identity in (
            _read_identity(machine_dir),
            _read_identity(machine_dir.parent),
        )
        if identity is not None
    }
    for _, source in sources:
        root = source.path.absolute()
        root_identity = _read_identity(root)
        if root_identity is None:
            continue
        if root_identity in archive_identities:
            raise ValueError(f"destination cannot be inside {root}")
        if archive_roots & _read_ancestor_identities(root):
            raise ValueError(f"destination cannot contain {root}")
