"""Copy the session files of each harness into a per-machine archive."""

from __future__ import annotations

import fnmatch
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sessiontrove.harness import Harness, Host, Source, check_directory_name

# A file that changes while it is read is read once more before the copy is kept.
_NUM_COPY_ATTEMPTS = 2
# Files that SQLite can leave next to a database it has opened.
_SQLITE_COMPANION_SUFFIXES = ("-journal", "-wal", "-shm")
# Largest difference between two modification times that counts as equal, for
# each precision in which a filesystem can store the archived time. FAT stores
# two-second steps, so a time in whole seconds gets a two-second window.
_MTIME_WINDOWS_NS = (
    (1_000_000_000, 2_000_000_000),
    (1_000, 1_000),
    (100, 100),
)


@dataclass(frozen=True, slots=True)
class Failure:
    """One file or harness that could not be archived."""

    harness: str
    """Name of the harness."""

    path: Path | None
    """File that failed, or None when the harness could not list its sources."""

    reason: str
    """Message of the error."""


@dataclass(slots=True)
class ArchiveReport:
    """Outcome of one :func:`archive` run."""

    machine_dir: Path
    """Directory that holds the archive of this machine."""

    num_copied: dict[str, int] = field(default_factory=dict)
    """Number of files copied per harness that has session data on this machine."""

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
    destination = _absolute(destination)
    report = ArchiveReport(machine_dir=destination / machine)

    sources = _collect_sources(harnesses, host, report)
    _check_destination(destination, sources)
    present = [
        (name, source) for name, source in sources if _absolute(source.path).exists()
    ]
    if not present:
        return report
    if not dry_run:
        _create_machine_dir(destination, report)

    for name, source in present:
        report.num_copied.setdefault(name, 0)

        def record_failure(error: OSError, name: str = name) -> None:
            path = Path(error.filename) if error.filename else None
            report.failures.append(Failure(name, path, _describe(error)))

        for path, relative in _list_files(source, record_failure):
            target = report.machine_dir / name / relative
            try:
                report.num_copied[name] += _copy(path, target, source.kind, dry_run)
            except (OSError, sqlite3.Error) as error:
                report.failures.append(Failure(name, path, _describe(error)))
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
            report.failures.append(Failure(harness.name, None, _describe(error)))
    return sources


def _describe(error: Exception) -> str:
    """Return the message of ``error`` without the file name it may repeat."""
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    return str(error) or type(error).__name__


def _absolute(path: Path) -> Path:
    """Return ``path`` as an absolute path without resolving symlinks."""
    return Path(os.path.abspath(path.expanduser()))


def _check_destination(
    destination: Path, sources: Sequence[tuple[str, Source]]
) -> None:
    """Raise when the archive would be written into a directory that is copied."""
    real_destination = Path(os.path.realpath(destination))
    for _, source in sources:
        root = _absolute(source.path)
        real_root = Path(os.path.realpath(root))
        if real_root.is_dir() and (
            real_destination == real_root or real_destination.is_relative_to(real_root)
        ):
            raise ValueError(f"destination cannot be inside {root}")


def _create_machine_dir(destination: Path, report: ArchiveReport) -> None:
    """Create the archive and machine directories, readable by the owner only."""
    destination.mkdir(parents=True, exist_ok=True)
    if report.machine_dir.is_symlink():
        raise ValueError(
            f"{report.machine_dir} is a symbolic link. "
            "The machine directory must be a real directory."
        )
    report.machine_dir.mkdir(exist_ok=True)
    for directory in (destination, report.machine_dir):
        try:
            os.chmod(directory, 0o700)
        except OSError as error:
            # Filesystems without POSIX permissions, such as exFAT, refuse chmod.
            report.warnings.append(
                f"cannot limit {directory} to its owner: {_describe(error)}"
            )


def _matches_any(relative: Path, globs: tuple[str, ...]) -> bool:
    """Return whether one glob selects the file at ``relative``."""
    return any(
        fnmatch.fnmatch(relative.as_posix() if "/" in glob else relative.name, glob)
        for glob in globs
    )


def _is_selected(relative: Path, source: Source) -> bool:
    """Return whether the patterns of ``source`` select the file at ``relative``."""
    return _matches_any(relative, source.patterns) and not _matches_any(
        relative, source.exclude_patterns
    )


def _list_files(
    source: Source, record_failure: Callable[[OSError], None]
) -> list[tuple[Path, Path]]:
    """Return ``(file, archive location)`` pairs for the files of one source.

    The archive location is relative to the directory of the harness. The path
    of the source itself may be a symlink. Symlinks below it are skipped, both
    files and directories. A directory that cannot be read is passed to
    ``record_failure``.
    """
    root = Path(os.path.realpath(_absolute(source.path)))
    if root.is_file():
        is_selected = _is_selected(Path(root.name), source)
        return [(root, source.target)] if is_selected else []
    if not root.is_dir():
        return []

    selected: list[tuple[Path, Path]] = []
    for directory, dirnames, filenames in os.walk(root, onerror=record_failure):
        current = Path(directory)
        # Assigning in place stops os.walk from descending into symlinks.
        dirnames[:] = sorted(
            name for name in dirnames if not (current / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root)
            if _is_selected(relative, source):
                selected.append((path, source.target / relative))
    return selected


def _find_write_ahead_log(database: Path) -> Path | None:
    """Return the write-ahead log of a SQLite database if it holds any data."""
    wal = database.with_name(database.name + "-wal")
    return wal if wal.is_file() and wal.stat().st_size > 0 else None


def _read_stamp(
    source: Path, kind: Literal["file", "sqlite"]
) -> tuple[int | None, int]:
    """Return the size and modification time that identify the source content.

    A SQLite database with a write-ahead log has its recent changes in that
    second file, so its stamp is the newer of the two times and has no size.
    """
    stat = source.stat(follow_symlinks=False)
    wal = _find_write_ahead_log(source) if kind == "sqlite" else None
    if wal is None:
        return stat.st_size, stat.st_mtime_ns
    return None, max(stat.st_mtime_ns, wal.stat().st_mtime_ns)


def _is_same_mtime(source_ns: int, archived_ns: int) -> bool:
    """Return whether two times are equal in the precision of the archived one.

    The archive can be on a filesystem that stores times more coarsely than the
    source filesystem. The trailing zeros of the archived time show its
    precision.
    """
    for precision_ns, window_ns in _MTIME_WINDOWS_NS:
        if archived_ns % precision_ns == 0:
            return abs(source_ns - archived_ns) < window_ns
    return source_ns == archived_ns


def _is_unchanged(
    source: Path, destination: Path, kind: Literal["file", "sqlite"]
) -> bool:
    """Return whether the archived copy has the stamp of the source."""
    if destination.is_symlink() or not destination.is_file():
        return False
    size, mtime_ns = _read_stamp(source, kind)
    archived = destination.stat(follow_symlinks=False)
    if size is not None and size != archived.st_size:
        return False
    return _is_same_mtime(mtime_ns, archived.st_mtime_ns)


def _copy(
    source: Path, destination: Path, kind: Literal["file", "sqlite"], dry_run: bool
) -> bool:
    """Copy one file with mode 0600 and return whether a copy was needed.

    The file is written under a temporary name and then renamed, so an
    interrupted run never leaves a partial file under the final name.
    """
    if _is_unchanged(source, destination, kind):
        return False
    if dry_run:
        return True
    _make_private_dirs(destination.parent)
    with _temporary_path(destination.parent) as temporary:
        if kind == "sqlite":
            mtime_ns = _snapshot_sqlite(source, temporary)
        else:
            mtime_ns = _copy_bytes(source, temporary)
        os.utime(temporary, ns=(mtime_ns, mtime_ns))
        os.replace(temporary, destination)
    return True


def _make_private_dirs(directory: Path) -> None:
    """Create ``directory`` and its missing parents with mode 0700."""
    missing: list[Path] = []
    current = directory
    while not current.exists():
        missing.append(current)
        current = current.parent
    for path in reversed(missing):
        path.mkdir(mode=0o700, exist_ok=True)


@contextmanager
def _temporary_path(directory: Path) -> Generator[Path, None, None]:
    """Yield an empty file with mode 0600 and delete what is left of it."""
    handle, name = tempfile.mkstemp(dir=directory, prefix=".sessiontrove-")
    os.close(handle)
    temporary = Path(name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)
        for suffix in _SQLITE_COMPANION_SUFFIXES:
            temporary.with_name(temporary.name + suffix).unlink(missing_ok=True)


def _copy_bytes(source: Path, temporary: Path) -> int:
    """Copy the bytes of ``source`` and return the modification time they match.

    The returned time is read before the bytes. If the harness writes to the
    file during the copy, the archived copy keeps the older time and the next
    run copies the file again.
    """
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with open(descriptor, "rb") as reader:
        before = os.fstat(descriptor)
        for _ in range(_NUM_COPY_ATTEMPTS):
            before = os.fstat(descriptor)
            reader.seek(0)
            with open(temporary, "wb") as writer:
                shutil.copyfileobj(reader, writer)
            after = os.fstat(descriptor)
            if (before.st_size, before.st_mtime_ns) == (
                after.st_size,
                after.st_mtime_ns,
            ):
                break
    return before.st_mtime_ns


def _snapshot_sqlite(source: Path, temporary: Path) -> int:
    """Copy a SQLite database and return the modification time the copy matches.

    A database without a write-ahead log is complete in its one file, and its
    bytes are copied. A database with one is read through the SQLite backup
    API, which merges the log into the copy. SQLite updates the ``-shm`` index
    file next to such a database when it reads it. The database and its log
    are opened read-only and stay as they are.
    """
    if _find_write_ahead_log(source) is None:
        return _copy_bytes(source, temporary)
    _, mtime_ns = _read_stamp(source, "sqlite")
    read_only_uri = f"{source.as_uri()}?mode=ro"
    with (
        closing(sqlite3.connect(read_only_uri, uri=True)) as reader,
        closing(sqlite3.connect(temporary)) as writer,
    ):
        reader.backup(writer)
    return mtime_ns
