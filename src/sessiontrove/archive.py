"""Copy the session files of each harness into a per-machine archive."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

from sessiontrove.harness import Harness, Source

_SAFE_DIRECTORY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def archive(
    destination: Path,
    machine: str,
    harnesses: Sequence[Harness],
    *,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Copy changed session files and return the number copied per harness.

    Files go to ``destination/machine/<harness name>``. A file is copied when
    its size or modification time differs from the archived copy. Nothing is
    ever deleted from the archive. A harness without any session data on this
    machine is left out of the result.

    Args:
      destination: Archive directory, created with mode 0700 when missing.
      machine: Directory name that keeps this machine apart from the others.
      harnesses: Harnesses whose sessions are copied.
      home: Home directory that the harnesses search. Defaults to the home of
        the current user.
      environ: Environment that the harnesses read. Defaults to ``os.environ``.
    """
    _check_directory_name("machine", machine)
    for harness in harnesses:
        _check_directory_name(f"harness name {harness.name!r}", harness.name)
    home = (home or Path.home()).expanduser()
    environ = os.environ if environ is None else environ
    sources = [
        (harness.name, source)
        for harness in harnesses
        for source in harness.sources(home, environ)
    ]
    destination = _absolute(destination)
    for _, source in sources:
        root = _absolute(source.path)
        if root.is_dir() and (destination == root or destination.is_relative_to(root)):
            raise ValueError(f"destination cannot be inside {root}")

    machine_dir = _create_machine_dir(destination, machine)
    num_copied: dict[str, int] = {}
    for name, source in sources:
        if not _absolute(source.path).exists():
            continue
        num_copied.setdefault(name, 0)
        for path, relative in _list_files(source):
            num_copied[name] += _copy(path, machine_dir / name / relative)
    return num_copied


def _check_directory_name(label: str, name: str) -> None:
    """Raise unless ``name`` is safe to use as a single directory name."""
    if not _SAFE_DIRECTORY_NAME.fullmatch(name):
        raise ValueError(
            f"{label} must contain only letters, numbers, dots, dashes, and underscores"
        )


def _absolute(path: Path) -> Path:
    """Return ``path`` as an absolute path without resolving symlinks."""
    return Path(os.path.abspath(path.expanduser()))


def _create_machine_dir(destination: Path, machine: str) -> Path:
    """Create the archive and machine directories, readable by the owner only."""
    destination.mkdir(parents=True, exist_ok=True)
    os.chmod(destination, 0o700)
    machine_dir = destination / machine
    machine_dir.mkdir(exist_ok=True)
    os.chmod(machine_dir, 0o700)
    return machine_dir


def _matches(filename: str, source: Source) -> bool:
    """Return whether the patterns of ``source`` select ``filename``."""
    is_included = any(fnmatch.fnmatch(filename, glob) for glob in source.patterns)
    is_excluded = any(
        fnmatch.fnmatch(filename, glob) for glob in source.exclude_patterns
    )
    return is_included and not is_excluded


def _list_files(source: Source) -> list[tuple[Path, Path]]:
    """Return ``(file, archive location)`` pairs for the files of one source.

    The archive location is relative to the directory of the harness. Symlinks
    are skipped, both as files and as directories.
    """
    root = _absolute(source.path)
    if root.is_symlink():
        return []
    if root.is_file():
        return [(root, source.target)] if _matches(root.name, source) else []
    if not root.is_dir():
        return []

    selected: list[tuple[Path, Path]] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        # Assigning in place stops os.walk from descending into symlinks.
        dirnames[:] = sorted(
            name for name in dirnames if not (current / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink() or not path.is_file():
                continue
            if _matches(filename, source):
                selected.append((path, source.target / path.relative_to(root)))
    return selected


def _is_unchanged(source: Path, destination: Path) -> bool:
    """Return whether the archived copy has the size and mtime of the source."""
    if destination.is_symlink() or not destination.is_file():
        return False
    left = source.stat(follow_symlinks=False)
    right = destination.stat(follow_symlinks=False)
    return left.st_size == right.st_size and left.st_mtime_ns == right.st_mtime_ns


def _copy(source: Path, destination: Path) -> bool:
    """Copy one file with mode 0600 and return whether a copy was made.

    The file is written under a temporary name and then renamed, so an
    interrupted run never leaves a partial file under the final name.
    """
    if _is_unchanged(source, destination):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", delete=False
        ) as handle:
            temporary = handle.name
        shutil.copy2(source, temporary, follow_symlinks=False)
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
        temporary = None
        return True
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
