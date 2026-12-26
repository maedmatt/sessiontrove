"""Pattern matching and file listing for a :class:`sessiontrove.harness.Source`."""

from __future__ import annotations

import errno
import fnmatch
import os
import stat
from collections.abc import Callable
from pathlib import Path

from sessiontrove.harness import Source


def is_selected(relative: Path, source: Source) -> bool:
    """Return whether the patterns of ``source`` select the file at ``relative``."""
    return _matches_any(relative, source.patterns) and not _matches_any(
        relative, source.exclude_patterns
    )


def is_excluded_dir(relative: Path, source: Source) -> bool:
    """Return whether every file below the directory at ``relative`` is excluded.

    That holds when the directory matches an exclude glob without its final
    ``/*``, because ``*`` matches the rest of any path below it.
    """
    return any(
        glob.endswith("/*") and fnmatch.fnmatch(relative.as_posix(), glob[:-2])
        for glob in source.exclude_patterns
    )


def list_source_files(
    source: Source, record_failure: Callable[[OSError], None]
) -> list[tuple[Path, Path]]:
    """Return ``(file, archive location)`` pairs for the files of one source.

    The archive location is relative to the directory of the harness. The path
    of the source itself may be a symlink. Symlinks below a directory source
    are skipped, both files and directories. A file or directory that cannot
    be read, or has the wrong file type for ``source.is_file``, is passed to
    ``record_failure``.
    """
    link = Path(os.path.abspath(source.path))
    root = Path(os.path.realpath(link))
    try:
        root_mode = os.stat(root).st_mode
    except OSError as error:
        record_failure(error)
        return []
    if source.is_file:
        return _select_single_file(source, link, root, root_mode, record_failure)
    if not stat.S_ISDIR(root_mode):
        if stat.S_ISREG(root_mode):
            record_failure(
                NotADirectoryError(
                    errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(source.path)
                )
            )
        return []
    return _walk_directory(source, root, record_failure)


def _select_single_file(
    source: Source,
    link: Path,
    root: Path,
    root_mode: int,
    record_failure: Callable[[OSError], None],
) -> list[tuple[Path, Path]]:
    """Return the file pair for a single-file source, refusing a directory."""
    if stat.S_ISDIR(root_mode):
        record_failure(
            IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(source.path))
        )
        return []
    if not stat.S_ISREG(root_mode):
        return []
    return [(root, source.target)] if is_selected(Path(link.name), source) else []


def _walk_directory(
    source: Source, root: Path, record_failure: Callable[[OSError], None]
) -> list[tuple[Path, Path]]:
    """Walk ``root`` and return selected regular files without following links."""
    selected: list[tuple[Path, Path]] = []
    for directory, dirnames, filenames in os.walk(root, onerror=record_failure):
        current = Path(directory)
        # Assigning in place stops os.walk from descending into symlinks.
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not is_excluded_dir((current / name).relative_to(root), source)
            and _has_file_type(current / name, stat.S_ISDIR, record_failure)
        )
        for filename in sorted(filenames):
            path = current / filename
            relative = path.relative_to(root)
            if is_selected(relative, source) and _has_file_type(
                path, stat.S_ISREG, record_failure
            ):
                selected.append((path, source.target / relative))
    return selected


def _matches_any(relative: Path, globs: tuple[str, ...]) -> bool:
    """Return whether one glob selects the file at ``relative``."""
    return any(
        fnmatch.fnmatch(relative.as_posix() if "/" in glob else relative.name, glob)
        for glob in globs
    )


def _has_file_type(
    path: Path,
    is_type: Callable[[int], bool],
    record_failure: Callable[[OSError], None],
) -> bool:
    """Return whether ``path`` itself, not a link target, has the file type."""
    try:
        return is_type(os.lstat(path).st_mode)
    except FileNotFoundError, NotADirectoryError:
        return False
    except OSError as error:
        record_failure(error)
        return False
