"""Private archive directories, file modes, and temporary files."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from sessiontrove.sqlite_snapshot import SQLITE_COMPANION_SUFFIXES

fcntl: ModuleType | None
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None
else:
    fcntl = _fcntl

TEMPORARY_DIR_NAME = ".sessiontrove-tmp"
# Errnos returned when a filesystem or platform cannot lock a directory fd.
_LOCK_UNSUPPORTED_ERRNOS = frozenset(
    {
        errno.ENOTSUP,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EINVAL,
        errno.ENOLCK,
        errno.EBADF,
    }
)


def create_machine_dir(machine_dir: Path) -> None:
    """Create the archive and machine directories, rejecting a symlink."""
    destination = machine_dir.parent
    destination.mkdir(parents=True, exist_ok=True)
    if os.path.islink(machine_dir):
        raise ValueError(
            f"{machine_dir} is a symbolic link. "
            "The machine directory must be a real directory."
        )
    machine_dir.mkdir(exist_ok=True)


def restrict_machine_dir(machine_dir: Path, warnings: list[str] | None) -> None:
    """Limit the archive and machine directories to mode 0700 when supported."""
    for directory in (machine_dir.parent, machine_dir):
        try:
            os.chmod(directory, 0o700)
        except OSError as error:
            # Filesystems without POSIX permissions, such as exFAT, refuse chmod.
            if warnings is not None:
                reason = error.strerror or str(error)
                warnings.append(f"cannot limit {directory} to its owner: {reason}")


def lock_machine_dir(machine_dir: Path, warnings: list[str] | None) -> int | None:
    """Acquire a non-blocking exclusive flock on ``machine_dir``, or warn."""
    if fcntl is None:
        _warn_cannot_lock(warnings, machine_dir, "file locking is not supported")
        return None
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(machine_dir, flags)
    except OSError as error:
        if error.errno in _LOCK_UNSUPPORTED_ERRNOS:
            _warn_cannot_lock(warnings, machine_dir, error.strerror or str(error))
            return None
        raise
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise OSError(f"{machine_dir} is locked by another sessiontrove run") from None
    except OSError as error:
        os.close(descriptor)
        if error.errno in _LOCK_UNSUPPORTED_ERRNOS:
            _warn_cannot_lock(warnings, machine_dir, error.strerror or str(error))
            return None
        raise
    return descriptor


def unlock_machine_dir(descriptor: int | None) -> None:
    """Release and close a lock descriptor from :func:`lock_machine_dir`."""
    if descriptor is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _warn_cannot_lock(
    warnings: list[str] | None, machine_dir: Path, reason: str
) -> None:
    """Append a lock-unsupported warning when ``warnings`` is provided."""
    if warnings is not None:
        warnings.append(f"cannot lock {machine_dir}: {reason}")


def prepare_dir(directory: Path, prepared_dirs: set[Path]) -> None:
    """Make ``directory`` below the machine directory ready to receive a file.

    A missing directory is created with mode 0700. An existing one must not be
    a symlink, because a link would send the file outside the archive.
    """
    if directory in prepared_dirs or directory == directory.parent:
        return
    prepare_dir(directory.parent, prepared_dirs)
    try:
        mode = os.lstat(directory).st_mode
    except FileNotFoundError:
        directory.mkdir(mode=0o700, exist_ok=True)
    else:
        if stat.S_ISLNK(mode):
            raise OSError(f"{directory} in the archive is a symbolic link")
    prepared_dirs.add(directory)


def prepare_temp_dir(temp_dir: Path, *, clear: bool) -> None:
    """Create the private temporary directory and empty it when ``clear`` is set."""
    try:
        mode = os.lstat(temp_dir).st_mode
    except FileNotFoundError:
        temp_dir.mkdir(mode=0o700, exist_ok=True)
        return
    if stat.S_ISLNK(mode):
        raise OSError(f"{temp_dir} in the archive is a symbolic link")
    if not stat.S_ISDIR(mode):
        raise OSError(f"{temp_dir} in the archive is not a directory")
    if clear:
        clear_temp_dir(temp_dir)


def clear_temp_dir(temp_dir: Path, *, remove_dir: bool = False) -> None:
    """Delete everything inside ``temp_dir`` without following symlinks."""
    try:
        mode = os.lstat(temp_dir).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        return
    with os.scandir(temp_dir) as entries:
        items = [(entry.path, entry.is_dir(follow_symlinks=False)) for entry in entries]
    for item_path, is_dir in items:
        try:
            if is_dir:
                shutil.rmtree(item_path)
            else:
                os.unlink(item_path)
        except FileNotFoundError:
            continue
    if remove_dir:
        try:
            temp_dir.rmdir()
        except OSError:
            pass


@contextmanager
def temporary_path(directory: Path) -> Generator[Path]:
    """Yield an empty file with mode 0600 and delete what is left of it."""
    handle, name = tempfile.mkstemp(dir=directory)
    os.close(handle)
    temporary = Path(name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)
        for suffix in SQLITE_COMPANION_SUFFIXES:
            temporary.with_name(temporary.name + suffix).unlink(missing_ok=True)


def ensure_private_file_mode(path: Path) -> None:
    """Set mode 0600 on ``path`` when the filesystem supports POSIX modes."""
    try:
        if stat.S_IMODE(os.lstat(path).st_mode) != 0o600:
            os.chmod(path, 0o600)
    except OSError:
        # Filesystems without POSIX permissions, such as exFAT, refuse chmod.
        return
