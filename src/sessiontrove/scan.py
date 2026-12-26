"""Archive directory scanning for the viewer."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

from sessiontrove.harness import Harness
from sessiontrove.harnesses._common import timestamp_from_epoch
from sessiontrove.records import Session


def list_machine_dirs(root: Path) -> list[tuple[str, Path]]:
    """Return ``(machine, directory)`` pairs below ``root``.

    ``root`` may be an archive, which holds one directory per machine, or one
    machine directory. The result starts with ``root`` itself under the machine
    name ``""`` and continues with its non-hidden, non-symlink subdirectories
    in name order.
    """
    if root.is_symlink() or not root.is_dir():
        return []
    try:
        children = sorted(root.iterdir())
    except OSError:
        return []
    found = [("", root)]
    found += [
        (child.name, child)
        for child in children
        if not child.name.startswith(".") and not child.is_symlink() and child.is_dir()
    ]
    return found


def scan_archive(root: Path, harnesses: Sequence[Harness]) -> list[Session]:
    """Return every session found below ``root`` across ``harnesses``.

    Handles archive normalization, machine directories, symlink exclusion,
    hidden directory exclusion, and stamps ``id``, ``agent``, and ``machine``
    onto each returned :class:`Session`.
    """
    root = root.absolute()
    if root.is_symlink() or not root.is_dir():
        return []
    machine_dirs = list_machine_dirs(root)
    found: list[Session] = []
    for harness in harnesses:
        try:
            stores = list(_harness_store_dirs(harness, root, machine_dirs))
        except Exception as error:
            message = f"cannot list the sessions of {harness.name}: {error!r}"
            warnings.warn(message, UserWarning, stacklevel=2)
            continue
        for machine, store_dir in stores:
            try:
                _collect_store_sessions(harness, root, machine, store_dir, found)
            except Exception as error:
                # One failing store must not hide other stores or harnesses.
                message = f"cannot list the sessions of {harness.name}: {error!r}"
                warnings.warn(message, UserWarning, stacklevel=2)
    return found


def _collect_store_sessions(
    harness: Harness,
    root: Path,
    machine: str,
    store_dir: Path,
    found: list[Session],
) -> None:
    """Append stamped sessions from one harness store directory to ``found``."""
    known_ids: set[str] = set()
    for session in harness.find_sessions(store_dir):
        if session.path.is_symlink() or not session.path.is_file():
            continue
        relative = session.path.relative_to(root).as_posix()
        session_id = (
            f"{harness.name}:{relative}#{session.key}" if session.key else relative
        )
        if session_id in known_ids:
            message = f"skipped a second session with the id {session_id!r}"
            warnings.warn(message, UserWarning, stacklevel=2)
            continue
        known_ids.add(session_id)
        updated = session.updated or _file_updated(session.path)
        found.append(
            replace(
                session,
                id=session_id,
                agent=harness.name,
                machine=machine,
                updated=updated,
            )
        )


def _harness_store_dirs(
    harness: Harness, root: Path, machine_dirs: Sequence[tuple[str, Path]]
) -> Iterator[tuple[str, Path]]:
    """Yield ``(machine, store_dir)`` pairs for one harness."""
    custom = harness.store_dirs(root)
    if custom is not None:
        yield from custom
        return
    for machine, base in machine_dirs:
        store_dir = base / harness.name
        if not store_dir.is_symlink() and store_dir.is_dir():
            yield machine, store_dir


def _file_updated(path: Path) -> str | None:
    """Return the ISO 8601 UTC modification time of ``path``, or None."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return timestamp_from_epoch(mtime)
