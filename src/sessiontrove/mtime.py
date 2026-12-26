"""Measuring and comparing the modification-time step of a filesystem."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Steps in which filesystems store modification times: 1 ns on APFS and ext4,
# 100 ns on NTFS, 10 ms on exFAT, 1 s on HFS+, 2 s on FAT.
_MTIME_STEPS_NS = (
    1,
    100,
    1_000,
    1_000_000,
    10_000_000,
    1_000_000_000,
    2_000_000_000,
)
# A time with a non-zero digit at every step above and an odd second, so the
# time that the filesystem stores for it shows the step of that filesystem.
_PROBE_MTIME_NS = 1_234_567_891_234_567_891


def measure_mtime_step(
    directory: Path, *, temporary_prefix: str = ".sessiontrove-"
) -> int:
    """Return the step in which the filesystem of ``directory`` stores times."""
    handle, name = tempfile.mkstemp(dir=directory, prefix=temporary_prefix)
    os.close(handle)
    probe = Path(name)
    try:
        os.utime(probe, ns=(_PROBE_MTIME_NS, _PROBE_MTIME_NS))
        stored_ns = os.stat(probe).st_mtime_ns
    finally:
        probe.unlink(missing_ok=True)
    return _guess_mtime_step(stored_ns)


def estimate_mtime_step(machine_dir: Path) -> int:
    """Return the time step of the archive filesystem without writing to it.

    A dry run cannot write the probe file. It takes the smallest step that the
    times of the machine directory and of its entries allow, which is exact
    as soon as one of them has a time between two coarse steps.
    """
    try:
        with os.scandir(machine_dir) as entries:
            stored = [
                entry.stat(follow_symlinks=False).st_mtime_ns for entry in entries
            ]
        stored.append(os.lstat(machine_dir).st_mtime_ns)
    except OSError:
        return 1
    return min(_guess_mtime_step(stored_ns) for stored_ns in stored)


def is_same_mtime(source_ns: int, archived_ns: int, step_ns: int) -> bool:
    """Return whether ``archived_ns`` is ``source_ns`` stored in steps of ``step_ns``.

    A filesystem either truncates a time to its step or rounds it, so the
    stored time is the multiple of the step below or above the source time.
    """
    below_ns = source_ns - source_ns % step_ns
    if below_ns == source_ns:
        return archived_ns == source_ns
    return archived_ns in (below_ns, below_ns + step_ns)


def _guess_mtime_step(stored_ns: int) -> int:
    """Return the largest known step that the stored time is a multiple of."""
    return max(step for step in _MTIME_STEPS_NS if stored_ns % step == 0)
