"""Tests for :mod:`sessiontrove.mtime`."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.mtime import (
    estimate_mtime_step,
    is_same_mtime,
    measure_mtime_step,
)


@pytest.mark.parametrize(
    ("source_ns", "archived_ns", "step_ns", "expected"),
    [
        (1_795_164_633_914_309_357, 1_795_164_633_914_309_357, 1, True),
        (1_795_164_633_914_309_357, 1_795_164_633_914_309_358, 1, False),
        (1_795_164_633_914_309_357, 1_795_164_633_910_000_000, 10_000_000, True),
        (1_795_164_633_914_309_357, 1_795_164_633_920_000_000, 10_000_000, True),
        (1_795_164_633_914_309_357, 1_795_164_633_900_000_000, 10_000_000, False),
        (1_795_164_633_000_000_000, 1_795_164_632_000_000_000, 2_000_000_000, True),
        (1_795_164_634_000_000_000, 1_795_164_632_000_000_000, 2_000_000_000, False),
    ],
)
def test_archived_time_is_compared_in_the_step_of_the_archive(
    source_ns: int, archived_ns: int, step_ns: int, expected: bool
) -> None:
    """A stored time equals the source time truncated or rounded to the step."""
    assert is_same_mtime(source_ns, archived_ns, step_ns) is expected


def test_measures_the_time_step_of_the_archive_filesystem(tmp_path: Path) -> None:
    """The probe finds a step that the filesystem of the tests can store."""
    probe = tmp_path / "probe"
    probe.touch()

    step_ns = measure_mtime_step(probe)

    assert step_ns in (1, 100, 1_000, 1_000_000, 10_000_000, 10**9, 2 * 10**9)


def test_estimates_the_time_step_without_writing(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """Estimation uses existing entry times and falls back to 1 ns when absent."""
    assert estimate_mtime_step(tmp_path / "missing") == 1

    entry = tmp_path / "entry"
    write(entry)
    os.utime(entry, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))
    os.utime(tmp_path, ns=(1_700_000_002_000_000_000, 1_700_000_002_000_000_000))

    assert estimate_mtime_step(tmp_path) == 1_000_000_000
