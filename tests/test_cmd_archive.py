"""Tests for :mod:`sessiontrove.cmd_archive` and :mod:`sessiontrove.cmd_view`."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.cmd_archive import run_archive
from sessiontrove.cmd_view import run_view
from sessiontrove.harness import Harness, Source


def test_run_archive_json_prints_report_and_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``archive --json`` returns structured counts and a ``next`` list command."""
    session = tmp_path / "source/session.jsonl"
    write(session, "conversation")
    source = Source(path=session.parent, target=Path("sessions"))
    monkeypatch.setattr(
        "sessiontrove.cmd_archive.load_harnesses",
        lambda: (make_harness("pi", source),),
    )
    destination = tmp_path / "archive"

    code = run_archive(
        explicit_archive=destination,
        machine="m",
        harness_names=(),
        dry_run=False,
        as_json=True,
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["harnesses"] == {"pi": {"updated": 1, "previous_kept": 0}}
    assert payload["next"] == f"sessiontrove list --archive {destination}"


def test_run_view_warns_when_stale_and_calls_serve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``view`` checks freshness on stderr and delegates to :func:`serve`."""
    archive = tmp_path / "arc"
    machine_dir = archive / "laptop"
    machine_dir.mkdir(parents=True)
    old_ts = 1_700_000_000.0
    os.utime(machine_dir, (old_ts, old_ts))

    calls: list[tuple[Path, int, bool]] = []

    def fake_serve(root: Path, port: int, *, open_browser: bool) -> int:
        calls.append((root, port, open_browser))
        return 0

    monkeypatch.setattr("sessiontrove.cmd_view.serve", fake_serve)

    code = run_view(explicit_archive=archive, port=8123, no_browser=True)

    assert code == 0
    assert calls == [(archive, 8123, False)]
    assert "sessiontrove archive" in capsys.readouterr().err
