"""Tests for the Amp harness."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.amp import HARNESS


def test_sources_honor_xdg_data_home_on_linux_only(tmp_path: Path) -> None:
    """``XDG_DATA_HOME`` moves Amp data on Linux and is ignored on macOS."""
    home = tmp_path / "home"
    xdg_data = tmp_path / "xdg-data"

    linux_host = Host(
        home=home, environ={"XDG_DATA_HOME": str(xdg_data)}, platform="linux"
    )
    assert [source.path for source in HARNESS.sources(linux_host)] == [
        xdg_data / "amp/threads",
        xdg_data / "amp/history.jsonl",
    ]

    darwin_host = Host(
        home=home, environ={"XDG_DATA_HOME": str(xdg_data)}, platform="darwin"
    )
    assert [source.path for source in HARNESS.sources(darwin_host)] == [
        home / ".local/share/amp/threads",
        home / ".local/share/amp/history.jsonl",
    ]


def test_archives_threads_and_history_without_secrets(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Thread JSON files and prompt history are copied; secrets and state are not."""
    home = tmp_path / "home"
    amp_dir = home / ".local/share/amp"
    write(amp_dir / "threads/T-one.json", '{"id":"T-one"}')
    write(amp_dir / "threads/notes.txt", "not a thread")
    write(amp_dir / "history.jsonl", '{"prompt":"hello"}\n')
    write(amp_dir / "secrets.json", "secret")
    write(amp_dir / "session.json", "ephemeral")
    write(amp_dir / "device-id.json", "device")
    write(amp_dir / "last-threads/abc", "pointer")
    destination = tmp_path / "archive"

    report = archive(
        destination, machine, (HARNESS,), host=Host(home=home, platform="darwin")
    )

    assert report.failures == []
    assert report.num_copied == {"amp": 2}
    assert list_files(destination / machine / "amp") == {
        "history.jsonl",
        "threads/T-one.json",
    }
