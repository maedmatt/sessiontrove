"""Tests for the Antigravity CLI harness."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.antigravity_cli import HARNESS


def _write_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("create table steps (text)")
        connection.execute("insert into steps values ('hello')")
        connection.commit()


def test_archives_conversations_transcripts_and_history_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Databases, brain files, annotations, and the history are copied."""
    home = tmp_path / "home"
    cli_dir = home / ".gemini/antigravity-cli"
    _write_database(cli_dir / "conversations/one.db")
    write(cli_dir / "conversations/one.db-wal", "write-ahead log")
    write(cli_dir / "conversations/legacy.pb")
    write(cli_dir / "implicit/background.pb", "not started by the user")
    _write_database(cli_dir / "conversation_summaries.db")
    write(cli_dir / "brain/one/.system_generated/logs/transcript.jsonl")
    write(cli_dir / "brain/one/.system_generated/steps/3/output.txt")
    write(cli_dir / "brain/one/.user_uploaded/photo.png")
    write(cli_dir / "brain/one/scratch/draft.py", "working file")
    write(cli_dir / "annotations/one.pbtxt")
    write(cli_dir / "history.jsonl", '{"display":"old prompt"}\n')
    write(cli_dir / "settings.json", "not a conversation")
    write(cli_dir / "log/cli.log", "not a conversation")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.failures == []
    assert report.num_copied == {"antigravity-cli": 8}
    assert list_files(destination / machine / "antigravity-cli") == {
        "annotations/one.pbtxt",
        "brain/one/.system_generated/logs/transcript.jsonl",
        "brain/one/.system_generated/steps/3/output.txt",
        "brain/one/.user_uploaded/photo.png",
        "conversation_summaries.db",
        "conversations/legacy.pb",
        "conversations/one.db",
        "history.jsonl",
    }
    archived_db = destination / machine / "antigravity-cli/conversations/one.db"
    with closing(sqlite3.connect(archived_db)) as connection:
        assert connection.execute("select text from steps").fetchall() == [("hello",)]
