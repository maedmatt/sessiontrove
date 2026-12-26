"""Tests for the Antigravity CLI harness."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses._common import LINE_LIMIT
from sessiontrove.harnesses.antigravity_cli import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    CompactionRecord,
    CustomRecord,
    Session,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownRecord,
    UserRecord,
)
from sessiontrove.scan import scan_archive


def _write_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("create table steps (text)")
        connection.execute("insert into steps values ('hello')")
        connection.commit()


def _write_lines(path: Path, records: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [line if isinstance(line, str) else json.dumps(line) for line in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summaries_db(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            """
            CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                preview TEXT NOT NULL DEFAULT '',
                workspace_uris TEXT NOT NULL DEFAULT '[]',
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                nesting_depth INTEGER NOT NULL DEFAULT 0,
                non_top_level NUMERIC NOT NULL DEFAULT 0,
                spawner_conversation_id TEXT NOT NULL DEFAULT ''
            )
            """
        )
        for row in rows:
            connection.execute(
                """
                INSERT INTO conversation_summaries (
                    conversation_id,
                    title,
                    preview,
                    workspace_uris,
                    parent_conversation_id,
                    nesting_depth,
                    non_top_level,
                    spawner_conversation_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["conversation_id"],
                    row.get("title", ""),
                    row.get("preview", ""),
                    json.dumps(row.get("workspace_uris", [])),
                    row.get("parent_conversation_id", ""),
                    row.get("nesting_depth", 0),
                    row.get("non_top_level", 0),
                    row.get("spawner_conversation_id", ""),
                ),
            )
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


def test_find_discovers_sessions_prefers_full_and_skips_subagents(
    tmp_path: Path,
) -> None:
    """Full transcripts are preferred, subagents are excluded, DB stays read-only."""
    root = tmp_path / "archive"
    store = root / "mac/antigravity-cli"
    db_path = store / "conversation_summaries.db"
    _write_summaries_db(
        db_path,
        [
            {
                "conversation_id": "conv-1",
                "title": "Fix viewer",
                "workspace_uris": ["file:///work/my%20repo"],
            },
            {
                "conversation_id": "conv-2",
                "title": "Compact only",
                "preview": "fallback preview",
                "workspace_uris": ["file:///work/other"],
            },
            {
                "conversation_id": "conv-sub",
                "title": "Subagent task",
                "parent_conversation_id": "conv-1",
                "nesting_depth": 1,
                "non_top_level": 1,
                "spawner_conversation_id": "conv-1",
            },
        ],
    )

    # conv-1 has both transcript_full.jsonl and transcript.jsonl; full wins.
    _write_lines(
        store / "brain/conv-1/.system_generated/logs/transcript_full.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-01T10:00:00Z",
                "content": "  inspect   the   parser  ",
            }
        ],
    )
    _write_lines(
        store / "brain/conv-1/.system_generated/logs/transcript.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-01T10:00:00Z",
                "content": "compact version",
            }
        ],
    )

    # conv-2 has only transcript.jsonl and no USER_INPUT line, using DB preview.
    _write_lines(
        store / "brain/conv-2/.system_generated/logs/transcript.jsonl",
        [
            {
                "step_index": 0,
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-02T11:00:00Z",
                "content": "boot",
            }
        ],
    )

    # conv-sub is a subagent and must be omitted.
    _write_lines(
        store / "brain/conv-sub/.system_generated/logs/transcript_full.jsonl",
        [
            {
                "step_index": 0,
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-01T10:01:00Z",
                "content": "delegated",
            }
        ],
    )

    # Empty file and symlink must be skipped.
    empty = store / "brain/conv-empty/.system_generated/logs/transcript_full.jsonl"
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.write_text("", encoding="utf-8")
    outside = tmp_path / "outside.jsonl"
    _write_lines(outside, [{"type": "USER_INPUT", "content": "outside"}])
    link = store / "brain/conv-link/.system_generated/logs/transcript_full.jsonl"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)

    found = scan_archive(root, (HARNESS,))

    assert [session.session_id for session in found] == ["conv-1", "conv-2"]
    first, second = found
    assert first.path.name == "transcript_full.jsonl"
    assert first.title == "Fix viewer"
    assert first.preview == "inspect the parser"
    assert first.cwd == "/work/my repo"
    assert first.started == "2026-12-01T10:00:00Z"
    assert second.path.name == "transcript.jsonl"
    assert second.title == "Compact only"
    assert second.preview == "fallback preview"
    assert second.cwd == "/work/other"
    assert not (store / "conversation_summaries.db-wal").exists()
    assert not (store / "conversation_summaries.db-shm").exists()


def test_find_tolerates_corrupt_summaries_database(tmp_path: Path) -> None:
    """A damaged ``conversation_summaries.db`` does not break session listing."""
    root = tmp_path / "archive"
    store = root / "mac/antigravity-cli"
    (store / "conversation_summaries.db").parent.mkdir(parents=True, exist_ok=True)
    (store / "conversation_summaries.db").write_bytes(b"not a sqlite database")
    _write_lines(
        store / "brain/conv-1/.system_generated/logs/transcript.jsonl",
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-03T09:00:00Z",
                "content": "hello",
            }
        ],
    )

    found = scan_archive(root, (HARNESS,))

    assert [session.session_id for session in found] == ["conv-1"]
    assert found[0].title is None
    assert found[0].preview == "hello"


def test_parse_converts_all_record_types_and_matches_tool_names(tmp_path: Path) -> None:
    """All Antigravity CLI record types convert cleanly and keep tool names."""
    store = tmp_path / "antigravity-cli"
    _write_summaries_db(
        store / "conversation_summaries.db",
        [
            {
                "conversation_id": "conv-1",
                "title": "Run checks",
                "workspace_uris": ["file:///work/project"],
            }
        ],
    )
    transcript = store / "brain/conv-1/.system_generated/logs/transcript_full.jsonl"
    _write_lines(
        transcript,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-01T10:00:00Z",
                "content": "check this image",
                "media": [{"mime_type": "image/png", "uri": "/tmp/shot.png"}],
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-01T10:00:05Z",
                "status": "DONE",
                "model": "gemini-3-pro",
                "input_tokens": 120,
                "output_tokens": 45,
                "cache_read_tokens": 1000,
                "thinking": "let me inspect the file",
                "content": "Checking now.",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": "/work/project/a.py"}},
                    {"name": "run_command", "args": {"CommandLine": "pytest"}},
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "created_at": "2026-12-01T10:00:06Z",
                "status": "DONE",
                "content": "file contents",
                "media": [{"mime_type": "image/jpeg", "uri": "file:///tmp/page.jpg"}],
            },
            {
                "step_index": 3,
                "type": "GENERIC",
                "created_at": "2026-12-01T10:00:08Z",
                "status": "DONE",
                "content": "1 failed",
                "exit_code": 1,
            },
            {
                "step_index": 4,
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-01T10:00:09Z",
                "content": "notice",
            },
            {
                "step_index": 5,
                "type": "CHECKPOINT",
                "created_at": "2026-12-01T10:00:10Z",
                "content": "compacted summary",
                "input_tokens": 500,
                "cache_read_tokens": 50000,
            },
            {
                "step_index": 6,
                "type": "ERROR_MESSAGE",
                "created_at": "2026-12-01T10:00:11Z",
                "error": "rate limit",
                "error_code": 429,
            },
            {
                "step_index": 7,
                "type": "FUTURE_TYPE",
                "created_at": "2026-12-01T10:00:12Z",
                "payload": 1,
            },
            "not json",
        ],
    )

    parsed = HARNESS.parse(Session(path=transcript))

    assert parsed.agent == "antigravity-cli"
    assert parsed.session_id == "conv-1"
    assert parsed.title == "Run checks"
    assert parsed.cwd == "/work/project"
    assert parsed.started == "2026-12-01T10:00:00Z"
    assert [type(entry) for entry in parsed.records] == [
        UserRecord,
        AssistantRecord,
        ToolResultRecord,
        ToolResultRecord,
        CustomRecord,
        CompactionRecord,
        CustomRecord,
        UnknownRecord,
        UnknownRecord,
    ]

    user, planner, read_out, cmd_out, system, compact, error, unknown, bad = (
        parsed.records
    )
    assert isinstance(user, UserRecord)
    assert user.parts == (
        TextPart(text="check this image"),
        AttachmentPart(name="shot.png", mime_type="image/png"),
    )
    assert isinstance(planner, AssistantRecord)
    assert planner.model == "gemini-3-pro"
    assert planner.parts == (
        ThinkingPart(text="let me inspect the file"),
        TextPart(text="Checking now."),
        ToolCallPart(name="read_file", arguments={"Path": "/work/project/a.py"}),
        ToolCallPart(name="run_command", arguments={"CommandLine": "pytest"}),
    )
    assert isinstance(read_out, ToolResultRecord)
    assert read_out.tool_name == "read_file"
    assert read_out.is_error is False
    assert read_out.parts == (
        TextPart(text="file contents"),
        AttachmentPart(name="page.jpg", mime_type="image/jpeg"),
    )
    assert isinstance(cmd_out, ToolResultRecord)
    assert cmd_out.tool_name == "run_command"
    assert cmd_out.is_error is True
    assert isinstance(system, CustomRecord)
    assert system.custom_type == "system_message"
    assert isinstance(compact, CompactionRecord)
    assert compact.summary == "compacted summary"
    assert compact.tokens_before == 50500
    assert isinstance(error, CustomRecord)
    assert error.custom_type == "error"
    assert error.raw == {"error": "rate limit", "error_code": 429}
    assert isinstance(unknown, UnknownRecord)
    assert unknown.raw["type"] == "FUTURE_TYPE"
    assert isinstance(bad, UnknownRecord)
    assert bad.raw == "not json"


def test_parse_raises_os_error_for_missing_file(tmp_path: Path) -> None:
    """Missing transcript files raise ``OSError`` from ``parse()``."""
    with pytest.raises(OSError):
        HARNESS.parse(Session(path=tmp_path / "missing.jsonl"))


def test_find_lists_session_with_overlong_first_line(tmp_path: Path) -> None:
    """A transcript whose first line exceeds 64 KB is still listed."""
    store = tmp_path / "antigravity-cli"
    transcript = store / "brain/conv-big/.system_generated/logs/transcript_full.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        json.dumps(
            {
                "type": "USER_INPUT",
                "created_at": "2026-03-01T10:00:00Z",
                "content": "<USER_REQUEST>"
                + "a" * (LINE_LIMIT + 1)
                + "</USER_REQUEST>",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    found = list(HARNESS.find_sessions(store))

    assert [session.session_id for session in found] == ["conv-big"]


def test_brain_skips_temporary_and_lock_files(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """``*.tmp`` and ``*.lock`` files inside ``brain`` are not archived."""
    home = tmp_path / "home"
    brain = home / ".gemini/antigravity-cli/brain/conv-1"
    write(brain / "note.md", "keep")
    write(brain / "partial.tmp", "skip")
    write(brain / "active.lock", "skip")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"antigravity-cli": 1}
    archived = destination / machine / "antigravity-cli/brain/conv-1"
    assert (archived / "note.md").is_file()
    assert not (archived / "partial.tmp").exists()
    assert not (archived / "active.lock").exists()


def test_media_only_first_user_turn_keeps_user_starter(tmp_path: Path) -> None:
    """A media-only first USER_INPUT keeps starter ``user`` before a peer turn."""
    store = tmp_path / "antigravity-cli"
    transcript = store / "brain/conv-img/.system_generated/logs/transcript_full.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "created_at": "2026-03-01T10:00:00Z",
                        "media": [
                            {"uri": "file:///tmp/shot.png", "mime_type": "image/png"}
                        ],
                    }
                ),
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "created_at": "2026-03-01T10:01:00Z",
                        "content": "[from peer] follow up",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    [session] = list(HARNESS.find_sessions(store))
    first_user = HARNESS.parse(session).records[0]

    assert isinstance(first_user, UserRecord)
    assert (first_user.author, first_user.sender) == ("user", None)
    assert (session.author, session.sender) == ("user", None)
    assert session.preview == "[from peer] follow up"
