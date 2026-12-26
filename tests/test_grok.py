"""Tests for the Grok harness."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.grok import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    CustomRecord,
    ImagePart,
    Session,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownPart,
    UnknownRecord,
    UserRecord,
)
from sessiontrove.scan import scan_archive


def _write_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("create table ItemTable (key text primary key, value text)")
        connection.execute("insert into ItemTable values ('k', 'v')")
        connection.commit()


def _write_lines(path: Path, records: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [line if isinstance(line, str) else json.dumps(line) for line in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_sources_honor_grok_home(tmp_path: Path) -> None:
    """``GROK_HOME`` moves every Grok source."""
    grok_home = tmp_path / "grok-home"
    host = Host(home=tmp_path / "home", environ={"GROK_HOME": str(grok_home)})

    assert [source.path for source in HARNESS.sources(host)] == [
        grok_home / "sessions",
        grok_home / "agent-host/sessions",
        grok_home / "agent-host/sessions",
        grok_home / "agent-host/projects",
        grok_home / "projects",
    ]


def test_archives_sessions_databases_transcripts_and_tool_outputs_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Selected session stores are copied; locks, search index, and auth are skipped."""
    home = tmp_path / "home"
    grok_dir = home / ".grok"
    write(grok_dir / "sessions/proj/s1/events.jsonl")
    write(grok_dir / "sessions/proj/s1/summary.json")
    write(grok_dir / "sessions/proj/s1/summary.json.lock", "lock")
    write(grok_dir / "sessions/proj/prompt_history.jsonl")
    _write_database(grok_dir / "sessions/session_search.sqlite")
    write(grok_dir / "sessions/session_search.sqlite-wal", "index wal")
    _write_database(grok_dir / "agent-host/sessions/s1/session.sqlite")
    write(grok_dir / "agent-host/sessions/s1/meta.json")
    write(grok_dir / "agent-host/sessions/s1/usage.json.lock", "lock")
    write(grok_dir / "agent-host/sessions/s1/grok-session-model", "state")
    write(grok_dir / "agent-host/daemon-1.remote-settings.json", "daemon")
    write(grok_dir / "agent-host/projects/.agent-data-cleanup-2026-12-25", "marker")
    write(
        grok_dir / "agent-host/projects/proj/agent-transcripts/s1/s1.jsonl",
        "transcript",
    )
    write(grok_dir / "agent-host/projects/proj/other/skip.txt", "skip")
    write(grok_dir / "projects/proj/agent-tools/tool-1.txt", "tool output")
    write(grok_dir / "projects/proj/terminals/1.txt", "terminal")
    write(grok_dir / "auth.json", "secret")
    write(grok_dir / "worktrees.db", "not a session")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.failures == []
    assert report.num_copied == {"grok": 7}
    assert list_files(destination / machine / "grok") == {
        "agent-host/projects/proj/agent-transcripts/s1/s1.jsonl",
        "agent-host/sessions/s1/meta.json",
        "agent-host/sessions/s1/session.sqlite",
        "projects/proj/agent-tools/tool-1.txt",
        "sessions/proj/prompt_history.jsonl",
        "sessions/proj/s1/events.jsonl",
        "sessions/proj/s1/summary.json",
    }
    archived_db = destination / machine / "grok/agent-host/sessions/s1/session.sqlite"
    with closing(sqlite3.connect(archived_db)) as connection:
        assert connection.execute("select key, value from ItemTable").fetchall() == [
            ("k", "v")
        ]


def test_find_discovers_agent_host_and_legacy_sessions_once(tmp_path: Path) -> None:
    """Agent-host and legacy sessions are listed, deduplicated, and cleaned."""
    root = tmp_path / "archive"
    store = root / "mac/grok"

    # Agent-host session with meta.json and <user_query> wrapper.
    _write_lines(
        store / "agent-host/projects/proj/agent-transcripts/s1/s1.jsonl",
        [
            {
                "role": "user",
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "<timestamp>Mon, Dec 1</timestamp>\n"
                                "<user_query>  check   status </user_query>"
                            ),
                        }
                    ]
                },
            }
        ],
    )
    _write_json(
        store / "agent-host/sessions/s1/meta.json",
        {
            "sessionId": "s1",
            "title": "Status check",
            "createdAtMs": 1_765_000_000_000,
            "workspacePaths": ["/work/proj"],
            "schemaVersion": 1,
        },
    )

    # Duplicate of s1 in legacy store: must not be listed twice.
    _write_lines(
        store / "sessions/proj/s1/chat_history.jsonl",
        [{"type": "user", "content": "duplicate"}],
    )
    _write_json(
        store / "sessions/proj/s1/summary.json",
        {"info": {"id": "s1", "cwd": "/work/proj"}},
    )

    # Unique legacy session with synthetic reminder before typed prompt.
    _write_lines(
        store / "sessions/proj/s2/chat_history.jsonl",
        [
            {"type": "system", "content": "system prompt"},
            {
                "type": "user",
                "synthetic_reason": "system_reminder",
                "content": [{"type": "text", "text": "reminder"}],
            },
            {
                "type": "user",
                "content": [{"type": "text", "text": "  fix the build  "}],
            },
        ],
    )
    _write_json(
        store / "sessions/proj/s2/summary.json",
        {
            "info": {"id": "s2", "cwd": "/work/legacy"},
            "session_summary": "Build fix",
            "created_at": "2026-12-01T10:00:00Z",
            "current_model_id": "grok-4",
        },
    )

    # Skipped: empty transcript, subagent transcript, corrupt file, and symlink.
    empty = store / "agent-host/projects/proj/agent-transcripts/empty/empty.jsonl"
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.write_text("", encoding="utf-8")
    _write_lines(
        store / "agent-host/projects/proj/agent-transcripts/s1/subagents/a.jsonl",
        [{"role": "user", "message": {"content": "subagent"}}],
    )
    bad = store / "agent-host/projects/proj/agent-transcripts/bad/bad.jsonl"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("not json\n", encoding="utf-8")
    outside = tmp_path / "outside.jsonl"
    _write_lines(outside, [{"role": "user", "message": {"content": "outside"}}])
    link = store / "agent-host/projects/proj/agent-transcripts/lnk/lnk.jsonl"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)

    found = scan_archive(root, (HARNESS,))

    assert [session.session_id for session in found] == ["s1", "s2"]
    first, second = found
    assert first.title == "Status check"
    assert first.preview == "check status"
    assert first.cwd == "/work/proj"
    assert first.started == "2025-12-06T05:46:40+00:00"
    assert second.title == "Build fix"
    assert second.preview == "fix the build"
    assert second.cwd == "/work/legacy"
    assert second.started == "2026-12-01T10:00:00Z"


def test_parse_agent_host_transcript_converts_messages_tools_and_unknowns(
    tmp_path: Path,
) -> None:
    """Agent-host transcripts map user, assistant, tool, and fallback records."""
    store = tmp_path / "grok"
    transcript = store / "agent-host/projects/proj/agent-transcripts/s1/s1.jsonl"
    _write_json(
        store / "agent-host/sessions/s1/meta.json",
        {
            "sessionId": "s1",
            "title": "Inspect repo",
            "createdAtMs": 1_765_000_000_000,
            "updatedAtMs": 1_765_000_060_000,
            "workspacePaths": ["/work/repo"],
            "schemaVersion": 1,
        },
    )
    _write_lines(
        transcript,
        [
            {"role": "user", "message": {"content": "list files"}},
            {
                "role": "assistant",
                "message": {
                    "model": "grok-code",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "thinking", "thinking": "check workspace"},
                        {"type": "text", "text": "Running ls."},
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "Shell",
                            "input": {"command": "ls"},
                        },
                        {"type": "custom_widget", "value": 42},
                    ],
                },
            },
            {
                "role": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "is_error": False,
                            "content": [
                                {"type": "text", "text": "README.md"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "aGk=",
                                    },
                                },
                            ],
                        }
                    ]
                },
            },
            {"unexpected": True},
            "broken line",
        ],
    )

    parsed = HARNESS.parse(Session(path=transcript))

    assert parsed.agent == "grok"
    assert parsed.session_id == "s1"
    assert parsed.title == "Inspect repo"
    assert parsed.cwd == "/work/repo"
    assert parsed.started == "2025-12-06T05:46:40+00:00"
    assert [type(entry) for entry in parsed.records] == [
        UserRecord,
        AssistantRecord,
        ToolResultRecord,
        UnknownRecord,
        UnknownRecord,
    ]

    user, assistant, result, unknown_obj, unknown_line = parsed.records
    assert isinstance(user, UserRecord)
    assert user.parts == (TextPart(text="list files"),)
    assert isinstance(assistant, AssistantRecord)
    assert assistant.model == "grok-code"
    assert assistant.parts == (
        ThinkingPart(text="check workspace"),
        TextPart(text="Running ls."),
        ToolCallPart(name="Shell", arguments={"command": "ls"}),
        UnknownPart(raw={"type": "custom_widget", "value": 42}),
    )
    assert isinstance(result, ToolResultRecord)
    assert result.tool_name == "Shell"
    assert result.is_error is False
    assert result.parts == (
        TextPart(text="README.md"),
        ImagePart(mime_type="image/png", data="aGk="),
    )
    assert isinstance(unknown_obj, UnknownRecord)
    assert unknown_obj.raw == {"unexpected": True}
    assert isinstance(unknown_line, UnknownRecord)
    assert unknown_line.raw == "broken line"


def test_parse_legacy_chat_history_converts_system_synthetic_and_messages(
    tmp_path: Path,
) -> None:
    """Legacy ``chat_history.jsonl`` files use ``summary.json`` and convert turns."""
    session_dir = tmp_path / "grok/sessions/proj/s2"
    history = session_dir / "chat_history.jsonl"
    _write_json(
        session_dir / "summary.json",
        {
            "info": {"id": "s2", "cwd": "/work/legacy"},
            "session_summary": "Legacy run",
            "created_at": "2026-12-01T10:00:00Z",
            "current_model_id": "grok-4",
        },
    )
    _write_lines(
        history,
        [
            {"type": "system", "content": "system instructions"},
            {
                "type": "user",
                "synthetic_reason": "system_reminder",
                "content": [{"type": "text", "text": "reminder"}],
            },
            {"type": "user", "content": [{"type": "text", "text": "run tests"}]},
            {"type": "assistant", "content": [{"type": "text", "text": "Checking."}]},
        ],
    )

    parsed = HARNESS.parse(Session(path=history))

    assert parsed.session_id == "s2"
    assert parsed.title == "Legacy run"
    assert parsed.cwd == "/work/legacy"
    assert [type(entry) for entry in parsed.records] == [
        CustomRecord,
        CustomRecord,
        UserRecord,
        AssistantRecord,
    ]
    sys_rec, synth_rec, user_rec, assistant_rec = parsed.records
    assert isinstance(sys_rec, CustomRecord) and sys_rec.custom_type == "system"
    assert (
        isinstance(synth_rec, CustomRecord)
        and synth_rec.custom_type == "system_reminder"
    )
    assert isinstance(user_rec, UserRecord)
    assert isinstance(assistant_rec, AssistantRecord)
    assert assistant_rec.model == "grok-4"
    assert assistant_rec.parts == (TextPart(text="Checking."),)


def test_parse_raises_os_error_for_missing_file(tmp_path: Path) -> None:
    """Missing transcript files raise ``OSError`` from ``parse()``."""
    with pytest.raises(OSError):
        HARNESS.parse(Session(path=tmp_path / "missing.jsonl"))


def test_find_falls_back_to_jsonl_timestamp_without_sidecar_meta(
    tmp_path: Path,
) -> None:
    """Without ``summary.json``, ``Session.started`` comes from transcript records."""
    store = tmp_path / "grok"
    history = store / "sessions/proj/s-no-meta/chat_history.jsonl"
    _write_lines(
        history,
        [
            {
                "type": "user",
                "timestamp": "2026-04-01T12:00:00Z",
                "content": [{"type": "text", "text": "hello"}],
            }
        ],
    )

    [session] = list(HARNESS.find_sessions(store))

    assert session.started == "2026-04-01T12:00:00Z"


def test_image_only_first_user_turn_keeps_user_starter(tmp_path: Path) -> None:
    """An image-only first user turn keeps starter ``user`` before a peer turn."""
    store = tmp_path / "grok"
    history = store / "sessions/proj/s-img/chat_history.jsonl"
    _write_lines(
        history,
        [
            {
                "type": "user",
                "timestamp": "2026-04-01T12:00:00Z",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "aGk=",
                        },
                    }
                ],
            },
            {
                "type": "user",
                "timestamp": "2026-04-01T12:01:00Z",
                "content": [{"type": "text", "text": "[from peer] follow up"}],
            },
        ],
    )

    [session] = list(HARNESS.find_sessions(store))
    first_user = HARNESS.parse(session).records[0]

    assert isinstance(first_user, UserRecord)
    assert (first_user.author, first_user.sender) == ("user", None)
    assert (session.author, session.sender) == ("user", None)
    assert session.preview == "[from peer] follow up"
