"""Tests for the OpenCode harness."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.opencode import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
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
        connection.execute("pragma journal_mode=wal")
        connection.execute("create table session (id text primary key)")
        connection.execute("insert into session values ('ses_1')")
        connection.commit()


def _create_full_database(
    path: Path,
    sessions: list[tuple[Any, ...]],
    messages: list[tuple[Any, ...]],
    parts: list[tuple[Any, ...]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "CREATE TABLE session ("
            "id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, "
            "title TEXT, version TEXT, time_created INTEGER, time_updated INTEGER)"
        )
        connection.execute(
            "CREATE TABLE message ("
            "id TEXT PRIMARY KEY, session_id TEXT, "
            "time_created INTEGER, time_updated INTEGER, data TEXT)"
        )
        connection.execute(
            "CREATE TABLE part ("
            "id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, "
            "time_created INTEGER, time_updated INTEGER, data TEXT)"
        )
        connection.executemany(
            "INSERT INTO session VALUES (?, ?, ?, ?, ?, ?, ?)", sessions
        )
        connection.executemany("INSERT INTO message VALUES (?, ?, ?, ?, ?)", messages)
        connection.executemany("INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)", parts)
        connection.commit()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_sources_honor_xdg_data_home(tmp_path: Path) -> None:
    """``XDG_DATA_HOME`` moves both the database and legacy storage sources."""
    xdg_data = tmp_path / "xdg-data"
    host = Host(home=tmp_path / "home", environ={"XDG_DATA_HOME": str(xdg_data)})

    assert [source.path for source in HARNESS.sources(host)] == [
        xdg_data / "opencode/opencode.db",
        xdg_data / "opencode/storage",
    ]


def test_archives_database_and_storage_json_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Only ``opencode.db`` and JSON files under ``storage`` are copied."""
    home = tmp_path / "home"
    data_dir = home / ".local/share/opencode"
    _write_database(data_dir / "opencode.db")
    write(data_dir / "storage/session/global/ses_1.json", '{"id":"ses_1"}')
    write(data_dir / "storage/message/ses_1/msg_1.json", '{"id":"msg_1"}')
    write(data_dir / "storage/part/msg_1/prt_1.json", '{"id":"prt_1"}')
    write(data_dir / "storage/todo/ses_1.json", "[]")
    write(data_dir / "storage/migration", "1")
    write(data_dir / "auth.json", "secret")
    write(data_dir / "log/2026-12-26.log", "log")
    write(data_dir / "bin/rg", "binary")
    write(data_dir / "repos/repo/file.txt", "repo")
    write(data_dir / "snapshot/snap.bin", "snapshot")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.failures == []
    assert report.num_copied == {"opencode": 5}
    assert list_files(destination / machine / "opencode") == {
        "opencode.db",
        "storage/message/ses_1/msg_1.json",
        "storage/part/msg_1/prt_1.json",
        "storage/session/global/ses_1.json",
        "storage/todo/ses_1.json",
    }
    archived_db = destination / machine / "opencode/opencode.db"
    with closing(sqlite3.connect(archived_db)) as connection:
        assert connection.execute("select id from session").fetchall() == [("ses_1",)]


def test_find_discovers_database_sessions_and_skips_subagents(tmp_path: Path) -> None:
    """Top-level database sessions are listed; subagents and legacy storage are not."""
    root = tmp_path / "archive"
    store = root / "mac/opencode"
    db_path = store / "opencode.db"
    _create_full_database(
        db_path,
        sessions=[
            (
                "ses_db",
                None,
                "/work/repo",
                "Fix tests",
                "1.2.0",
                1768595799493,
                1768595900000,
            ),
            (
                "ses_sub",
                "ses_db",
                "/work/repo",
                "Subagent task",
                "1.2.0",
                1768595800000,
                1768595850000,
            ),
        ],
        messages=[
            ("msg_u1", "ses_db", 1768595799500, 1768595799500, '{"role":"user"}'),
            ("msg_bad", "ses_db", 1768595799400, 1768595799400, "{not valid json"),
        ],
        parts=[
            (
                "prt_synth",
                "msg_u1",
                "ses_db",
                1768595799501,
                1768595799501,
                json.dumps({"type": "text", "text": "auto prompt", "synthetic": True}),
            ),
            (
                "prt_real",
                "msg_u1",
                "ses_db",
                1768595799502,
                1768595799502,
                json.dumps({"type": "text", "text": "  hello   opencode  "}),
            ),
        ],
    )
    # Legacy JSON files under storage are archived, not read by the viewer.
    _write_json(
        store / "storage/session/proj/ses_legacy.json",
        {"id": "ses_legacy", "title": "Legacy chat", "directory": "/work/legacy"},
    )

    found = scan_archive(root, (HARNESS,))

    assert [session.session_id for session in found] == ["ses_db"]
    db_session = found[0]
    assert db_session.id == "opencode:mac/opencode/opencode.db#ses_db"
    assert db_session.agent == "opencode"
    assert db_session.machine == "mac"
    assert db_session.title == "Fix tests"
    assert db_session.preview == "hello opencode"
    assert db_session.cwd == "/work/repo"
    assert db_session.started == "2026-01-16T20:36:39.493000+00:00"


def test_database_read_never_creates_wal_or_shm(tmp_path: Path) -> None:
    """Listing and parsing a WAL database leaves no ``-wal`` or ``-shm`` files."""
    store = tmp_path / "mac/opencode"
    db_path = store / "opencode.db"
    _create_full_database(
        db_path,
        sessions=[("ses_1", None, "/work", "WAL test", "1.0", 1768595799000, None)],
        messages=[("msg_1", "ses_1", 1768595799100, 1768595799100, '{"role":"user"}')],
        parts=[
            (
                "prt_1",
                "msg_1",
                "ses_1",
                1768595799101,
                1768595799101,
                '{"type":"text","text":"hi"}',
            )
        ],
    )
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()

    sessions = list(HARNESS.find_sessions(store))
    assert len(sessions) == 1
    parsed = HARNESS.parse(sessions[0])
    assert len(parsed.records) == 1
    assert not db_path.with_name("opencode.db-wal").exists()
    assert not db_path.with_name("opencode.db-shm").exists()


def test_parse_database_maps_messages_tools_errors_and_unknowns(tmp_path: Path) -> None:
    """Messages, reasoning, tools, files, errors, and unknowns are converted."""
    db_path = tmp_path / "opencode.db"
    _create_full_database(
        db_path,
        sessions=[
            (
                "ses_1",
                None,
                "/work/app",
                "Inspect build",
                "1.3.0",
                1768595799000,
                1768595900000,
            )
        ],
        messages=[
            (
                "msg_1",
                "ses_1",
                1768595799100,
                1768595799100,
                json.dumps({"role": "user", "time": {"created": 1768595799100}}),
            ),
            (
                "msg_2",
                "ses_1",
                1768595799200,
                1768595799500,
                json.dumps(
                    {
                        "role": "assistant",
                        "parentID": "msg_1",
                        "modelID": "claude-opus-4-5",
                        "finish": "tool-calls",
                        "cost": 0.12,
                        "tokens": {"input": 100, "output": 50},
                        "time": {"created": 1768595799200},
                    }
                ),
            ),
            (
                "msg_3",
                "ses_1",
                1768595799600,
                1768595799600,
                json.dumps(
                    {
                        "role": "assistant",
                        "parentID": "msg_1",
                        "modelID": "claude-opus-4-5",
                        "error": {
                            "name": "APIError",
                            "data": {"message": "rate limit"},
                        },
                    }
                ),
            ),
            (
                "msg_4",
                "ses_1",
                1768595799700,
                1768595799700,
                json.dumps({"role": "system", "note": "mystery"}),
            ),
            ("msg_5", "ses_1", 1768595799800, 1768595799800, "{corrupt"),
        ],
        parts=[
            (
                "prt_1",
                "msg_1",
                "ses_1",
                1768595799101,
                1768595799101,
                json.dumps({"type": "text", "text": "run tests"}),
            ),
            (
                "prt_2",
                "msg_1",
                "ses_1",
                1768595799102,
                1768595799102,
                json.dumps(
                    {
                        "type": "file",
                        "filename": "shot.png",
                        "mime": "image/png",
                        "url": "data:image/png;base64,aGk=",
                    }
                ),
            ),
            (
                "prt_3",
                "msg_1",
                "ses_1",
                1768595799103,
                1768595799103,
                json.dumps(
                    {
                        "type": "file",
                        "filename": "spec.pdf",
                        "mime": "application/pdf",
                        "url": "file:///spec.pdf",
                    }
                ),
            ),
            (
                "prt_4",
                "msg_2",
                "ses_1",
                1768595799201,
                1768595799201,
                json.dumps({"type": "step-start", "snapshot": "abc"}),
            ),
            (
                "prt_5",
                "msg_2",
                "ses_1",
                1768595799202,
                1768595799202,
                json.dumps({"type": "reasoning", "text": "checking pytest"}),
            ),
            (
                "prt_6",
                "msg_2",
                "ses_1",
                1768595799203,
                1768595799203,
                json.dumps(
                    {
                        "type": "tool",
                        "tool": "bash",
                        "callID": "call_1",
                        "state": {
                            "status": "completed",
                            "input": {"command": "pytest"},
                            "output": "1 passed",
                            "attachments": [
                                {
                                    "type": "file",
                                    "mime": "image/png",
                                    "url": "data:image/png;base64,b2s=",
                                }
                            ],
                            "time": {"start": 1768595799210, "end": 1768595799290},
                        },
                    }
                ),
            ),
            (
                "prt_7",
                "msg_2",
                "ses_1",
                1768595799300,
                1768595799300,
                json.dumps(
                    {
                        "type": "tool",
                        "tool": "read",
                        "callID": "call_2",
                        "state": {
                            "status": "error",
                            "input": {"filePath": "missing.py"},
                            "error": "file not found",
                            "time": {"start": 1768595799310, "end": 1768595799320},
                        },
                    }
                ),
            ),
            (
                "prt_8",
                "msg_2",
                "ses_1",
                1768595799350,
                1768595799350,
                json.dumps({"type": "text", "text": "All good."}),
            ),
            (
                "prt_9",
                "msg_2",
                "ses_1",
                1768595799360,
                1768595799360,
                json.dumps({"type": "patch", "hash": "def", "files": ["a.py"]}),
            ),
            (
                "prt_10",
                "msg_2",
                "ses_1",
                1768595799370,
                1768595799370,
                json.dumps({"type": "step-finish", "reason": "stop", "cost": 0.12}),
            ),
            (
                "prt_12",
                "msg_2",
                "ses_1",
                1768595799390,
                1768595799390,
                json.dumps({"type": "future-part", "value": 42}),
            ),
        ],
    )

    parsed = HARNESS.parse(Session(path=db_path, key="ses_1"))

    assert parsed.agent == "opencode"
    assert parsed.session_id == "ses_1"
    assert parsed.title == "Inspect build"
    assert parsed.cwd == "/work/app"
    assert [type(record) for record in parsed.records] == [
        UserRecord,
        AssistantRecord,
        ToolResultRecord,
        ToolResultRecord,
        CustomRecord,
        UnknownRecord,
        UnknownRecord,
    ]

    user = parsed.records[0]
    assert isinstance(user, UserRecord)
    assert user.parts == (
        TextPart(text="run tests"),
        ImagePart(mime_type="image/png", data="aGk=", name="shot.png"),
        AttachmentPart(name="spec.pdf", mime_type="application/pdf"),
    )

    assistant = parsed.records[1]
    assert isinstance(assistant, AssistantRecord)
    assert assistant.model == "claude-opus-4-5"
    assert assistant.cost == 0.12
    assert assistant.parts == (
        ThinkingPart(text="checking pytest"),
        ToolCallPart(name="bash", arguments={"command": "pytest"}),
        ToolCallPart(name="read", arguments={"filePath": "missing.py"}),
        TextPart(text="All good."),
        UnknownPart(raw={"type": "future-part", "value": 42}),
    )

    ok_result = parsed.records[2]
    assert isinstance(ok_result, ToolResultRecord)
    assert ok_result.tool_name == "bash"
    assert ok_result.is_error is False
    assert ok_result.parts == (
        TextPart(text="1 passed"),
        ImagePart(mime_type="image/png", data="b2s="),
    )

    err_result = parsed.records[3]
    assert isinstance(err_result, ToolResultRecord)
    assert err_result.tool_name == "read"
    assert err_result.is_error is True
    assert err_result.parts == (TextPart(text="file not found"),)

    api_error = parsed.records[4]
    assert isinstance(api_error, CustomRecord)
    assert api_error.custom_type == "APIError"

    # Linear parent chain: each record points to the immediately preceding one.
    parent_ids = [record.header.parent_id for record in parsed.records]
    expected_parents = [None, *(record.header.id for record in parsed.records[:-1])]
    assert parent_ids == expected_parents


def test_damaged_database_raises_oserror_and_warns_during_scan(tmp_path: Path) -> None:
    """Damaged databases report failures instead of looking like an empty store."""
    root = tmp_path / "archive"
    store = root / "mac/opencode"
    store.mkdir(parents=True)
    bad_db = store / "opencode.db"
    bad_db.write_text("not a sqlite database", encoding="utf-8")

    with pytest.raises(OSError, match="cannot read"):
        list(HARNESS.find_sessions(store))
    with pytest.warns(UserWarning, match="cannot list the sessions of opencode"):
        assert scan_archive(root, (HARNESS,)) == []

    with pytest.raises(OSError):
        HARNESS.parse(Session(path=bad_db, key="ses_1"))
    with pytest.raises(OSError):
        HARNESS.parse(Session(path=bad_db))
    with pytest.raises(OSError):
        HARNESS.parse(Session(path=tmp_path / "missing.db", key="ses_1"))


def test_starter_matches_transcript_for_synthetic_and_image_only_turns(
    tmp_path: Path,
) -> None:
    """Synthetic text before peer marker and image-only turns agree across paths."""
    store = tmp_path / "mac/opencode"
    db_path = store / "opencode.db"
    _create_full_database(
        db_path,
        sessions=[
            ("ses_synth", None, "/work", "Synth", "1.0", 1768595799000, 1768595799500),
            ("ses_img", None, "/work", "Img", "1.0", 1768595799000, 1768595799500),
        ],
        messages=[
            ("m_s1", "ses_synth", 1768595799100, 1768595799100, '{"role":"user"}'),
            ("m_i1", "ses_img", 1768595799100, 1768595799100, '{"role":"user"}'),
            ("m_i2", "ses_img", 1768595799200, 1768595799200, '{"role":"user"}'),
        ],
        parts=[
            (
                "p_s1",
                "m_s1",
                "ses_synth",
                1768595799101,
                1768595799101,
                json.dumps({"type": "text", "text": "context", "synthetic": True}),
            ),
            (
                "p_s2",
                "m_s1",
                "ses_synth",
                1768595799102,
                1768595799102,
                json.dumps({"type": "text", "text": "[from peer] check build"}),
            ),
            (
                "p_i1",
                "m_i1",
                "ses_img",
                1768595799101,
                1768595799101,
                json.dumps(
                    {
                        "type": "file",
                        "filename": "shot.png",
                        "mime": "image/png",
                        "url": "data:image/png;base64,aGk=",
                    }
                ),
            ),
            (
                "p_i2",
                "m_i2",
                "ses_img",
                1768595799201,
                1768595799201,
                json.dumps({"type": "text", "text": "[from peer] later"}),
            ),
        ],
    )

    by_id = {s.session_id: s for s in HARNESS.find_sessions(store)}

    synth = by_id["ses_synth"]
    synth_user = HARNESS.parse(synth).records[0]
    assert isinstance(synth_user, UserRecord)
    assert (synth.author, synth.sender) == ("agent", "peer")
    assert (synth_user.author, synth_user.sender) == ("agent", "peer")

    img = by_id["ses_img"]
    img_user = HARNESS.parse(img).records[0]
    assert isinstance(img_user, UserRecord)
    assert (img.author, img.sender) == ("user", None)
    assert (img_user.author, img_user.sender) == ("user", None)
    assert img.preview == "[from peer] later"


def test_find_and_parse_read_older_schema_without_time_updated(tmp_path: Path) -> None:
    """An OpenCode database missing ``time_updated`` selects NULL and stays readable."""
    store = tmp_path / "mac/opencode"
    db_path = store / "opencode.db"
    db_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute(
            "CREATE TABLE session ("
            "id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, "
            "title TEXT, time_created INTEGER)"
        )
        connection.execute(
            "CREATE TABLE message ("
            "id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER, data TEXT)"
        )
        connection.execute(
            "CREATE TABLE part ("
            "id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, "
            "time_created INTEGER, data TEXT)"
        )
        connection.execute(
            "INSERT INTO session VALUES "
            "('ses_old', NULL, '/work', 'Old schema', 1768595799000)"
        )
        connection.execute(
            "INSERT INTO message VALUES "
            "('m1', 'ses_old', 1768595799100, '{\"role\":\"user\"}')"
        )
        connection.execute(
            "INSERT INTO part VALUES ('p1', 'm1', 'ses_old', 1768595799101, "
            '\'{"type":"text","text":"hello old"}\')'
        )
        connection.commit()

    [session] = list(HARNESS.find_sessions(store))
    assert session.session_id == "ses_old"
    assert session.title == "Old schema"
    assert session.preview == "hello old"
    assert session.updated is None

    parsed = HARNESS.parse(session)
    assert parsed.session_id == "ses_old"
    assert len(parsed.records) == 1
