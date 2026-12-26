"""Tests for the Pi harness."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses._common import LINE_LIMIT
from sessiontrove.harnesses.pi import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    CompactionRecord,
    CustomRecord,
    ImagePart,
    ModelChangeRecord,
    Session,
    TextPart,
    ThinkingLevelRecord,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownRecord,
    UserRecord,
)
from sessiontrove.scan import scan_archive

HEADER = {
    "type": "session",
    "version": 3,
    "id": "sess-1",
    "timestamp": "2026-08-20T10:00:00.000Z",
    "cwd": "/home/user/project",
}


def write_session(path: Path, records: list, header: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(header or HEADER)]
    lines += [
        record if isinstance(record, str) else json.dumps(record) for record in records
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def message(id: str, parent: str | None, role: str, content: list, **extra) -> dict:
    return {
        "type": "message",
        "id": id,
        "parentId": parent,
        "timestamp": "2026-08-20T10:01:00.000Z",
        "message": {"role": role, "content": content, **extra},
    }


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, "home/.pi/agent/sessions"),
        ({"PI_CODING_AGENT_DIR": "{tmp}/agent"}, "agent/sessions"),
        ({"PI_CODING_AGENT_SESSION_DIR": "{tmp}/elsewhere"}, "elsewhere"),
    ],
)
def test_sources_honor_the_directory_variables(
    tmp_path: Path, environ: dict[str, str], expected: str
) -> None:
    """The agent directory and the session directory can each be moved."""
    environ = {key: value.format(tmp=tmp_path) for key, value in environ.items()}
    host = Host(home=tmp_path / "home", environ=environ)

    assert [source.path for source in HARNESS.sources(host)] == [tmp_path / expected]


def test_archives_sessions_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Session transcripts are copied, settings are not."""
    home = tmp_path / "home"
    write(home / ".pi/agent/sessions/project/session.jsonl")
    write(home / ".pi/agent/settings.json", "not a conversation")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"pi": 1}
    assert list_files(destination / machine / "pi") == {
        "sessions/project/session.jsonl"
    }


def test_find_discovers_archived_sessions_per_machine(tmp_path: Path) -> None:
    """Sessions are found below every machine directory, without symlinks."""
    root = tmp_path / "archive"
    write_session(
        root / "mac/pi/sessions/project/a.jsonl",
        [message("m1", None, "user", [{"type": "text", "text": "  hello \n viewer "}])],
    )
    write_session(root / "linux/pi/sessions/b.jsonl", [])
    other = root / "mac/codex/sessions/c.jsonl"
    other.parent.mkdir(parents=True)
    other.write_text(json.dumps(HEADER) + "\n", encoding="utf-8")
    (root / "mac/pi/sessions/notes.txt").write_text("not a session", encoding="utf-8")
    (root / "mac/pi/sessions/broken.jsonl").write_text("not json\n", encoding="utf-8")
    outside = tmp_path / "outside.jsonl"
    write_session(outside, [])
    (root / "mac/pi/sessions/link.jsonl").symlink_to(outside)
    write_session(root / "mac/pi/sessions/.previous/old.jsonl", [])

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == [
        "linux/pi/sessions/b.jsonl",
        "mac/pi/sessions/project/a.jsonl",
    ]
    session = found[1]
    assert session.path == root / "mac/pi/sessions/project/a.jsonl"
    assert session.agent == "pi"
    assert session.machine == "mac"
    assert session.cwd == "/home/user/project"
    assert session.started == "2026-08-20T10:00:00.000Z"
    assert session.preview == "hello viewer"


def test_find_accepts_a_single_machine_directory(tmp_path: Path) -> None:
    """A machine directory given as root yields ids without a machine name."""
    write_session(tmp_path / "pi/sessions/a.jsonl", [])

    found = scan_archive(tmp_path, (HARNESS,))

    assert [(session.id, session.machine) for session in found] == [
        ("pi/sessions/a.jsonl", "")
    ]


def test_parse_normalizes_known_records(tmp_path: Path) -> None:
    """Each known Pi record type becomes its viewer record."""
    session = tmp_path / "session.jsonl"
    write_session(
        session,
        [
            {
                "type": "model_change",
                "id": "a",
                "parentId": None,
                "timestamp": "t1",
                "provider": "anthropic",
                "modelId": "claude",
            },
            {
                "type": "thinking_level_change",
                "id": "b",
                "parentId": "a",
                "timestamp": "t2",
                "thinkingLevel": "high",
            },
            message("c", "b", "user", [{"type": "text", "text": "run ls"}]),
            message(
                "d",
                "c",
                "assistant",
                [
                    {"type": "thinking", "thinking": "planning"},
                    {"type": "text", "text": "Listing files."},
                    {
                        "type": "toolCall",
                        "id": "call-1",
                        "name": "bash",
                        "arguments": {"command": "ls"},
                    },
                ],
                model="claude",
                stopReason="toolUse",
                usage={"cost": {"total": 0.5}},
            ),
            message(
                "e",
                "d",
                "toolResult",
                [
                    {"type": "text", "text": "a.txt"},
                    {"type": "image", "mimeType": "image/png", "data": "aGk="},
                ],
                toolName="bash",
                isError=False,
            ),
            {
                "type": "compaction",
                "id": "f",
                "parentId": "e",
                "timestamp": "t3",
                "summary": "## Goal",
                "tokensBefore": 4000,
            },
            {
                "type": "custom",
                "customType": "plannotator",
                "data": {"phase": "idle"},
                "id": "g",
                "parentId": "f",
                "timestamp": "t4",
            },
            {"type": "mystery", "id": "h", "parentId": "g", "payload": [1, 2]},
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    assert parsed.agent == "pi"
    assert parsed.session_id == "sess-1"
    assert parsed.started == "2026-08-20T10:00:00.000Z"
    assert parsed.cwd == "/home/user/project"
    assert [type(record) for record in parsed.records] == [
        ModelChangeRecord,
        ThinkingLevelRecord,
        UserRecord,
        AssistantRecord,
        ToolResultRecord,
        CompactionRecord,
        CustomRecord,
        UnknownRecord,
    ]
    assert [record.header.parent_id for record in parsed.records] == [
        None,
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
    ]

    user, assistant, result = parsed.records[2:5]
    assert isinstance(user, UserRecord)
    assert user.parts == (TextPart(text="run ls"),)
    assert isinstance(assistant, AssistantRecord)
    assert assistant.model == "claude"
    assert assistant.cost == 0.5
    assert assistant.parts == (
        ThinkingPart(text="planning"),
        TextPart(text="Listing files."),
        ToolCallPart(name="bash", arguments={"command": "ls"}),
    )
    assert isinstance(result, ToolResultRecord)
    assert result.tool_name == "bash"
    assert result.is_error is False
    assert result.parts == (
        TextPart(text="a.txt"),
        ImagePart(mime_type="image/png", data="aGk="),
    )

    unknown = parsed.records[7]
    assert isinstance(unknown, UnknownRecord)
    assert unknown.raw == {
        "type": "mystery",
        "id": "h",
        "parentId": "g",
        "payload": [1, 2],
    }


def test_parse_keeps_branches_and_falls_back_to_raw_lines(tmp_path: Path) -> None:
    """Parent ids keep the branch tree, and a broken line stays as raw text."""
    session = tmp_path / "session.jsonl"
    write_session(
        session,
        [
            message("a", None, "user", [{"type": "text", "text": "first"}]),
            message("b", "a", "user", [{"type": "text", "text": "branch one"}]),
            message("c", "a", "user", [{"type": "text", "text": "branch two"}]),
            "this line is not json",
            message("d", "c", "unknown-role", [{"type": "strange"}]),
        ],
    )

    parsed = HARNESS.parse(Session(path=session))
    records = parsed.records

    assert [record.header.parent_id for record in records[:3]] == [None, "a", "a"]
    raw_line = records[3]
    assert isinstance(raw_line, UnknownRecord)
    assert raw_line.raw == "this line is not json"
    assert raw_line.header.parent_id == "c"
    assert isinstance(records[4], UnknownRecord)
    assert records[4].raw["message"]["role"] == "unknown-role"


def test_find_lists_session_with_overlong_header_line(tmp_path: Path) -> None:
    """A Pi session whose opening line exceeds 64 KB is still listed."""
    store = tmp_path / "pi"
    session = store / "sessions/big.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(
        json.dumps({"type": "session", "id": "s-big", "extra": "x" * (LINE_LIMIT + 1)})
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "message": {"role": "user", "content": "after big header"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    found = list(HARNESS.find_sessions(store))

    assert len(found) == 1
    assert found[0].preview == "after big header"


def test_find_reads_parent_session_without_exposing_disk_path(tmp_path: Path) -> None:
    """``parentSession`` keeps only the file stem or id, never a full path."""
    store = tmp_path / "pi"
    write_session(
        store / "sessions/proj/forked.jsonl",
        [message("m1", None, "user", [{"type": "text", "text": "hello"}])],
        header={
            **HEADER,
            "id": "sess-fork",
            "parentSession": (
                "/Users/alice/.pi/agent/sessions/proj/"
                "2026-08-20T10-00-00Z_019f69a4-6fab-70ac-a91b-ca362073c0e8.jsonl"
            ),
        },
    )

    found = list(HARNESS.find_sessions(store))

    assert len(found) == 1
    assert (
        found[0].parent_session
        == "2026-08-20T10-00-00Z_019f69a4-6fab-70ac-a91b-ca362073c0e8"
    )
    assert "/" not in (found[0].parent_session or "")


def test_parse_and_find_normalize_overflowing_dates_numeric_fields_and_surrogates(
    tmp_path: Path,
) -> None:
    """Overflowing dates, numeric text/timestamps, and lone surrogates are cleaned."""
    store = tmp_path / "pi"
    session_path = store / "sessions/damaged.jsonl"
    session_path.parent.mkdir(parents=True)
    # Write raw JSON containing a lone UTF-16 high surrogate (\ud800), overflowing
    # header date, numeric message timestamp, and numeric assistant text.
    lines = [
        json.dumps(
            {
                "type": "session",
                "id": "sess-damaged",
                "timestamp": "0001-01-01T00:00:00+01:00",
                "cwd": "/work/proj",
            }
        ),
        '{"type":"message","id":"m1","parentId":null,"timestamp":12345,'
        '"message":{"role":"user","content":[{"type":"text",'
        '"text":"bad \\ud800 ok"}]}}',
        json.dumps(
            {
                "type": "message",
                "id": "m2",
                "parentId": "m1",
                "timestamp": "9999-12-31T23:59:59Z",
                "message": {
                    "role": "assistant",
                    "model": 99,
                    "content": [{"type": "text", "text": 42}],
                },
            }
        ),
    ]
    session_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    [session] = list(HARNESS.find_sessions(store))
    assert session.started is None
    assert session.preview == "bad \ufffd ok"
    session.preview.encode("utf-8")

    parsed = HARNESS.parse(session)
    assert parsed.started is None
    user, assistant = parsed.records
    assert isinstance(user, UserRecord)
    assert user.header.timestamp is None
    assert user.parts == (TextPart(text="bad \ufffd ok"),)
    assert isinstance(assistant, AssistantRecord)
    assert assistant.header.timestamp is None
    assert assistant.model is None
    assert assistant.parts == (TextPart(text=None),)


def test_image_only_first_user_turn_keeps_user_starter(tmp_path: Path) -> None:
    """An image-only first user turn keeps starter ``user`` before a peer turn."""
    store = tmp_path / "pi"
    write_session(
        store / "sessions/img_first.jsonl",
        [
            message(
                "m1",
                None,
                "user",
                [{"type": "image", "mimeType": "image/png", "data": "aGk="}],
            ),
            message(
                "m2",
                "m1",
                "user",
                [{"type": "text", "text": "[from peer] follow up"}],
            ),
        ],
    )

    [session] = list(HARNESS.find_sessions(store))
    parsed = HARNESS.parse(session)
    first_user = parsed.records[0]

    assert isinstance(first_user, UserRecord)
    assert (first_user.author, first_user.sender) == ("user", None)
    assert (session.author, session.sender) == ("user", None)
    assert session.preview == "[from peer] follow up"
