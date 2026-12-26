"""Tests for the viewer dataclasses and JSON serialization in ``records``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    CompactionRecord,
    CustomRecord,
    ImagePart,
    ModelChangeRecord,
    RecordHeader,
    Session,
    TextPart,
    ThinkingLevelRecord,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    Transcript,
    UnknownPart,
    UnknownRecord,
    UserRecord,
    to_json,
)


def test_session_to_json_omits_path_key_and_none_fields() -> None:
    """Serialized sessions carry list fields only and never expose disk paths."""
    session = Session(
        path=Path("/archive/mac/pi/sessions/a.jsonl"),
        key="k1",
        id="mac/pi/sessions/a.jsonl",
        agent="pi",
        machine="mac",
        name="a",
        session_id="sess-1",
        preview="hello",
        started="2026-08-20T10:00:00Z",
        cwd="/project",
    )

    assert to_json(session) == {
        "id": "mac/pi/sessions/a.jsonl",
        "agent": "pi",
        "machine": "mac",
        "name": "a",
        "session_id": "sess-1",
        "preview": "hello",
        "started": "2026-08-20T10:00:00Z",
        "cwd": "/project",
    }


@pytest.mark.parametrize(
    ("session_id", "agent", "machine"),
    [
        (None, "pi", "mac"),
        ("", "pi", "mac"),
        ("mac/pi/a.jsonl", None, "mac"),
        ("mac/pi/a.jsonl", "", "mac"),
        ("mac/pi/a.jsonl", "pi", None),
    ],
)
def test_session_to_json_rejects_unset_archive_fields(
    session_id: str | None, agent: str | None, machine: str | None
) -> None:
    """A session without id, agent, or machine cannot be serialized for serving."""
    session = Session(
        path=Path("/archive/a.jsonl"), id=session_id, agent=agent, machine=machine
    )

    with pytest.raises(ValueError, match="must have id, agent, and machine set"):
        to_json(session)


def test_transcript_to_json_serializes_meta_and_all_record_kinds() -> None:
    """Every record kind and part type maps to the keys ``viewer.js`` expects."""
    transcript = Transcript(
        id="mac/pi/sessions/a.jsonl",
        agent="pi",
        session_id="sess-1",
        title="Demo",
        started="2026-08-20T10:00:00Z",
        cwd="/project",
        current_node="r8",
        records=(
            UserRecord(
                header=RecordHeader("r1", None, "2026-08-20T10:01:00Z"),
                parts=(
                    TextPart(text="hello"),
                    ImagePart(
                        mime_type="image/png",
                        file="img.dat",
                        name="photo.png",
                    ),
                    AttachmentPart(
                        name="notes.pdf",
                        mime_type="application/pdf",
                        file="doc.dat",
                        size=12,
                    ),
                    AttachmentPart(
                        name="missing.bin",
                        mime_type="application/octet-stream",
                    ),
                    UnknownPart(raw={"type": "mystery"}),
                ),
            ),
            AssistantRecord(
                header=RecordHeader("r2", "r1", "2026-08-20T10:02:00Z"),
                model="claude",
                cost=0.5,
                parts=(
                    ThinkingPart(text="planning"),
                    ToolCallPart(name="bash", arguments={"command": "ls"}),
                ),
            ),
            ToolResultRecord(
                header=RecordHeader("r3", "r2", "2026-08-20T10:03:00Z"),
                tool_name="bash",
                is_error=True,
                parts=(
                    TextPart(text="failed"),
                    ImagePart(mime_type="image/png", data="aGk="),
                ),
            ),
            ModelChangeRecord(
                header=RecordHeader("r4", "r3", "2026-08-20T10:04:00Z"),
                provider="anthropic",
                model="claude-2",
            ),
            ThinkingLevelRecord(
                header=RecordHeader("r5", "r4", "2026-08-20T10:05:00Z"), level="high"
            ),
            CompactionRecord(
                header=RecordHeader("r6", "r5", "2026-08-20T10:06:00Z"),
                summary="Summary",
                tokens_before=4000,
            ),
            CustomRecord(
                header=RecordHeader("r7", "r6", "2026-08-20T10:07:00Z"),
                custom_type="title",
                raw="Demo",
            ),
            UnknownRecord(header=RecordHeader("r8", "r7", None), raw="bad line"),
        ),
    )

    payload = to_json(transcript)

    assert payload["id"] == "mac/pi/sessions/a.jsonl"
    assert payload["agent"] == "pi"
    assert payload["meta"] == {
        "session_id": "sess-1",
        "title": "Demo",
        "started": "2026-08-20T10:00:00Z",
        "cwd": "/project",
        "current_node": "r8",
    }
    assert payload["records"] == [
        {
            "id": "r1",
            "timestamp": "2026-08-20T10:01:00Z",
            "kind": "user",
            "author": "user",
            "parts": [
                {"type": "text", "text": "hello"},
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "file": "img.dat",
                    "name": "photo.png",
                },
                {
                    "type": "attachment",
                    "name": "notes.pdf",
                    "mimeType": "application/pdf",
                    "file": "doc.dat",
                    "size": 12,
                },
                {
                    "type": "attachment",
                    "name": "missing.bin",
                    "mimeType": "application/octet-stream",
                },
                {"type": "unknown", "raw": {"type": "mystery"}},
            ],
        },
        {
            "id": "r2",
            "parentId": "r1",
            "timestamp": "2026-08-20T10:02:00Z",
            "kind": "assistant",
            "model": "claude",
            "usage": {"cost": {"total": 0.5}},
            "parts": [
                {"type": "thinking", "text": "planning"},
                {"type": "tool_call", "name": "bash", "arguments": {"command": "ls"}},
            ],
        },
        {
            "id": "r3",
            "parentId": "r2",
            "timestamp": "2026-08-20T10:03:00Z",
            "kind": "tool_result",
            "toolName": "bash",
            "isError": True,
            "parts": [
                {"type": "text", "text": "failed"},
                {"type": "image", "mimeType": "image/png", "data": "aGk="},
            ],
        },
        {
            "id": "r4",
            "parentId": "r3",
            "timestamp": "2026-08-20T10:04:00Z",
            "kind": "model_change",
            "provider": "anthropic",
            "model": "claude-2",
        },
        {
            "id": "r5",
            "parentId": "r4",
            "timestamp": "2026-08-20T10:05:00Z",
            "kind": "thinking_level",
            "level": "high",
        },
        {
            "id": "r6",
            "parentId": "r5",
            "timestamp": "2026-08-20T10:06:00Z",
            "kind": "compaction",
            "summary": "Summary",
            "tokensBefore": 4000,
        },
        {
            "id": "r7",
            "parentId": "r6",
            "timestamp": "2026-08-20T10:07:00Z",
            "kind": "custom",
            "customType": "title",
            "raw": "Demo",
        },
        {
            "id": "r8",
            "parentId": "r7",
            "kind": "unknown",
            "raw": "bad line",
        },
    ]


def test_transcript_to_json_omits_id_when_unset() -> None:
    """A transcript without an archive id does not include an ``id`` key."""
    assert to_json(Transcript(agent="codex")) == {
        "agent": "codex",
        "meta": {},
        "records": [],
    }


def test_records_and_sessions_normalize_non_strings_timestamps_and_surrogates() -> None:
    """Non-string fields become None, invalid dates become None, surrogates clean."""
    bad_any: Any = 42
    bad_ts_any: Any = 123456
    session = Session(
        path=Path("/archive/a.jsonl"),
        key=bad_any,
        id=bad_any,
        agent="pi",
        machine="mac",
        name=bad_any,
        session_id="id-\ud800-ok",
        title="title-\udfff",
        preview="hello \ud800 world",
        started="0001-01-01T00:00:00+01:00",
        updated="9999-12-31T23:59:59Z",
        sender=bad_any,
        cwd=bad_any,
    )
    assert session.key == ""
    assert session.id is None
    assert session.name is None
    assert session.session_id == "id-\ufffd-ok"
    assert session.title == "title-\ufffd"
    assert session.preview == "hello \ufffd world"
    assert session.started is None
    assert session.updated is None
    assert session.sender is None
    assert session.cwd is None

    header = RecordHeader(id="r\ud8001", parent_id=bad_any, timestamp=bad_ts_any)
    assert header == RecordHeader(id="r\ufffd1", parent_id=None, timestamp=None)
    assert RecordHeader("r2", None, "0001-01-01T00:00:00Z").timestamp is None
    assert RecordHeader("r3", None, "not-a-timestamp").timestamp is None

    assert TextPart(text=bad_any).text is None
    assert TextPart(text="hi \ud800").text == "hi \ufffd"
    assert ThinkingPart(text=bad_any).text is None
    call = ToolCallPart(name=bad_any, arguments={"cmd": "echo \ud800"})
    assert call.name is None
    assert call.arguments == {"cmd": "echo \ufffd"}
    assert AssistantRecord(header=header, model=bad_any, cost=float("nan")) == (
        AssistantRecord(header=header, model=None, cost=None)
    )
    assert ToolResultRecord(header=header, tool_name=bad_any).tool_name is None
    assert Transcript(
        agent="pi", started="0001-01-01T00:00:00+01:00", title="a\ud800b"
    ) == Transcript(agent="pi", started=None, title="a\ufffdb")
    grouped_record = AssistantRecord(
        header=RecordHeader(id="a1", parent_id="u1", parent_turn=1),
        parts=(TextPart(text="reply"),),
    )
    assert "parentTurn" not in to_json(grouped_record)
    noted_session = Session(
        path=Path("/archive/a.jsonl"),
        id="mac/codex/a.jsonl",
        agent="codex",
        machine="mac",
        note="older copy",
    )
    assert to_json(noted_session)["note"] == "older copy"
    noted_transcript = Transcript(agent="codex", note="older copy")
    assert to_json(noted_transcript)["meta"]["note"] == "older copy"
