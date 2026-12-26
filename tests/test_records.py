"""Tests for the viewer dataclasses and JSON serialization in ``records``."""

from __future__ import annotations

from pathlib import Path

from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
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
        size=123,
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
        "size": 123,
    }


def test_transcript_to_json_serializes_meta_and_all_record_kinds() -> None:
    """Every record kind and part type maps to the keys ``viewer.js`` expects."""
    transcript = Transcript(
        id="mac/pi/sessions/a.jsonl",
        agent="pi",
        session_id="sess-1",
        title="Demo",
        started="2026-08-20T10:00:00Z",
        updated="2026-08-20T10:05:00Z",
        cwd="/project",
        version=3,
        current_node="r8",
        records=(
            UserRecord(
                id="r1",
                parent_id=None,
                timestamp="t1",
                parts=(
                    TextPart(text="hello"),
                    ImagePart(
                        mime_type="image/png",
                        file="img.dat",
                        name="photo.png",
                        size=42,
                        width=100,
                        height=80,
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
                        unavailable=True,
                    ),
                    UnknownPart(raw={"type": "mystery"}),
                ),
            ),
            AssistantRecord(
                id="r2",
                parent_id="r1",
                timestamp="t2",
                model="claude",
                stop_reason="toolUse",
                usage={"cost": {"total": 0.5}},
                parts=(
                    ThinkingPart(text="planning"),
                    ToolCallPart(name="bash", arguments={"command": "ls"}),
                ),
            ),
            ToolResultRecord(
                id="r3",
                parent_id="r2",
                timestamp="t3",
                tool_name="bash",
                is_error=True,
                parts=(
                    TextPart(text="failed"),
                    ImagePart(mime_type="image/png", data="aGk="),
                ),
            ),
            ModelChangeRecord(
                id="r4",
                parent_id="r3",
                timestamp="t4",
                provider="anthropic",
                model="claude-2",
            ),
            ThinkingLevelRecord(id="r5", parent_id="r4", timestamp="t5", level="high"),
            CompactionRecord(
                id="r6",
                parent_id="r5",
                timestamp="t6",
                summary="Summary",
                tokens_before=4000,
            ),
            CustomRecord(
                id="r7",
                parent_id="r6",
                timestamp="t7",
                custom_type="title",
                raw="Demo",
            ),
            UnknownRecord(id="r8", parent_id="r7", timestamp=None, raw="bad line"),
        ),
    )

    payload = to_json(transcript)

    assert payload["id"] == "mac/pi/sessions/a.jsonl"
    assert payload["agent"] == "pi"
    assert payload["meta"] == {
        "session_id": "sess-1",
        "title": "Demo",
        "started": "2026-08-20T10:00:00Z",
        "updated": "2026-08-20T10:05:00Z",
        "cwd": "/project",
        "version": 3,
        "current_node": "r8",
    }
    assert payload["records"] == [
        {
            "id": "r1",
            "parentId": None,
            "timestamp": "t1",
            "kind": "user",
            "parts": [
                {"type": "text", "text": "hello"},
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "file": "img.dat",
                    "name": "photo.png",
                    "size": 42,
                    "width": 100,
                    "height": 80,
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
                    "unavailable": True,
                },
                {"type": "unknown", "raw": {"type": "mystery"}},
            ],
        },
        {
            "id": "r2",
            "parentId": "r1",
            "timestamp": "t2",
            "kind": "assistant",
            "model": "claude",
            "stopReason": "toolUse",
            "usage": {"cost": {"total": 0.5}},
            "parts": [
                {"type": "thinking", "text": "planning"},
                {"type": "tool_call", "name": "bash", "arguments": {"command": "ls"}},
            ],
        },
        {
            "id": "r3",
            "parentId": "r2",
            "timestamp": "t3",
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
            "timestamp": "t4",
            "kind": "model_change",
            "provider": "anthropic",
            "model": "claude-2",
        },
        {
            "id": "r5",
            "parentId": "r4",
            "timestamp": "t5",
            "kind": "thinking_level",
            "level": "high",
        },
        {
            "id": "r6",
            "parentId": "r5",
            "timestamp": "t6",
            "kind": "compaction",
            "summary": "Summary",
            "tokensBefore": 4000,
        },
        {
            "id": "r7",
            "parentId": "r6",
            "timestamp": "t7",
            "kind": "custom",
            "customType": "title",
            "raw": "Demo",
        },
        {
            "id": "r8",
            "parentId": "r7",
            "timestamp": None,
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
