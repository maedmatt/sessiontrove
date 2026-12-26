"""Tests for shared content-block converters in ``harnesses._blocks``."""

from __future__ import annotations

from sessiontrove.harnesses._blocks import (
    convert_content_block,
    convert_user_blocks,
    extract_block_texts,
    list_content_blocks,
    record_tool_names,
)
from sessiontrove.records import (
    ImagePart,
    RecordHeader,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownPart,
    UserRecord,
)


def test_list_content_blocks_and_convert_content_block() -> None:
    """Strings become one text block and shared block types convert to typed parts."""
    assert list_content_blocks("hello") == [{"type": "text", "text": "hello"}]
    assert list_content_blocks(None) == []
    assert extract_block_texts("hello") == ["hello"]
    assert extract_block_texts(
        [{"type": "text", "text": "a"}, {"type": "thinking", "text": "skip"}]
    ) == ["a"]

    blocks = [
        {"type": "text", "text": "hi"},
        {"type": "thinking", "thinking": "plan"},
        {"type": "tool_use", "id": "c1", "name": "Bash", "input": {"cmd": "ls"}},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
        },
        {
            "type": "image",
            "source": {"type": "base64", "mediaType": "image/jpeg", "data": "b2s="},
        },
        {"type": "other", "x": 1},
        "raw-item",
    ]
    tool_names: dict[object, object] = {}
    record_tool_names(blocks, tool_names)

    assert tool_names == {"c1": "Bash"}
    assert [convert_content_block(block) for block in blocks] == [
        TextPart(text="hi"),
        ThinkingPart(text="plan"),
        ToolCallPart(name="Bash", arguments={"cmd": "ls"}),
        ImagePart(mime_type="image/png", data="aGk="),
        ImagePart(mime_type="image/jpeg", data="b2s="),
        UnknownPart(raw={"type": "other", "x": 1}),
        UnknownPart(raw="raw-item"),
    ]


def test_convert_user_blocks_emits_one_record_per_tool_result() -> None:
    """Each ``tool_result`` block becomes its own record, with trailing text kept."""
    tool_names = {"c1": "Bash", "c2": "Read"}
    blocks = [
        {"type": "tool_result", "tool_use_id": "c1", "is_error": False, "content": "a"},
        {
            "type": "tool_result",
            "tool_use_id": "c2",
            "is_error": True,
            "content": [{"type": "text", "text": "missing"}],
        },
        {"type": "text", "text": "follow up"},
    ]

    records = convert_user_blocks(blocks, tool_names, RecordHeader(id="u1"))

    assert records == [
        ToolResultRecord(
            header=RecordHeader(id="u1-0"),
            tool_name="Bash",
            is_error=False,
            parts=(TextPart(text="a"),),
        ),
        ToolResultRecord(
            header=RecordHeader(id="u1-1"),
            tool_name="Read",
            is_error=True,
            parts=(TextPart(text="missing"),),
        ),
        UserRecord(
            header=RecordHeader(id="u1-text"),
            parts=(TextPart(text="follow up"),),
        ),
    ]


def test_missing_or_unhashable_tool_call_ids_are_never_stored_or_matched() -> None:
    """Missing or non-string tool ids do not pollute ``tool_names`` or raise."""
    tool_names: dict[object, object] = {}
    record_tool_names(
        [
            {"type": "tool_use", "name": "WrongTool"},
            {"type": "tool_use", "id": ["bad"], "name": "BadIdTool"},
            {"type": "tool_use", "id": "ok-1", "name": "Bash"},
        ],
        tool_names,
    )
    assert tool_names == {"ok-1": "Bash"}

    records = convert_user_blocks(
        [
            {"type": "tool_result", "content": "orphan"},
            {"type": "tool_result", "tool_use_id": ["bad"], "content": "bad-id"},
        ],
        tool_names,
        RecordHeader(id="u1"),
    )
    assert [
        isinstance(record, ToolResultRecord) and record.tool_name is None
        for record in records
    ] == [True, True]


def test_non_string_tool_result_content_is_formatted_as_json() -> None:
    """Non-string, non-list tool output becomes formatted JSON text."""
    records = convert_user_blocks(
        [{"type": "tool_result", "tool_use_id": "c1", "content": {"ok": True}}],
        {"c1": "Check"},
        RecordHeader(id="u1"),
    )
    assert records == [
        ToolResultRecord(
            header=RecordHeader(id="u1"),
            tool_name="Check",
            is_error=False,
            parts=(TextPart(text='{\n  "ok": true\n}'),),
        )
    ]
