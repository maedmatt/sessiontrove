"""Shared converters for Anthropic-style message content blocks.

Claude Code, Amp, and Grok represent message content as a string or a list of
blocks (``text``, ``thinking``, ``tool_use``, ``tool_result``, and base64
``image``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from sessiontrove.authors import build_user_record
from sessiontrove.harness import JsonObject
from sessiontrove.harnesses._common import non_empty_str
from sessiontrove.records import (
    ImagePart,
    Part,
    Record,
    RecordHeader,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownPart,
)

type ToolResultConverter = Callable[
    [JsonObject, Mapping[Any, Any], RecordHeader], ToolResultRecord
]


def list_content_blocks(content: Any) -> list[Any]:
    """Return message content as a list of blocks; a string becomes one text block."""
    if isinstance(content, list):
        return content
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def extract_block_texts(content: Any) -> list[str]:
    """Return text strings carried by ``text`` blocks in ``content``."""
    return [
        block["text"]
        for block in list_content_blocks(content)
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]


def record_tool_names(blocks: Sequence[Any], tool_names: dict[Any, Any]) -> None:
    """Store the tool name of each ``tool_use`` block in ``tool_names`` by call id."""
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            call_id = non_empty_str(block.get("id"))
            if call_id is not None:
                tool_names[call_id] = block.get("name")


def convert_content_block(block: Any) -> Part:
    """Convert one shared content block into a viewer :data:`Part`."""
    if not isinstance(block, dict):
        return UnknownPart(raw=block)
    kind = block.get("type")
    if kind == "text":
        return TextPart(text=block.get("text"))
    if kind == "thinking":
        return ThinkingPart(text=block.get("thinking"))
    if kind == "tool_use":
        return ToolCallPart(name=block.get("name"), arguments=block.get("input"))
    if kind == "image":
        source = block.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            mime = non_empty_str(source.get("media_type")) or non_empty_str(
                source.get("mediaType")
            )
            data = source.get("data")
            return ImagePart(
                mime_type=mime, data=data if isinstance(data, str) else None
            )
    return UnknownPart(raw=block)


def convert_tool_result_block(
    block: JsonObject, tool_names: Mapping[Any, Any], header: RecordHeader
) -> ToolResultRecord:
    """Convert one Anthropic-style ``tool_result`` block into a record."""
    content = block.get("content")
    if isinstance(content, str):
        parts: tuple[Part, ...] = (TextPart(text=content),)
    elif isinstance(content, list):
        parts = tuple(convert_content_block(inner) for inner in content)
    elif content is not None:
        parts = (TextPart(text=json.dumps(content, indent=2)),)
    else:
        parts = ()
    call_id = non_empty_str(block.get("tool_use_id"))
    tool_name = non_empty_str(tool_names.get(call_id)) if call_id is not None else None
    return ToolResultRecord(
        header=header,
        tool_name=tool_name,
        is_error=bool(block.get("is_error")),
        parts=parts,
    )


def convert_user_blocks(
    blocks: Sequence[Any],
    tool_names: Mapping[Any, Any],
    header: RecordHeader,
    *,
    convert_tool_result: ToolResultConverter = convert_tool_result_block,
    origin_kind: str | None = None,
    origin_sender: str | None = None,
) -> list[Record]:
    """Convert user content blocks into a user record or one record per tool result."""
    num_results = sum(
        1
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "tool_result"
    )
    if num_results == 0:
        return [
            build_user_record(
                header,
                tuple(convert_content_block(block) for block in blocks),
                origin_kind=origin_kind,
                origin_sender=origin_sender,
            )
        ]
    records: list[Record] = []
    other_parts: list[Part] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            result_id = header.id if num_results == 1 else f"{header.id}-{len(records)}"
            records.append(
                convert_tool_result(block, tool_names, replace(header, id=result_id))
            )
        else:
            other_parts.append(convert_content_block(block))
    if other_parts:
        records.append(
            build_user_record(
                replace(header, id=f"{header.id}-text"),
                tuple(other_parts),
                origin_kind=origin_kind,
                origin_sender=origin_sender,
            )
        )
    return records
