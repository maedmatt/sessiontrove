"""Tests for the Amp harness."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.amp import HARNESS
from sessiontrove.records import (
    AssistantRecord,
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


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


def test_find_lists_non_empty_threads_only(tmp_path: Path) -> None:
    """Threads with messages are listed; empty, broken, and linked files are skipped."""
    root = tmp_path / "archive"
    threads = root / "mac/amp/threads"
    _write_json(
        threads / "T-one.json",
        {
            "v": 2,
            "id": "T-one",
            "title": "Fix parser",
            "created": 1768178184664,
            "env": {
                "initial": {
                    "trees": [{"uri": "file:///Users/dev/my%20repo"}],
                    "platform": {"clientVersion": "0.0.1768"},
                }
            },
            "messages": [
                {
                    "role": "user",
                    "messageId": 0,
                    "meta": {"sentAt": 1768178271390},
                    "content": [{"type": "text", "text": "  hello   amp  "}],
                }
            ],
        },
    )
    _write_json(
        threads / "T-empty.json",
        {"v": 0, "id": "T-empty", "created": 1768178184664, "messages": []},
    )
    (threads / "T-broken.json").write_text("{not json", encoding="utf-8")
    outside = tmp_path / "outside.json"
    _write_json(
        outside,
        {
            "id": "T-out",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
        },
    )
    (threads / "T-link.json").symlink_to(outside)
    _write_json(
        root / "mac/amp/threads/.previous/T-old.json",
        {
            "id": "T-old",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
        },
    )

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == ["mac/amp/threads/T-one.json"]
    session = found[0]
    assert session.agent == "amp"
    assert session.machine == "mac"
    assert session.session_id == "T-one"
    assert session.title == "Fix parser"
    assert session.preview == "hello amp"
    assert session.cwd == "/Users/dev/my repo"
    assert session.started == "2026-01-12T00:36:24.664000+00:00"
    assert session.size is not None and session.size > 0


def test_parse_maps_messages_reasoning_tools_images_and_unknowns(
    tmp_path: Path,
) -> None:
    """User, assistant, tool runs, images, ledger usage, and unknowns are converted."""
    thread_file = tmp_path / "T-full.json"
    _write_json(
        thread_file,
        {
            "v": 10,
            "id": "T-full",
            "title": "Run checks",
            "created": 1768178184664,
            "env": {
                "initial": {
                    "trees": [{"uri": "file:///work/proj"}],
                    "platform": {"clientVersion": "0.0.1773"},
                }
            },
            "usageLedger": {
                "events": [
                    {
                        "toMessageId": 3,
                        "model": "claude-sonnet-4-5",
                        "timestamp": 1768178300000,
                        "tokens": {"input": 20, "output": 10, "total": 30},
                    }
                ]
            },
            "messages": [
                {
                    "role": "user",
                    "messageId": 0,
                    "meta": {"sentAt": 1768178271390},
                    "content": [
                        {"type": "text", "text": "run tests"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "mediaType": "image/png",
                                "data": "aGk=",
                            },
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "messageId": 1,
                    "state": {"type": "complete", "stopReason": "tool_use"},
                    "usage": {
                        "model": "claude-opus-4-5",
                        "timestamp": "2026-01-12T00:38:00Z",
                        "inputTokens": 120,
                        "outputTokens": 45,
                    },
                    "content": [
                        {"type": "thinking", "thinking": "planning commands"},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "Bash",
                            "input": {"cmd": "pytest"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "Read",
                            "input": {"path": "missing.py"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_3",
                            "name": "Edit",
                            "input": {"path": "a.py"},
                        },
                        {"type": "manual_bash_invocation", "command": "ls"},
                    ],
                },
                {
                    "role": "user",
                    "messageId": 2,
                    "content": [
                        {
                            "type": "tool_result",
                            "toolUseID": "toolu_1",
                            "run": {
                                "status": "done",
                                "result": {"output": "ok\n", "exitCode": 0},
                            },
                        },
                        {
                            "type": "tool_result",
                            "toolUseID": "toolu_2",
                            "run": {
                                "status": "error",
                                "error": {"message": "ENOENT"},
                            },
                        },
                        {
                            "type": "tool_result",
                            "toolUseID": "toolu_3",
                            "run": {"status": "rejected-by-user"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "messageId": 3,
                    "state": {"type": "cancelled"},
                    "content": [{"type": "text", "text": "Stopped early."}],
                },
                {"role": "parent", "messageId": 4, "content": []},
            ],
        },
    )

    parsed = HARNESS.parse(Session(path=thread_file))

    assert parsed.agent == "amp"
    assert parsed.session_id == "T-full"
    assert parsed.title == "Run checks"
    assert parsed.cwd == "/work/proj"
    assert parsed.version == "0.0.1773"
    assert [type(record) for record in parsed.records] == [
        UserRecord,
        AssistantRecord,
        ToolResultRecord,
        ToolResultRecord,
        ToolResultRecord,
        AssistantRecord,
        UnknownRecord,
    ]

    user = parsed.records[0]
    assert isinstance(user, UserRecord)
    assert user.parts == (
        TextPart(text="run tests"),
        ImagePart(mime_type="image/png", data="aGk="),
    )

    first_assistant = parsed.records[1]
    assert isinstance(first_assistant, AssistantRecord)
    assert first_assistant.model == "claude-opus-4-5"
    assert first_assistant.stop_reason == "tool_use"
    assert first_assistant.header.timestamp == "2026-01-12T00:38:00Z"
    assert first_assistant.parts == (
        ThinkingPart(text="planning commands"),
        ToolCallPart(name="Bash", arguments={"cmd": "pytest"}),
        ToolCallPart(name="Read", arguments={"path": "missing.py"}),
        ToolCallPart(name="Edit", arguments={"path": "a.py"}),
        UnknownPart(raw={"type": "manual_bash_invocation", "command": "ls"}),
    )

    done_result, err_result, rej_result = parsed.records[2:5]
    assert isinstance(done_result, ToolResultRecord)
    assert done_result.tool_name == "Bash"
    assert done_result.is_error is False
    assert isinstance(done_result.parts[0], TextPart)
    assert '"exitCode": 0' in (done_result.parts[0].text or "")

    assert isinstance(err_result, ToolResultRecord)
    assert err_result.tool_name == "Read"
    assert err_result.is_error is True
    assert err_result.parts == (TextPart(text="ENOENT"),)

    assert isinstance(rej_result, ToolResultRecord)
    assert rej_result.tool_name == "Edit"
    assert rej_result.is_error is True
    assert rej_result.parts == (TextPart(text="rejected by user"),)

    second_assistant = parsed.records[5]
    assert isinstance(second_assistant, AssistantRecord)
    assert second_assistant.model == "claude-sonnet-4-5"
    assert second_assistant.stop_reason == "cancelled"
    assert second_assistant.usage == {"input": 20, "output": 10, "total": 30}

    unknown = parsed.records[6]
    assert isinstance(unknown, UnknownRecord)
    assert unknown.raw["role"] == "parent"

    parent_ids = [record.header.parent_id for record in parsed.records]
    expected_parents = [None, *(record.header.id for record in parsed.records[:-1])]
    assert parent_ids == expected_parents


def test_parse_supports_anthropic_style_tool_result_and_raises_on_bad_files(
    tmp_path: Path,
) -> None:
    """Anthropic-style ``tool_result`` blocks work; bad files raise ``OSError``."""
    thread_file = tmp_path / "T-anthropic.json"
    _write_json(
        thread_file,
        {
            "id": "T-anthropic",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_9",
                            "name": "shell_command",
                            "input": {"command": "echo hi"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_9",
                            "is_error": False,
                            "content": "hi\n",
                        }
                    ],
                },
            ],
        },
    )

    parsed = HARNESS.parse(Session(path=thread_file))

    assert [type(record) for record in parsed.records] == [
        AssistantRecord,
        ToolResultRecord,
    ]
    result = parsed.records[1]
    assert isinstance(result, ToolResultRecord)
    assert result.tool_name == "shell_command"
    assert result.is_error is False
    assert result.parts == (TextPart(text="hi\n"),)

    broken = tmp_path / "broken.json"
    broken.write_text("{bad", encoding="utf-8")
    with pytest.raises(OSError):
        HARNESS.parse(Session(path=broken))

    not_thread = tmp_path / "other.json"
    _write_json(not_thread, {"id": "no-messages"})
    with pytest.raises(OSError):
        HARNESS.parse(Session(path=not_thread))

    with pytest.raises(OSError):
        HARNESS.parse(Session(path=tmp_path / "missing.json"))
