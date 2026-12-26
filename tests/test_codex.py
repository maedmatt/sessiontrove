"""Tests for the Codex harness."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from compression import zstd
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host, JsonObject
from sessiontrove.harnesses.codex import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    CompactionRecord,
    CustomRecord,
    ModelChangeRecord,
    Session,
    TextPart,
    ThinkingLevelRecord,
    ThinkingPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownPart,
    UnknownRecord,
    UserRecord,
)
from sessiontrove.scan import scan_archive

META: JsonObject = {
    "timestamp": "2026-08-20T10:00:00.000Z",
    "type": "session_meta",
    "payload": {
        "id": "sess-1",
        "timestamp": "2026-08-20T10:00:00.000Z",
        "cwd": "/home/user/project",
    },
}


def envelope(kind: str, payload: dict) -> dict:
    return {"timestamp": "2026-08-20T10:01:00.000Z", "type": kind, "payload": payload}


def join_lines(lines: list) -> str:
    return "".join(
        (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines
    )


def write_lines(path: Path, lines: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(join_lines(lines), encoding="utf-8")


def write_compressed_lines(path: Path, lines: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zstd.compress(join_lines(lines).encode()))


def user_message(text: str) -> dict:
    return envelope("event_msg", {"type": "user_message", "message": text})


def test_sources_honor_the_codex_home_variable(tmp_path: Path) -> None:
    """``CODEX_HOME`` moves every source."""
    codex_home = tmp_path / "codex-home"
    host = Host(home=tmp_path / "home", environ={"CODEX_HOME": str(codex_home)})

    assert [source.path for source in HARNESS.sources(host)] == [
        codex_home / "sessions",
        codex_home / "archived_sessions",
        codex_home / "history.jsonl",
        codex_home / "session_index.jsonl",
    ]


def test_archives_rollouts_history_and_thread_names_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Plain and compressed rollouts and both indexes are copied; secrets are not."""
    home = tmp_path / "home"
    write(home / ".codex/sessions/2026/08/24/rollout.jsonl")
    write(home / ".codex/sessions/2026/06/22/rollout.jsonl.zst")
    write(home / ".codex/archived_sessions/archived.jsonl")
    write(home / ".codex/archived_sessions/archived.jsonl.zst")
    write(home / ".codex/history.jsonl", '{"text":"old prompt"}\n')
    write(home / ".codex/session_index.jsonl", '{"thread_name":"title"}\n')
    write(home / ".codex/auth.json", "secret")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"codex": 6}
    assert list_files(destination / machine / "codex") == {
        "archived_sessions/archived.jsonl",
        "archived_sessions/archived.jsonl.zst",
        "history.jsonl",
        "session_index.jsonl",
        "sessions/2026/06/22/rollout.jsonl.zst",
        "sessions/2026/08/24/rollout.jsonl",
    }


def test_directory_at_history_file_path_is_refused(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """A directory placed at ``history.jsonl`` is reported and nothing in it copies."""
    home = tmp_path / "home"
    write(home / ".codex/history.jsonl/another.secret", "secret")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"codex": 0}
    assert [(failure.harness, failure.path) for failure in report.failures] == [
        ("codex", home / ".codex/history.jsonl")
    ]
    assert list_files(destination) == set()


def test_find_discovers_rollouts_in_both_stores(tmp_path: Path) -> None:
    """Rollouts are found in the current and the archived sessions."""
    root = tmp_path / "archive"
    write_lines(
        root / "mac/codex/sessions/2026/08/24/rollout.jsonl",
        [
            META,
            envelope(
                "event_msg",
                {"type": "user_message", "message": " explain  this  repo "},
            ),
        ],
    )
    write_lines(root / "mac/codex/archived_sessions/old.jsonl", [META])
    subagent = dict(META, payload=dict(META["payload"], source={"subagent": "review"}))
    write_lines(root / "mac/codex/sessions/2026/08/24/subagent.jsonl", [subagent])
    guardian = dict(
        META, payload=dict(META["payload"], source={"subagent": {"other": "guardian"}})
    )
    write_lines(root / "mac/codex/sessions/2026/08/24/guardian.jsonl", [guardian])
    write_lines(root / "mac/codex/history.jsonl", [{"text": "prompt"}])
    write_lines(
        root / "mac/codex/session_index.jsonl",
        [{"id": "sess-1", "thread_name": "Explain the repo", "updated_at": "x"}],
    )
    outside = tmp_path / "outside.jsonl"
    write_lines(outside, [META])
    (root / "mac/codex/sessions/link.jsonl").symlink_to(outside)
    write_lines(root / "mac/codex/sessions/.previous/old.jsonl", [META])

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == [
        "mac/codex/sessions/2026/08/24/rollout.jsonl",
        "mac/codex/archived_sessions/old.jsonl",
    ]
    session = found[0]
    assert session.agent == "codex"
    assert session.machine == "mac"
    assert session.cwd == "/home/user/project"
    assert session.preview == "explain this repo"
    assert session.title == "Explain the repo"


def test_find_lists_compressed_rollouts(tmp_path: Path) -> None:
    """A rollout that Codex compressed is listed with its preview."""
    root = tmp_path / "archive"
    write_compressed_lines(
        root / "mac/codex/sessions/2026/06/22/rollout-1.jsonl.zst",
        [META, user_message("explain this repo")],
    )

    found = scan_archive(root, (HARNESS,))

    assert len(found) == 1
    session = found[0]
    assert session.id == "mac/codex/sessions/2026/06/22/rollout-1.jsonl.zst"
    assert session.name == "rollout-1"
    assert session.session_id == "sess-1"
    assert session.preview == "explain this repo"


@pytest.mark.parametrize(
    ("plain_mtime_s", "compressed_mtime_s", "expected"),
    [
        (100, 200, "rollout-1.jsonl.zst"),
        (200, 100, "rollout-1.jsonl"),
        (100, 100, "rollout-1.jsonl.zst"),
    ],
)
def test_find_lists_one_file_of_a_plain_and_compressed_pair(
    tmp_path: Path, plain_mtime_s: int, compressed_mtime_s: int, expected: str
) -> None:
    """Of a rollout archived in both forms, the file modified last is listed."""
    sessions = tmp_path / "archive/mac/codex/sessions"
    write_lines(sessions / "rollout-1.jsonl", [META])
    write_compressed_lines(sessions / "rollout-1.jsonl.zst", [META])
    os.utime(sessions / "rollout-1.jsonl", (plain_mtime_s, plain_mtime_s))
    os.utime(sessions / "rollout-1.jsonl.zst", (compressed_mtime_s, compressed_mtime_s))

    found = scan_archive(tmp_path / "archive", (HARNESS,))

    assert [session.path.name for session in found] == [expected]


def test_parse_reads_a_compressed_rollout_like_a_plain_one(tmp_path: Path) -> None:
    """The same lines give the same records, compressed or not."""
    lines = [META, user_message("hello"), "not json", envelope("compacted", {})]
    write_lines(tmp_path / "plain/rollout.jsonl", lines)
    write_compressed_lines(tmp_path / "compressed/rollout.jsonl.zst", lines)

    plain = HARNESS.parse(Session(path=tmp_path / "plain/rollout.jsonl"))
    compressed = HARNESS.parse(Session(path=tmp_path / "compressed/rollout.jsonl.zst"))

    assert len(plain.records) == 3
    assert compressed == plain


@pytest.mark.parametrize("damage", ["not zstd data", "truncated"])
def test_damaged_compressed_rollout_is_skipped_and_cannot_be_parsed(
    tmp_path: Path, damage: str
) -> None:
    """A compressed rollout that cannot be read is not listed and raises OSError."""
    path = tmp_path / "archive/mac/codex/sessions/rollout-1.jsonl.zst"
    write_compressed_lines(path, [META] + [user_message("hello")] * 200)
    data = path.read_bytes()
    path.write_bytes(b"not zstd data" if damage == "not zstd data" else data[:40])

    assert scan_archive(tmp_path / "archive", (HARNESS,)) == []
    with pytest.raises(OSError, match="cannot decompress"):
        HARNESS.parse(Session(path=path))


def test_damaged_preferred_rollout_falls_back_to_readable_sibling(
    tmp_path: Path,
) -> None:
    """If the newer compressed rollout is unreadable, the plain sibling is listed."""
    sessions = tmp_path / "archive/mac/codex/sessions"
    plain = sessions / "x.jsonl"
    compressed = sessions / "x.jsonl.zst"
    write_lines(plain, [META, user_message("notes")])
    compressed.write_bytes(b"bad")
    os.utime(plain, (100, 100))
    os.utime(compressed, (200, 200))

    found = scan_archive(tmp_path / "archive", (HARNESS,))

    assert len(found) == 1
    assert found[0].path == plain
    assert found[0].preview == "notes"


def test_unreadable_plain_preferred_rollout_falls_back_to_compressed_sibling(
    tmp_path: Path,
) -> None:
    """If the newer plain rollout cannot be opened, the compressed sibling is listed."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    sessions = tmp_path / "archive/mac/codex/sessions"
    plain = sessions / "x.jsonl"
    compressed = sessions / "x.jsonl.zst"
    write_lines(plain, [META, user_message("plain")])
    write_compressed_lines(compressed, [META, user_message("compressed notes")])
    os.utime(compressed, (100, 100))
    os.utime(plain, (200, 200))
    os.chmod(plain, 0o000)

    try:
        found = scan_archive(tmp_path / "archive", (HARNESS,))
    finally:
        os.chmod(plain, 0o600)

    assert len(found) == 1
    assert found[0].path == compressed
    assert found[0].preview == "compressed notes"


def test_parse_maps_and_deduplicates_the_two_streams(tmp_path: Path) -> None:
    """Text comes from events and tool calls from response items, each once."""
    session = tmp_path / "rollout.jsonl"
    write_lines(
        session,
        [
            META,
            envelope(
                "turn_context",
                {"model": "gpt-5-codex", "effort": "medium", "cwd": "/x"},
            ),
            envelope("event_msg", {"type": "user_message", "message": "run ls"}),
            envelope(
                "response_item",
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "<environment>"}],
                },
            ),
            envelope(
                "response_item",
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "planning"}],
                    "encrypted_content": "xxx",
                },
            ),
            envelope("event_msg", {"type": "agent_reasoning", "text": "planning"}),
            envelope(
                "response_item",
                {
                    "type": "function_call",
                    "name": "shell",
                    "arguments": '{"command":["bash","-lc","ls"]}',
                    "call_id": "call-1",
                },
            ),
            envelope(
                "response_item",
                {
                    "type": "function_call_output",
                    "call_id": "call-1",
                    "output": '{"output":"a.txt","metadata":{"exit_code":1}}',
                },
            ),
            envelope("event_msg", {"type": "token_count", "info": None}),
            envelope("event_msg", {"type": "agent_message", "message": "Done."}),
            envelope(
                "turn_context",
                {"model": "gpt-5-codex", "effort": "medium", "cwd": "/x"},
            ),
            envelope("turn_context", {"model": "gpt-5.2-codex", "effort": "medium"}),
            envelope("compacted", {"message": "summary of dropped turns"}),
            envelope("event_msg", {"type": "turn_aborted", "reason": "interrupted"}),
            "broken line",
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    assert parsed.session_id == "sess-1"
    assert parsed.started == "2026-08-20T10:00:00.000Z"
    assert parsed.cwd == "/home/user/project"
    assert [type(record) for record in parsed.records] == [
        ModelChangeRecord,
        ThinkingLevelRecord,
        UserRecord,
        AssistantRecord,
        AssistantRecord,
        ToolResultRecord,
        AssistantRecord,
        ModelChangeRecord,
        CompactionRecord,
        CustomRecord,
        UnknownRecord,
    ]

    chain = [record.header.parent_id for record in parsed.records]
    assert chain == [None] + [record.header.id for record in parsed.records[:-1]]

    reasoning, call = parsed.records[3], parsed.records[4]
    assert isinstance(reasoning, AssistantRecord)
    assert reasoning.parts == (ThinkingPart(text="planning"),)
    assert isinstance(call, AssistantRecord)
    assert call.model == "gpt-5-codex"
    assert isinstance(call.parts[0], ToolCallPart)
    assert call.parts[0].name == "shell"

    result = parsed.records[5]
    assert isinstance(result, ToolResultRecord)
    assert result.tool_name == "shell"
    assert result.is_error is True
    assert result.parts == (TextPart(text="a.txt"),)

    answer = parsed.records[6]
    assert isinstance(answer, AssistantRecord)
    assert answer.parts == (TextPart(text="Done."),)
    model_change = parsed.records[7]
    assert isinstance(model_change, ModelChangeRecord)
    assert model_change.model == "gpt-5.2-codex"
    compaction = parsed.records[8]
    assert isinstance(compaction, CompactionRecord)
    assert compaction.summary == "summary of dropped turns"
    custom = parsed.records[9]
    assert isinstance(custom, CustomRecord)
    assert custom.custom_type == "turn_aborted"
    unknown = parsed.records[10]
    assert isinstance(unknown, UnknownRecord)
    assert unknown.raw == "broken line"


def test_parse_handles_newer_multi_agent_rollouts(tmp_path: Path) -> None:
    """Record types of multi-agent rollouts are converted or left out."""
    session = tmp_path / "rollout.jsonl"
    write_lines(
        session,
        [
            META,
            envelope("world_state", {"full": True, "state": {}}),
            envelope("inter_agent_communication_metadata", {"x": 1}),
            envelope("event_msg", {"type": "thread_settings_applied", "settings": {}}),
            envelope("event_msg", {"type": "sub_agent_activity", "detail": "…"}),
            envelope(
                "response_item",
                {
                    "type": "agent_message",
                    "author": "/root/a",
                    "recipient": "/root/b",
                    "content": [{"type": "input_text", "text": "NEW_TASK"}],
                },
            ),
            envelope(
                "response_item",
                {
                    "type": "tool_search_call",
                    "call_id": "call-2",
                    "arguments": '{"query": "read file"}',
                },
            ),
            envelope(
                "response_item",
                {
                    "type": "tool_search_output",
                    "call_id": "call-2",
                    "tools": [{"name": "mcp__x"}],
                },
            ),
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    assert [type(record) for record in parsed.records] == [
        CustomRecord,
        AssistantRecord,
        ToolResultRecord,
    ]
    custom, call, result = parsed.records
    assert isinstance(custom, CustomRecord)
    assert custom.custom_type == "inter-agent message"
    assert isinstance(call, AssistantRecord)
    assert isinstance(call.parts[0], ToolCallPart)
    assert call.parts[0].name == "tool_search"
    assert isinstance(result, ToolResultRecord)
    assert result.tool_name == "tool_search"


def completed_item(item: dict) -> dict:
    return envelope("event_msg", {"type": "item_completed", "item": item})


def test_find_and_parse_read_messages_written_as_items(tmp_path: Path) -> None:
    """Rollouts that write messages as completed items show both sides."""
    path = tmp_path / "codex/sessions/2026/11/20/rollout-items.jsonl"
    user_item = {
        "type": "UserMessage",
        "content": [
            {"type": "text", "text": " run  the tests ", "text_elements": []},
            {"type": "local_image", "path": "/tmp/shot.png"},
        ],
    }
    agent_item = {
        "type": "AgentMessage",
        "phase": "final_answer",
        "content": [{"type": "Text", "text": "All tests pass."}],
    }
    command_item = {"type": "CommandExecution", "command": ["pytest"]}
    write_lines(
        path,
        [
            META,
            completed_item(user_item),
            completed_item(command_item),
            envelope("token_usage_record", {"total_tokens": 12}),
            completed_item(agent_item),
        ],
    )

    [session] = scan_archive(tmp_path, (HARNESS,))
    records = HARNESS.parse(session).records

    assert session.preview == "run the tests"
    user, assistant = records
    assert isinstance(user, UserRecord)
    assert user.parts == (
        TextPart(text=" run  the tests "),
        UnknownPart(raw={"type": "local_image", "path": "/tmp/shot.png"}),
    )
    assert isinstance(assistant, AssistantRecord)
    assert assistant.parts == (TextPart(text="All tests pass."),)


def test_parse_populates_title_from_session_index(tmp_path: Path) -> None:
    """``parse()`` carries the thread name from ``session_index.jsonl``."""
    store = tmp_path / "mac/codex"
    path = store / "sessions/2026/08/21/rollout.jsonl"
    write_lines(path, [META, user_message("hello")])
    (store / "session_index.jsonl").write_text(
        json.dumps({"id": "sess-1", "thread_name": "Ship release"}) + "\n",
        encoding="utf-8",
    )

    parsed_standalone = HARNESS.parse(Session(path=path))
    [session] = scan_archive(tmp_path, (HARNESS,))
    parsed_scanned = HARNESS.parse(session)

    assert parsed_standalone.title == "Ship release"
    assert parsed_scanned.title == "Ship release"


@pytest.mark.parametrize("damaged_lines", [[], ["{}"], [envelope("event_msg", {})]])
def test_rollout_without_a_header_falls_back_to_its_sibling(
    tmp_path: Path, damaged_lines: list
) -> None:
    """A newer copy that decompresses but holds no header is not preferred."""
    path = tmp_path / "codex/sessions/rollout.jsonl"
    write_lines(path, [META, user_message("readable copy")])
    os.utime(path, (1_000, 1_000))
    write_compressed_lines(path.with_name("rollout.jsonl.zst"), damaged_lines)

    [session] = HARNESS.find_sessions(tmp_path / "codex")

    assert session.path == path
    assert session.preview == "readable copy"


def test_rollout_with_a_truncated_tail_is_read_from_its_sibling(tmp_path: Path) -> None:
    """The other copy is shown, and the transcript note says so without turn 0."""
    path = tmp_path / "codex/sessions/rollout.jsonl"
    lines = [META, *(user_message(f"message {number}") for number in range(5_000))]
    write_lines(path, lines)
    os.utime(path, (1_000, 1_000))
    compressed = path.with_name("rollout.jsonl.zst")
    write_compressed_lines(compressed, lines)
    compressed.write_bytes(compressed.read_bytes()[:-2])
    [session] = HARNESS.find_sessions(tmp_path / "codex")
    assert session.path == compressed
    assert session.note is None

    parsed = HARNESS.parse(session)

    assert len(parsed.records) == 5_000
    assert isinstance(parsed.records[0], UserRecord)
    assert parsed.note is not None
    assert "damaged" in parsed.note


def test_older_copy_chosen_while_listing_says_so(tmp_path: Path) -> None:
    """The notice is carried on both Session and Transcript when listing falls back."""
    path = tmp_path / "codex/sessions/rollout.jsonl"
    write_lines(path, [META, user_message("readable copy")])
    os.utime(path, (1_000, 1_000))
    write_compressed_lines(path.with_name("rollout.jsonl.zst"), [])
    [session] = HARNESS.find_sessions(tmp_path / "codex")

    assert session.note is not None
    assert "damaged" in session.note

    parsed = HARNESS.parse(session)

    assert parsed.note == session.note
    assert len(parsed.records) == 1
    assert isinstance(parsed.records[0], UserRecord)


def test_sibling_of_another_session_is_not_shown(tmp_path: Path) -> None:
    """A damaged rollout is an error when the other file has a different id."""
    path = tmp_path / "codex/sessions/rollout.jsonl"
    lines = [META, *(user_message(f"message {number}") for number in range(5_000))]
    other = envelope("session_meta", {"id": "another-session"})
    write_lines(path, [other, user_message("not this session")])
    os.utime(path, (1_000, 1_000))
    compressed = path.with_name("rollout.jsonl.zst")
    write_compressed_lines(compressed, lines)
    compressed.write_bytes(compressed.read_bytes()[:-2])
    [session] = HARNESS.find_sessions(tmp_path / "codex")

    with pytest.raises(OSError, match="cannot decompress"):
        HARNESS.parse(session)


def test_image_only_first_user_item_keeps_user_starter(tmp_path: Path) -> None:
    """A non-text first user turn keeps starter ``user`` before a peer turn."""
    path = tmp_path / "codex/sessions/2026/11/20/rollout-img.jsonl"
    write_lines(
        path,
        [
            META,
            completed_item(
                {
                    "type": "UserMessage",
                    "content": [{"type": "local_image", "path": "/tmp/shot.png"}],
                }
            ),
            user_message("[from peer] follow up"),
        ],
    )

    [session] = scan_archive(tmp_path, (HARNESS,))
    first_user = HARNESS.parse(session).records[0]

    assert isinstance(first_user, UserRecord)
    assert (first_user.author, first_user.sender) == ("user", None)
    assert (session.author, session.sender) == ("user", None)
    assert session.preview == "[from peer] follow up"
