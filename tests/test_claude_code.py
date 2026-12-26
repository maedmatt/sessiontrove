"""Tests for the Claude Code harness."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.harness import Host
from sessiontrove.harnesses.claude_code import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    CompactionRecord,
    ImagePart,
    Session,
    TextPart,
    ToolCallPart,
    ToolResultRecord,
    UnknownRecord,
    UserRecord,
)
from sessiontrove.scan import scan_archive


def record(kind: str, uuid: str, parent: str | None, **extra) -> dict:
    return {
        "type": kind,
        "uuid": uuid,
        "parentUuid": parent,
        "sessionId": "sess-1",
        "timestamp": "2026-08-20T10:00:00.000Z",
        "cwd": "/home/user/project",
        "version": "2.0.0",
        **extra,
    }


def write_lines(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [line if isinstance(line, str) else json.dumps(line) for line in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_sources_honor_the_config_directory_variable(tmp_path: Path) -> None:
    """``CLAUDE_CONFIG_DIR`` moves both sources."""
    config_dir = tmp_path / "claude"
    host = Host(home=tmp_path / "home", environ={"CLAUDE_CONFIG_DIR": str(config_dir)})

    assert [source.path for source in HARNESS.sources(host)] == [
        config_dir / "projects",
        config_dir / "history.jsonl",
    ]


def test_archives_transcripts_tool_results_and_history_only(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Transcripts, their tool results, and the history are copied; settings are not."""
    home = tmp_path / "home"
    claude = home / ".claude"
    write(claude / "history.jsonl", '{"display":"old prompt"}\n')
    write(claude / "projects/project/session.jsonl")
    write(claude / "projects/project/session/subagents/agent-one.jsonl")
    write(claude / "projects/project/session/subagents/agent-one.meta.json")
    write(claude / "projects/project/session/tool-results/output.txt")
    write(claude / "projects/project/session/tool-results/pdf-one/page-1.jpg")
    write(claude / "projects/project/sessions-index.json", "not a conversation")
    write(claude / "projects/project/memory/notes.md", "not a conversation")
    write(claude / "settings.json", "not a conversation")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"claude-code": 6}
    assert list_files(destination / machine / "claude-code") == {
        "history.jsonl",
        "projects/project/session.jsonl",
        "projects/project/session/subagents/agent-one.jsonl",
        "projects/project/session/subagents/agent-one.meta.json",
        "projects/project/session/tool-results/output.txt",
        "projects/project/session/tool-results/pdf-one/page-1.jpg",
    }


def test_find_discovers_sessions_with_titles_and_previews(tmp_path: Path) -> None:
    """Transcripts are listed with their title and first typed prompt."""
    root = tmp_path / "archive"
    session = root / "mac/claude-code/projects/proj/abc.jsonl"
    write_lines(
        session,
        [
            {"type": "mode", "mode": "default", "sessionId": "sess-1"},
            record(
                "user",
                "u1",
                None,
                message={
                    "role": "user",
                    "content": "<command-name>/clear</command-name>",
                },
            ),
            record(
                "user",
                "u2",
                "u1",
                message={"role": "user", "content": "  hello   claude  "},
            ),
            {"type": "ai-title", "aiTitle": "Fix the parser", "sessionId": "sess-1"},
        ],
    )
    write_lines(root / "mac/claude-code/history.jsonl", [{"display": "prompt"}])
    subagent = root / "mac/claude-code/projects/proj/abc/subagents/agent-x.jsonl"
    write_lines(
        subagent, [record("user", "s1", None, message={"role": "user", "content": "x"})]
    )
    outside = tmp_path / "outside.jsonl"
    write_lines(
        outside, [record("user", "o1", None, message={"role": "user", "content": "x"})]
    )
    (root / "mac/claude-code/projects/proj/link.jsonl").symlink_to(outside)
    write_lines(
        root / "mac/claude-code/projects/.previous/old.jsonl",
        [record("user", "p1", None, message={"role": "user", "content": "old"})],
    )

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == [
        "mac/claude-code/projects/proj/abc.jsonl"
    ]
    found_session = found[0]
    assert found_session.agent == "claude-code"
    assert found_session.machine == "mac"
    assert found_session.cwd == "/home/user/project"
    assert found_session.title == "Fix the parser"
    assert found_session.preview == "hello claude"


def test_parse_maps_messages_tools_and_system_records(tmp_path: Path) -> None:
    """Messages, tool calls, tool results, and system records are converted."""
    session = tmp_path / "session.jsonl"
    write_lines(
        session,
        [
            {"type": "file-history-snapshot", "messageId": "m", "snapshot": {}},
            record("user", "a", None, message={"role": "user", "content": "run ls"}),
            record(
                "assistant",
                "b",
                "a",
                message={
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "usage": {"input_tokens": 10},
                    "content": [
                        {"type": "thinking", "thinking": "planning"},
                        {"type": "text", "text": "Listing."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "Bash",
                            "input": {"command": "ls"},
                        },
                    ],
                },
            ),
            record(
                "system",
                "noise",
                "b",
                subtype="turn_duration",
                durationMs=5,
            ),
            record(
                "user",
                "c",
                "noise",
                message={
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": False,
                            "content": [
                                {"type": "text", "text": "a.txt"},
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
                    ],
                },
            ),
            record(
                "system",
                "d",
                "c",
                subtype="compact_boundary",
                content="Conversation compacted",
                compactMetadata={"preTokens": 84000},
            ),
            record("mystery", "e", "d", payload=[1]),
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    assert parsed.agent == "claude-code"
    assert parsed.session_id == "sess-1"
    assert parsed.cwd == "/home/user/project"
    assert [type(entry) for entry in parsed.records] == [
        UserRecord,
        AssistantRecord,
        ToolResultRecord,
        CompactionRecord,
        UnknownRecord,
    ]

    user, assistant, result, compaction, unknown = parsed.records
    assert isinstance(user, UserRecord)
    assert user.parts == (TextPart(text="run ls"),)
    assert isinstance(assistant, AssistantRecord)
    assert assistant.model == "claude-fable-5"
    assert assistant.parts[2] == ToolCallPart(name="Bash", arguments={"command": "ls"})
    assert isinstance(result, ToolResultRecord)
    assert result.tool_name == "Bash"
    assert result.is_error is False
    assert result.parts == (
        TextPart(text="a.txt"),
        ImagePart(mime_type="image/png", data="aGk="),
    )
    assert result.header.parent_id == "b", "skipped records must not break the chain"
    assert isinstance(compaction, CompactionRecord)
    assert compaction.tokens_before == 84000
    assert isinstance(unknown, UnknownRecord)
    assert unknown.raw["type"] == "mystery"


def test_parse_emits_one_record_per_tool_result_and_keeps_parent_chain(
    tmp_path: Path,
) -> None:
    """Multiple tool results in one user line become separate records in the chain."""
    session = tmp_path / "session.jsonl"
    write_lines(
        session,
        [
            record(
                "assistant",
                "a1",
                None,
                message={
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
            ),
            record(
                "user",
                "u1",
                "a1",
                message={
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "is_error": False,
                            "content": "ok",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "is_error": True,
                            "content": "missing",
                        },
                    ],
                },
            ),
            record(
                "assistant",
                "a2",
                "u1",
                message={"role": "assistant", "content": "Done."},
            ),
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    assert [type(entry) for entry in parsed.records] == [
        AssistantRecord,
        ToolResultRecord,
        ToolResultRecord,
        AssistantRecord,
    ]
    _, first_res, second_res, reply = parsed.records
    assert isinstance(first_res, ToolResultRecord)
    assert first_res.tool_name == "Bash"
    assert first_res.header.parent_id == "a1"
    assert isinstance(second_res, ToolResultRecord)
    assert second_res.tool_name == "Read"
    assert second_res.is_error is True
    assert second_res.header.parent_id == first_res.header.id
    assert reply.header.parent_id == second_res.header.id


def test_parse_skips_sidechains_and_keeps_bad_lines(tmp_path: Path) -> None:
    """Sidechain records are left out, and a broken line stays as raw text."""
    session = tmp_path / "session.jsonl"
    write_lines(
        session,
        [
            record("user", "a", None, message={"role": "user", "content": "hi"}),
            record(
                "user",
                "side",
                None,
                isSidechain=True,
                message={"role": "user", "content": "subagent"},
            ),
            "not json at all",
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    assert [type(entry) for entry in parsed.records] == [UserRecord, UnknownRecord]
    assert isinstance(parsed.records[1], UnknownRecord)
    assert parsed.records[1].raw == "not json at all"


def test_tool_results_skips_temporary_and_lock_files(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """``*.tmp`` and ``*.lock`` files under ``tool-results`` are not archived."""
    home = tmp_path / "home"
    results = home / ".claude/projects/proj/tool-results"
    write(results / "out.txt", "keep")
    write(results / "out.tmp", "skip")
    write(results / "out.lock", "skip")
    destination = tmp_path / "archive"

    report = archive(destination, machine, (HARNESS,), host=Host(home=home))

    assert report.num_copied == {"claude-code": 1}
    archived = destination / machine / "claude-code/projects/proj/tool-results"
    assert (archived / "out.txt").is_file()
    assert not (archived / "out.tmp").exists()
    assert not (archived / "out.lock").exists()


def test_find_sessions_populates_session_id(tmp_path: Path) -> None:
    """Claude Code session rows carry the native ``sessionId``."""
    session_file = tmp_path / "mac/claude-code/projects/proj/sess.jsonl"
    write_lines(
        session_file,
        [
            record(
                "user",
                "u1",
                None,
                sessionId="native-sess-1",
                message={"role": "user", "content": "hi"},
            )
        ],
    )

    [session] = scan_archive(tmp_path, (HARNESS,))

    assert session.session_id == "native-sess-1"
    assert session.author == "user"


def test_parse_recovers_queued_command_attachments_without_duplicates(
    tmp_path: Path,
) -> None:
    """``queued_command`` attachments appear in order and never duplicate user rows."""
    session = tmp_path / "session.jsonl"
    write_lines(
        session,
        [
            record(
                "user",
                "u1",
                None,
                origin={"kind": "human"},
                message={"role": "user", "content": "start work"},
            ),
            record(
                "attachment",
                "att-other",
                "u1",
                attachment={"type": "environment", "text": "skip me"},
            ),
            record(
                "attachment",
                "q1",
                "att-other",
                attachment={
                    "type": "queued_command",
                    "prompt": "follow up while busy",
                    "origin": {"kind": "human"},
                    "commandMode": "prompt",
                    "timestamp": "2026-08-20T10:02:00.000Z",
                    "source_uuid": "src-1",
                },
            ),
            record(
                "attachment",
                "q-peer",
                "q1",
                attachment={
                    "type": "queued_command",
                    "prompt": '<agent-message from="worker">done</agent-message>',
                    "origin": {"kind": "peer", "name": "worker"},
                    "commandMode": "prompt",
                    "isMeta": True,
                },
            ),
            record(
                "attachment",
                "q-task",
                "q-peer",
                attachment={
                    "type": "queued_command",
                    "prompt": "<task-notification>finished</task-notification>",
                    "commandMode": "task-notification",
                },
            ),
            record(
                "attachment",
                "q-dup",
                "q-task",
                attachment={
                    "type": "queued_command",
                    "prompt": "duplicate prompt",
                    "origin": {"kind": "human"},
                    "source_uuid": "u2",
                },
            ),
            record(
                "user",
                "u2",
                "q-dup",
                origin={"kind": "human"},
                message={"role": "user", "content": "duplicate prompt"},
            ),
        ],
    )

    parsed = HARNESS.parse(Session(path=session))

    users = [entry for entry in parsed.records if isinstance(entry, UserRecord)]
    assert [u.header.id for u in users] == ["u1", "q1", "q-peer", "q-task", "u2"]
    assert [(u.author, u.sender) for u in users] == [
        ("user", None),
        ("user", None),
        ("agent", "worker"),
        ("system", None),
        ("user", None),
    ]
    assert users[1].header.parent_id == "u1"
    assert users[1].header.timestamp == "2026-08-20T10:02:00.000Z"
    assert users[4].header.parent_id == "q-task"


def test_equal_text_with_different_ids_is_not_merged(tmp_path: Path) -> None:
    """A queued peer message and human message sharing parent and text stay distinct."""
    session = tmp_path / "mac/claude-code/projects/proj/distinct.jsonl"
    write_lines(
        session,
        [
            record(
                "attachment",
                "q-peer",
                None,
                attachment={
                    "type": "queued_command",
                    "prompt": "run the checks",
                    "origin": {"kind": "peer", "name": "worker"},
                    "source_uuid": "src-peer",
                },
            ),
            record(
                "user",
                "u-human",
                None,
                origin={"kind": "human"},
                message={"role": "user", "content": "run the checks"},
            ),
        ],
    )

    [listed] = scan_archive(tmp_path, (HARNESS,))
    parsed = HARNESS.parse(listed)
    users = [entry for entry in parsed.records if isinstance(entry, UserRecord)]

    assert [u.header.id for u in users] == ["q-peer", "u-human"]
    assert [(u.author, u.sender) for u in users] == [
        ("agent", "worker"),
        ("user", None),
    ]
    assert listed.author == "agent"
    assert listed.sender == "worker"


def test_matching_id_merge_preserves_known_origin_and_starter_matches_kept_record(
    tmp_path: Path,
) -> None:
    """Known origin survives merge in either order and listing agrees with parse."""
    first = tmp_path / "mac/claude-code/projects/proj/queued_first.jsonl"
    write_lines(
        first,
        [
            record(
                "attachment",
                "q1",
                None,
                attachment={
                    "type": "queued_command",
                    "prompt": "please check",
                    "origin": {"kind": "peer", "name": "worker"},
                    "source_uuid": "u1",
                },
            ),
            record(
                "user",
                "u1",
                "q1",
                message={"role": "user", "content": "please check"},
            ),
        ],
    )
    second = tmp_path / "mac/claude-code/projects/proj/user_first.jsonl"
    write_lines(
        second,
        [
            record(
                "user",
                "u2",
                None,
                message={"role": "user", "content": "please check"},
            ),
            record(
                "attachment",
                "q2",
                "u2",
                attachment={
                    "type": "queued_command",
                    "prompt": "please check",
                    "origin": {"kind": "peer", "name": "worker"},
                    "source_uuid": "u2",
                },
            ),
        ],
    )

    by_name = {s.name: s for s in scan_archive(tmp_path, (HARNESS,))}
    for name, expected_id in (("queued_first", "u1"), ("user_first", "u2")):
        session = by_name[name]
        parsed = HARNESS.parse(session)
        users = [entry for entry in parsed.records if isinstance(entry, UserRecord)]
        assert [u.header.id for u in users] == [expected_id]
        assert (users[0].author, users[0].sender) == ("agent", "worker")
        assert (session.author, session.sender) == ("agent", "worker")


def test_starter_from_image_only_first_turn_ignores_later_peer_message(
    tmp_path: Path,
) -> None:
    """Starter author comes from the first user turn even when preview comes later."""
    session = tmp_path / "mac/claude-code/projects/proj/img_first.jsonl"
    write_lines(
        session,
        [
            record(
                "user",
                "u1",
                None,
                message={
                    "role": "user",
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
            ),
            record(
                "user",
                "u2",
                "u1",
                message={"role": "user", "content": "[from peer] follow up"},
            ),
        ],
    )

    [listed] = scan_archive(tmp_path, (HARNESS,))
    parsed = HARNESS.parse(listed)
    users = [entry for entry in parsed.records if isinstance(entry, UserRecord)]

    assert (users[0].author, users[0].sender) == ("user", None)
    assert (listed.author, listed.sender) == ("user", None)
    assert listed.preview == "[from peer] follow up"
