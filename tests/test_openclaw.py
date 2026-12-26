"""Tests for the OpenClaw harness."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.archive import archive
from sessiontrove.harness import Host, Source
from sessiontrove.harnesses.openclaw import HARNESS
from sessiontrove.records import Session, TextPart, UserRecord
from sessiontrove.scan import scan_archive


def session_lines(session_id: str, text: str) -> list:
    return [
        {
            "type": "session",
            "version": 3,
            "id": session_id,
            "timestamp": "2026-08-20T10:00:00.000Z",
            "cwd": "/home/kai/.openclaw/workspace",
        },
        {
            "type": "message",
            "id": "a",
            "parentId": None,
            "timestamp": "2026-08-20T10:01:00.000Z",
            "message": {"role": "user", "content": text},
        },
    ]


def write_lines(path: Path, lines: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )


def test_archives_the_sessions_directory_of_every_agent(
    tmp_path: Path,
    machine: str,
    write: Callable[..., None],
    list_files: Callable[[Path], set[str]],
) -> None:
    """Each agent with a sessions directory is a source, without temporary files."""
    state = tmp_path / "openclaw-state"
    main_sessions = state / "agents/main/sessions"
    worker_sessions = state / "agents/worker/sessions"
    write(main_sessions / "sessions.json")
    write(main_sessions / "session.jsonl")
    write(main_sessions / "session.jsonl.reset.2026-08-24T18-00-00.000Z")
    write(main_sessions / "session.jsonl.deleted.2026-08-24T18-00-00.000Z")
    write(main_sessions / "session.trajectory.jsonl")
    write(main_sessions / "session.trajectory-path.json")
    write(main_sessions / ".usage-cost-cache.json")
    write(main_sessions / "sessions.json.bak.repair")
    write(main_sessions / "session.jsonl.migrated")
    write(main_sessions / "session.jsonl.lock", "ephemeral")
    write(main_sessions / ".usage-cost-cache.json.123.tmp", "ephemeral")
    write(state / "agents/main/agent/auth-profiles.json", "secret")
    write(state / "agents/main/agent/codex-home/sessions/rollout.jsonl", "duplicate")
    write(worker_sessions / "worker.jsonl")
    write(state / "agents/no-sessions/agent/runtime.json", "unrelated")
    host = Host(home=tmp_path / "home", environ={"OPENCLAW_STATE_DIR": str(state)})

    assert HARNESS.sources(host) == (
        Source(
            path=main_sessions,
            target=Path("agents/main/sessions"),
            exclude_patterns=("*.lock", "*.tmp"),
        ),
        Source(
            path=worker_sessions,
            target=Path("agents/worker/sessions"),
            exclude_patterns=("*.lock", "*.tmp"),
        ),
    )

    destination = tmp_path / "archive"
    report = archive(destination, machine, (HARNESS,), host=host)

    assert report.num_copied == {"openclaw": 10}
    assert list_files(destination / machine / "openclaw") == {
        "agents/main/sessions/.usage-cost-cache.json",
        "agents/main/sessions/session.jsonl",
        "agents/main/sessions/session.jsonl.deleted.2026-08-24T18-00-00.000Z",
        "agents/main/sessions/session.jsonl.migrated",
        "agents/main/sessions/session.jsonl.reset.2026-08-24T18-00-00.000Z",
        "agents/main/sessions/session.trajectory-path.json",
        "agents/main/sessions/session.trajectory.jsonl",
        "agents/main/sessions/sessions.json",
        "agents/main/sessions/sessions.json.bak.repair",
        "agents/worker/sessions/worker.jsonl",
    }


def test_defaults_to_the_state_directory_under_home(tmp_path: Path) -> None:
    """Without ``OPENCLAW_STATE_DIR`` the agents are read from ``~/.openclaw``."""
    sessions = tmp_path / ".openclaw/agents/main/sessions"
    sessions.mkdir(parents=True)

    host = Host(home=tmp_path)

    assert [source.path for source in HARNESS.sources(host)] == [sessions]


def test_no_sources_without_an_agents_directory(tmp_path: Path) -> None:
    """A machine without OpenClaw has no sources."""
    assert HARNESS.sources(Host(home=tmp_path)) == ()


def test_find_walks_personas_and_labels_sessions(tmp_path: Path) -> None:
    """Every agent is searched, with the index label or the agent name as title."""
    root = tmp_path / "archive"
    main = root / "mac/openclaw/agents/main/sessions"
    write_lines(main / "s1.jsonl", session_lines("s1", "check the weather"))
    write_lines(main / "s2.jsonl", session_lines("s2", "unlabeled chat"))
    (main / "sessions.json").write_text(
        json.dumps(
            {
                "agent:main:cron:x": {"sessionId": "s1", "label": "Cron: umbrella"},
                "agent:main:heartbeat": {"sessionId": "missing"},
            }
        ),
        encoding="utf-8",
    )
    write_lines(
        root / "mac/openclaw/agents/sable/sessions/s3.jsonl",
        session_lines("s3", "hello sable"),
    )
    trajectory = main / "s1.trajectory.jsonl"
    trajectory.write_text(
        '{"traceSchema":"openclaw-trajectory","type":"session.started"}\n',
        encoding="utf-8",
    )

    found = scan_archive(root, (HARNESS,))

    rows = [(session.id, session.title) for session in found]
    assert rows == [
        ("mac/openclaw/agents/main/sessions/s1.jsonl", "Cron: umbrella"),
        ("mac/openclaw/agents/main/sessions/s2.jsonl", "main"),
        ("mac/openclaw/agents/sable/sessions/s3.jsonl", "sable"),
    ]
    assert all(session.agent == "openclaw" for session in found)
    assert found[0].preview == "check the weather"


def test_find_hides_machine_initiated_sessions(tmp_path: Path) -> None:
    """Sessions that OpenClaw started by itself are not listed."""
    root = tmp_path / "archive"
    sessions = root / "mac/openclaw/agents/main/sessions"
    write_lines(sessions / "chat.jsonl", session_lines("s1", "real conversation"))
    write_lines(
        sessions / "beat.jsonl",
        session_lines("s2", "[OpenClaw heartbeat poll] Read HEARTBEAT.md"),
    )
    write_lines(
        sessions / "cron.jsonl",
        session_lines("s3", "[cron:2419be77-a364] Run the umbrella check."),
    )
    write_lines(
        sessions / "supervisor.jsonl",
        session_lines("s4", "[SUPERVISOR:ATTENTION] Process every item."),
    )
    write_lines(
        sessions / "control.jsonl",
        session_lines("s5", "Control-plane task id: sable-supervisor-x"),
    )

    found = scan_archive(root, (HARNESS,))

    assert [session.id for session in found] == [
        "mac/openclaw/agents/main/sessions/chat.jsonl"
    ]


def test_parse_handles_string_content(tmp_path: Path) -> None:
    """Message content given as a string becomes one text part."""
    session = tmp_path / "session.jsonl"
    write_lines(session, session_lines("s1", "plain string content"))

    parsed = HARNESS.parse(Session(path=session))

    assert parsed.agent == "openclaw"
    user = parsed.records[0]
    assert isinstance(user, UserRecord)
    assert user.parts == (TextPart(text="plain string content"),)


def test_parse_collapses_delivery_retry_duplicates(tmp_path: Path) -> None:
    """A user message repeated by a delivery retry is shown once."""
    session = tmp_path / "session.jsonl"
    header = session_lines("s1", "unused")[0]
    message = {
        "type": "message",
        "id": "a",
        "parentId": None,
        "timestamp": "t1",
        "message": {"role": "user", "content": "hello", "idempotencyKey": "k1"},
    }
    duplicate = dict(message, id="b", parentId="a", timestamp="t2")
    reply = {
        "type": "message",
        "id": "c",
        "parentId": "b",
        "timestamp": "t3",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
    }
    write_lines(session, [header, message, duplicate, reply])

    parsed = HARNESS.parse(Session(path=session))

    assert [record.header.id for record in parsed.records] == ["a", "c"]
    assert parsed.records[1].header.parent_id == "a"


def test_unreadable_agent_is_reported_and_the_other_agents_are_archived(
    tmp_path: Path, machine: str, write: Callable[..., None]
) -> None:
    """One agent directory without permission does not hide the healthy agents."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    agents = tmp_path / ".openclaw/agents"
    write(agents / "bad/sessions/session.jsonl")
    write(agents / "good/sessions/session.jsonl")
    os.chmod(agents / "bad", 0o000)

    try:
        report = archive(
            tmp_path / "archive", machine, (HARNESS,), host=Host(home=tmp_path)
        )
    finally:
        os.chmod(agents / "bad", 0o700)

    assert report.num_copied == {"openclaw": 1}
    assert [failure.path for failure in report.failures] == [agents / "bad/sessions"]


def test_linked_agents_directory_is_followed_and_linked_agents_are_skipped(
    tmp_path: Path, write: Callable[..., None]
) -> None:
    """The agents directory may be a link, and a linked agent is not a source."""
    write(tmp_path / "moved/main/sessions/session.jsonl")
    (tmp_path / ".openclaw").mkdir()
    (tmp_path / ".openclaw/agents").symlink_to(tmp_path / "moved")
    (tmp_path / "moved/alias").symlink_to(tmp_path / "moved/main")

    sources = HARNESS.sources(Host(home=tmp_path))

    assert [source.target for source in sources] == [Path("agents/main/sessions")]


def test_parse_populates_title_from_sessions_index_or_agent_name(
    tmp_path: Path,
) -> None:
    """``parse()`` fills ``Transcript.title`` from ``sessions.json`` or agent name."""
    sessions_dir = tmp_path / "mac/openclaw/agents/coder/sessions"
    labeled = sessions_dir / "labeled.jsonl"
    fallback = sessions_dir / "fallback.jsonl"
    write_lines(labeled, [{"type": "session", "id": "s-labeled"}])
    write_lines(fallback, [{"type": "session", "id": "s-fallback"}])
    (sessions_dir / "sessions.json").write_text(
        json.dumps({"k": {"sessionId": "s-labeled", "label": "Nightly build"}}),
        encoding="utf-8",
    )

    assert HARNESS.parse(Session(path=labeled)).title == "Nightly build"
    assert HARNESS.parse(Session(path=fallback)).title == "coder"
