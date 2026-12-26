"""Tests for :mod:`sessiontrove.cmd_stats`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sessiontrove.cmd_stats import run_stats
from sessiontrove.harnesses.pi import Pi
from sessiontrove.records import Session, Transcript


def _write_pi(
    archive: Path,
    filename: str,
    *,
    session_id: str,
    started: str,
    cwd: str,
    messages: list[tuple[str, str]],
    mtime: float | None = None,
) -> None:
    path = archive / "laptop/pi/sessions/proj" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": session_id,
                "timestamp": started,
                "cwd": cwd,
            }
        )
    ]
    parent: str | None = None
    for index, (role, text) in enumerate(messages, start=1):
        rec_id = f"m{index}"
        lines.append(
            json.dumps(
                {
                    "type": "message",
                    "id": rec_id,
                    "parentId": parent,
                    "timestamp": started,
                    "message": {
                        "role": role,
                        "content": [{"type": "text", "text": text}],
                    },
                }
            )
        )
        parent = rec_id
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def test_stats_groups_by_agent_project_and_sender(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``stats`` aggregates sessions, turns, messages, and dates per group."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-11111111",
        started="2026-12-10T10:00:00Z",
        cwd="/work/alpha",
        messages=[
            ("user", "human prompt"),
            ("assistant", "reply 1"),
            ("user", "[from helper] check fig 1"),
            ("assistant", "reply 2"),
            ("user", "[from helper] check fig 2"),
        ],
        mtime=1_796_896_800.0,
    )
    _write_pi(
        archive,
        "s2.jsonl",
        session_id="sess-22222222",
        started="2026-12-18T12:00:00Z",
        cwd="/work/beta",
        messages=[
            ("user", "[from claude] run tests"),
            ("assistant", "done"),
            ("user", "[from helper] final check"),
        ],
        mtime=1_797_595_200.0,
    )

    assert (
        run_stats(
            explicit_archive=archive,
            by="agent",
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    agent_payload = json.loads(capsys.readouterr().out)
    assert agent_payload["by"] == "agent"
    assert agent_payload["total_sessions"] == 2
    assert agent_payload["matched_sessions"] == 2
    assert agent_payload["total"] == 1
    assert agent_payload["shown"] == 1
    row = agent_payload["groups"][0]
    assert (row["key"], row["sessions"], row["turns"], row["messages"]) == (
        "pi",
        2,
        5,
        8,
    )
    assert row["first"].startswith("2026-12-10")
    assert row["last"].startswith("2026-12-18")

    # --by sender --from agents finds helper even inside user-started session s1.
    assert (
        run_stats(
            explicit_archive=archive,
            by="sender",
            agents=(),
            project=None,
            since=None,
            from_author="agents",
            limit=20,
            as_json=True,
        )
        == 0
    )
    sender_payload = json.loads(capsys.readouterr().out)
    assert [
        (g["key"], g["author"], g["sender"], g["sessions"], g["turns"], g["messages"])
        for g in sender_payload["groups"]
    ] == [
        ("agent (helper)", "agent", "helper", 2, 3, 3),
        ("agent (claude)", "agent", "claude", 1, 1, 1),
    ]
    assert (
        f"sessiontrove search --from helper --archive {archive}"
        == (sender_payload["next"])
    )

    # --by project prints aligned text table.
    assert (
        run_stats(
            explicit_archive=archive,
            by="project",
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=False,
        )
        == 0
    )
    text_out = capsys.readouterr().out
    assert "/work/alpha" in text_out
    assert "/work/beta" in text_out
    assert "Showing 2 of 2 groups (2 sessions" in text_out


def test_stats_respects_limit_and_reports_outside_filters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``stats`` honors ``--limit`` and explains zero-match filter results."""
    archive = tmp_path / "arc"
    for index in range(3):
        _write_pi(
            archive,
            f"p{index}.jsonl",
            session_id=f"sess-0000000{index}",
            started="2025-05-26T09:52:00Z",
            cwd=f"/work/proj-{index}",
            messages=[("user", f"hello {index}")],
            mtime=1_748_253_120.0,
        )

    assert (
        run_stats(
            explicit_archive=archive,
            by="project",
            agents=(),
            project=None,
            since=None,
            limit=2,
            as_json=True,
        )
        == 0
    )
    limited = json.loads(capsys.readouterr().out)
    assert limited["total"] == 3
    assert limited["shown"] == 2

    assert (
        run_stats(
            explicit_archive=archive,
            by="agent",
            agents=("pi",),
            project=None,
            since="14d",
            limit=20,
            as_json=False,
        )
        == 0
    )
    zero_out = capsys.readouterr().out
    assert "3 pi sessions exist, last used 2025-05-26." in zero_out
    assert f"Next: sessiontrove stats --by agent --agent pi --archive {archive}" in (
        zero_out
    )


def test_stats_next_command_preserves_active_filters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``stats`` keeps active filters in the suggested Next command."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-11111111",
        started="2026-12-18T10:00:00Z",
        cwd="/work/alpha",
        messages=[("user", "[from helper] check"), ("assistant", "ok")],
    )

    assert (
        run_stats(
            explicit_archive=archive,
            by="project",
            agents=("pi",),
            project=None,
            since="2026-01-01",
            limit=20,
            as_json=True,
        )
        == 0
    )
    proj_payload = json.loads(capsys.readouterr().out)
    assert (
        proj_payload["next"] == f"sessiontrove list --agent pi --project /work/alpha "
        f"--since 2026-01-01 --archive {archive}"
    )

    assert (
        run_stats(
            explicit_archive=archive,
            by="sender",
            agents=("pi",),
            project="alpha",
            since="2026-01-01",
            from_author="agents",
            limit=20,
            as_json=True,
        )
        == 0
    )
    sender_payload = json.loads(capsys.readouterr().out)
    assert (
        sender_payload["next"] == f"sessiontrove search --agent pi --project alpha "
        f"--since 2026-01-01 --from helper --archive {archive}"
    )


def test_stats_skips_damaged_sessions_and_handles_numeric_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``stats`` reports skipped damaged sessions and survives numeric timestamps."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "good.jsonl",
        session_id="sess-1111aaaa",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        messages=[("user", "hello")],
    )
    bad_path = archive / "laptop/pi/sessions/proj/bad.jsonl"
    bad_path.write_text(
        json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": "sess-2222bbbb",
                "timestamp": "2026-12-18T10:00:00Z",
                "cwd": "/work/repo",
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "message",
                "id": "m1",
                "timestamp": 12345,
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "ok"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert (
        run_stats(
            explicit_archive=archive,
            by="sender",
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["skipped"] == 0
    assert ok_payload["groups"][0]["messages"] == 2

    orig_parse = Pi.parse

    def broken_parse(self: Pi, session: Session) -> Transcript:
        if session.path == bad_path:
            raise RuntimeError("corrupt")
        return orig_parse(self, session)

    monkeypatch.setattr(Pi, "parse", broken_parse)
    assert (
        run_stats(
            explicit_archive=archive,
            by="agent",
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["skipped"] == 1
    assert payload["groups"][0]["sessions"] == 1
    assert "skipped 1 damaged or unreadable session" in captured.err


def test_stats_separates_human_from_agent_named_user_and_ignores_tool_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``[from user]`` stays distinct from human ``user``; non-text records excluded."""
    archive = tmp_path / "arc"
    path = archive / "laptop/pi/sessions/proj/mixed.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session",
                        "version": 3,
                        "id": "sess-aaaa1111",
                        "timestamp": "2026-12-18T10:00:00Z",
                        "cwd": "/work/alpha",
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m1",
                        "parentId": None,
                        "timestamp": "2026-12-18T10:00:00Z",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "human prompt"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m2",
                        "parentId": "m1",
                        "timestamp": "2026-12-18T10:01:00Z",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "thinking", "thinking": "plan"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m3",
                        "parentId": "m2",
                        "timestamp": "2026-12-18T10:01:05Z",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "toolCall", "name": "bash", "arguments": {}}
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m4",
                        "parentId": "m3",
                        "timestamp": "2026-12-18T10:01:10Z",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "final answer"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m5",
                        "parentId": "m4",
                        "timestamp": "2026-12-18T10:02:00Z",
                        "message": {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "[from user] relayed text"}
                            ],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Agent stats count only the 3 messages with text (2 user + 1 assistant text).
    assert (
        run_stats(
            explicit_archive=archive,
            by="agent",
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    agent_payload = json.loads(capsys.readouterr().out)
    assert agent_payload["groups"][0]["messages"] == 3

    # Sender stats keep human "user" and agent "[from user]" in separate rows.
    assert (
        run_stats(
            explicit_archive=archive,
            by="sender",
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    sender_payload = json.loads(capsys.readouterr().out)
    groups = [
        (g["key"], g["author"], g["sender"], g["messages"])
        for g in sender_payload["groups"]
    ]
    assert ("user", "user", None, 1) in groups
    assert ("agent (user)", "agent", "user", 1) in groups


def test_stats_from_peer_suggests_search_instead_of_starter_only_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``stats --by project --from peer`` suggests ``search``, not starter-only list."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "joined.jsonl",
        session_id="sess-bbbb2222",
        started="2026-12-18T10:00:00Z",
        cwd="/work/alpha",
        messages=[
            ("user", "human starts the session"),
            ("assistant", "ok"),
            ("user", "[from helper] peer joins later"),
        ],
    )

    assert (
        run_stats(
            explicit_archive=archive,
            by="project",
            agents=(),
            project=None,
            since=None,
            from_author="helper",
            limit=20,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    expected = (
        f"sessiontrove search --project /work/alpha --from helper --archive {archive}"
    )
    assert payload["next"] == expected
