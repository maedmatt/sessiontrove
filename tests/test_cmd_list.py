"""Tests for :mod:`sessiontrove.cmd_list`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sessiontrove.cmd_list import run_list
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


def test_list_orders_newest_first_counts_turns_and_prints_next(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``list`` prints newest first with turn counts, sanitized text, and next step."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "old.jsonl",
        session_id="aaaa-11111111",
        started="2026-12-10T10:00:00Z",
        cwd="/work/alpha",
        messages=[("user", "older prompt"), ("assistant", "older reply")],
    )
    os.utime(
        archive / "laptop/pi/sessions/proj/old.jsonl",
        (1_796_896_800.0, 1_796_896_800.0),
    )
    _write_pi(
        archive,
        "new.jsonl",
        session_id="bbbb-22222222",
        started="2026-12-18T14:30:00Z",
        cwd="/work/beta",
        messages=[
            ("user", "\x1b[31mfirst\x1b[0m turn"),
            ("assistant", "reply 1"),
            ("user", "second turn"),
        ],
    )
    os.utime(
        archive / "laptop/pi/sessions/proj/new.jsonl",
        (1_797_604_200.0, 1_797_604_200.0),
    )

    code = run_list(
        explicit_archive=archive,
        agents=(),
        project=None,
        since=None,
        limit=10,
        as_json=False,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert out.index("22222222") < out.index("11111111")
    assert "2t" in out
    assert "1t" in out
    assert "first turn" in out
    assert f"Next: sessiontrove show 22222222 --archive {archive}" in out


def test_list_json_output_and_limit_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``list --json`` emits structured rows with ``turns`` and ``next``."""
    archive = tmp_path / "arc"
    for index in range(3):
        _write_pi(
            archive,
            f"s{index}.jsonl",
            session_id=f"sess-0000000{index}",
            started=f"2026-12-1{index}T10:00:00Z",
            cwd="/work/proj",
            messages=[("user", f"msg {index}")],
        )

    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            limit=2,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_sessions"] == 3
    assert payload["matched_sessions"] == 3
    assert payload["total"] == 3
    assert payload["shown"] == 2
    assert [row["id"] for row in payload["sessions"]] == ["00000002", "00000001"]
    assert payload["sessions"][0]["turns"] == 1
    assert payload["next"] == f"sessiontrove show 00000002 --archive {archive}"

    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            limit=0,
            as_json=True,
        )
        == 0
    )
    all_payload = json.loads(capsys.readouterr().out)
    assert all_payload["shown"] == 3


def test_list_missing_archive_fails_and_names_archive_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing archive returns exit code 1 and tells the user to archive first."""
    code = run_list(
        explicit_archive=tmp_path / "missing",
        agents=(),
        project=None,
        since=None,
        limit=20,
        as_json=False,
    )
    assert code == 1
    assert "sessiontrove archive" in capsys.readouterr().err


def test_list_warns_on_stderr_when_archive_is_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stale machine directories emit a one-line refresh note on stderr."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-99999999",
        started="2026-12-10T10:00:00Z",
        cwd="/work/proj",
        messages=[("user", "hello")],
    )
    old_ts = 1_700_000_000.0
    os.utime(archive / "laptop", (old_ts, old_ts))

    code = run_list(
        explicit_archive=archive,
        agents=(),
        project=None,
        since=None,
        limit=20,
        as_json=True,
    )

    assert code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["shown"] == 1
    assert "sessiontrove archive" in captured.err


def test_list_from_filters_by_session_starter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``list --from`` filters sessions by user, agents, or a specific sender."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "user.jsonl",
        session_id="sess-11111111",
        started="2026-12-18T10:00:00Z",
        cwd="/work/proj",
        messages=[("user", "human prompt")],
    )
    _write_pi(
        archive,
        "agent.jsonl",
        session_id="sess-22222222",
        started="2026-12-18T11:00:00Z",
        cwd="/work/proj",
        messages=[("user", "[from claude] agent task")],
    )

    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            from_author="user",
            limit=20,
            as_json=True,
        )
        == 0
    )
    user_payload = json.loads(capsys.readouterr().out)
    assert [s["id"] for s in user_payload["sessions"]] == ["11111111"]
    assert user_payload["sessions"][0]["author"] == "user"

    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            from_author="claude",
            limit=20,
            as_json=True,
        )
        == 0
    )
    agent_payload = json.loads(capsys.readouterr().out)
    assert [s["id"] for s in agent_payload["sessions"]] == ["22222222"]
    assert agent_payload["sessions"][0]["author"] == "agent"
    assert agent_payload["sessions"][0]["sender"] == "claude"


def test_list_from_text_announces_starter_and_points_to_stats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``list --from`` opens with starter explanation and ``stats --by sender``."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "agent.jsonl",
        session_id="sess-22222222",
        started="2026-12-18T11:00:00Z",
        cwd="/work/proj",
        messages=[("user", "[from claude] agent task")],
    )

    assert (
        run_list(
            explicit_archive=archive,
            agents=("pi",),
            project="proj",
            since=None,
            from_author="agents",
            limit=20,
            as_json=False,
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Sessions started by agents")
    assert "stats --by sender --agent pi --project proj --from agents" in lines[0]


def test_list_zero_matches_reports_sessions_outside_since(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zero-match ``list`` reports what exists outside ``--since`` and relaxes Next."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "old.jsonl",
        session_id="sess-11111111",
        started="2025-05-26T09:52:00Z",
        cwd="/work/proj",
        messages=[("user", "old prompt")],
    )
    old_ts = 1_748_253_120.0
    os.utime(archive / "laptop/pi/sessions/proj/old.jsonl", (old_ts, old_ts))

    assert (
        run_list(
            explicit_archive=archive,
            agents=("pi",),
            project=None,
            since="14d",
            limit=20,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "1 pi session exists, last used 2025-05-26." in out
    assert f"Next: sessiontrove list --agent pi --archive {archive}" in out


def test_list_marks_forked_pi_sessions_in_text_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``list`` prints ``forked from ID`` and includes ``forked_from`` in JSON."""
    archive = tmp_path / "arc"
    parent_file = "2026-12-18T10-00-00Z_019f69a4-6fab-70ac-a91b-ca362073c0e8.jsonl"
    _write_pi(
        archive,
        parent_file,
        session_id="019f69a4-6fab-70ac-a91b-ca362073c0e8",
        started="2026-12-18T10:00:00Z",
        cwd="/work/dotfiles",
        messages=[("user", "original prompt")],
    )
    fork_path = (
        archive
        / "laptop/pi/sessions/proj"
        / "2026-12-18T11-00-00Z_019f69aa-0000-70ac-a91b-ca36cf767da1.jsonl"
    )
    fork_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session",
                        "version": 3,
                        "id": "019f69aa-0000-70ac-a91b-ca36cf767da1",
                        "timestamp": "2026-12-18T11:00:00Z",
                        "cwd": "/work/dotfiles",
                        "parentSession": f"/Users/u/.pi/agent/sessions/{parent_file}",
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
                            "content": [{"type": "text", "text": "original prompt"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "forked from 2073c0e8" in out

    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    by_id = {row["id"]: row for row in payload["sessions"]}
    assert by_id["cf767da1"]["forked_from"] == "2073c0e8"
    assert "forked_from" not in by_id["2073c0e8"]


def test_list_skips_unreadable_session_and_handles_overflow_date_and_surrogate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Damaged sessions are omitted with a skipped count; edge dates/surrogates work."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "good.jsonl",
        session_id="sess-1111aaaa",
        started="0001-01-01T00:00:00+01:00",
        cwd="/work/repo",
        messages=[("user", "ok \ud800 prompt")],
    )
    _write_pi(
        archive,
        "locked.jsonl",
        session_id="sess-2222bbbb",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        messages=[("user", "secret")],
    )
    locked_path = archive / "laptop/pi/sessions/proj/locked.jsonl"
    orig_parse = Pi.parse

    def broken_parse(self: Pi, session: Session) -> Transcript:
        if session.path == locked_path:
            raise RuntimeError("corrupt transcript")
        return orig_parse(self, session)

    monkeypatch.setattr(Pi, "parse", broken_parse)
    assert (
        run_list(
            explicit_archive=archive,
            agents=(),
            project=None,
            since=None,
            limit=10,
            as_json=True,
        )
        == 0
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert [row["id"] for row in payload["sessions"]] == ["1111aaaa"]
    assert payload["skipped"] == 1
    assert "skipped 1 damaged or unreadable session" in captured.err


def test_list_reads_through_symlink_archive_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A symlink passed as ``--archive`` works for reading commands."""
    real_archive = tmp_path / "real-arc"
    _write_pi(
        real_archive,
        "s1.jsonl",
        session_id="sess-7777eeee",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        messages=[("user", "hello via symlink")],
    )
    link_archive = tmp_path / "arc-link"
    link_archive.symlink_to(real_archive)

    assert (
        run_list(
            explicit_archive=link_archive,
            agents=(),
            project=None,
            since=None,
            limit=10,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in payload["sessions"]] == ["7777eeee"]
