"""Tests for :mod:`sessiontrove.search_engine` and :mod:`sessiontrove.cmd_search`."""

from __future__ import annotations

import json
import os
import shlex
from compression import zstd
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.cli import main
from sessiontrove.cmd_list import run_list
from sessiontrove.cmd_search import run_search
from sessiontrove.cmd_stats import run_stats
from sessiontrove.commands import parse_command
from sessiontrove.search_engine import parse_search_query
from sessiontrove.text_format import format_optional_timestamp


def _write_pi(
    archive: Path,
    filename: str,
    *,
    session_id: str,
    started: str,
    cwd: str,
    records: list[dict[str, Any]],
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
    lines.extend(json.dumps(record) for record in records)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _msg(
    rec_id: str, parent: str | None, role: str, content: list[dict[str, Any]], **extra
) -> dict[str, Any]:
    return {
        "type": "message",
        "id": rec_id,
        "parentId": parent,
        "timestamp": "2026-12-18T10:00:00Z",
        "message": {"role": role, "content": content, **extra},
    }


def test_parse_search_query_words_and_quoted_phrases() -> None:
    """Quoted phrases stay intact while loose words split case-insensitively."""
    assert parse_search_query('Retry "Rate Limit" retry') == ("retry", "rate limit")
    assert parse_search_query("don't fail") == ("don't", "fail")

    with pytest.raises(ValueError, match="must not be empty"):
        parse_search_query('  ""  ')


def test_search_matches_words_in_any_order_and_respects_tools_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default search covers messages; ``--tools`` adds tool calls and tool outputs."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-1111aaaa",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "check backoff"}]),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "text", "text": "The limit rate handler retries cleanly."},
                    {
                        "type": "toolCall",
                        "name": "bash",
                        "arguments": {"cmd": "pytest -k unicorn_token"},
                    },
                ],
            ),
            _msg(
                "m3",
                "m2",
                "toolResult",
                [{"type": "text", "text": "stdout: secret_tool_marker"}],
                toolName="bash",
            ),
            _msg("m4", "m3", "user", [{"type": "text", "text": "rate limit phrase"}]),
        ],
    )

    # Words in any order match turn 1 ("limit rate") and turn 2 ("rate limit").
    assert (
        run_search(
            explicit_archive=archive,
            text="rate limit",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [(m["id"], m["turn"]) for m in payload["matches"]] == [
        ("1111aaaa", 1),
        ("1111aaaa", 2),
    ]

    # Quoted phrase only matches turn 2.
    assert (
        run_search(
            explicit_archive=archive,
            text='"rate limit"',
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    phrase_payload = json.loads(capsys.readouterr().out)
    assert [(m["id"], m["turn"]) for m in phrase_payload["matches"]] == [
        ("1111aaaa", 2)
    ]

    # Tool output does not match without --tools, and matches with --tools.
    assert (
        run_search(
            explicit_archive=archive,
            text="secret_tool_marker",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=False,
        )
        == 0
    )
    no_match_out = capsys.readouterr().out
    assert "No matches" in no_match_out
    assert "--tools" in no_match_out
    assert "fewer words" not in no_match_out

    assert (
        run_search(
            explicit_archive=archive,
            text="secret_tool_marker",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=True,
            as_json=False,
        )
        == 0
    )
    tool_out = capsys.readouterr().out
    assert "1111aaaa  t1  pi" in tool_out
    assert "[tools]" in tool_out
    assert (
        f"Next: sessiontrove show 1111aaaa --turns 1 --tools "
        f"--match secret_tool_marker --archive {archive}" in tool_out
    )


def test_search_no_match_only_prints_applicable_suggestions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No-match guidance names only the hints that apply to the actual query."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-2222bbbb",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "hello world"}])],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="alpha beta",
            agents=("pi",),
            project=None,
            since=None,
            limit=20,
            include_tools=True,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "try fewer words" in out
    assert "--agent" in out
    assert "--tools" not in out


def test_search_parallel_pool_path_returns_newest_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Searching >= 16 sessions runs the process pool and preserves newest-first."""
    archive = tmp_path / "arc"
    for index in range(18):
        _write_pi(
            archive,
            f"s{index:02d}.jsonl",
            session_id=f"sess-000000{index:02d}",
            started=f"2026-12-{index + 1:02d}T10:00:00Z",
            cwd="/work/repo",
            records=[
                _msg(
                    "m1",
                    None,
                    "user",
                    [{"type": "text", "text": f"parallel needle {index}"}],
                )
            ],
        )

    assert (
        run_search(
            explicit_archive=archive,
            text="parallel needle",
            agents=(),
            project=None,
            since=None,
            limit=5,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_sessions"] == 18
    assert payload["matched_sessions"] == 18
    assert payload["total"] == 18
    assert payload["shown"] == 5
    assert [m["id"] for m in payload["matches"]] == [
        "00000017",
        "00000016",
        "00000015",
        "00000014",
        "00000013",
    ]


def test_search_from_filters_by_message_author_and_outputs_author_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``search --from`` matches only the requested author and emits author/sender."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "mixed.jsonl",
        session_id="sess-3333cccc",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "deploy token check"}]),
            _msg(
                "m2",
                "m1",
                "user",
                [
                    {
                        "type": "text",
                        "text": (
                            "<task-notification>deploy token done</task-notification>"
                        ),
                    }
                ],
            ),
            _msg(
                "m3",
                "m2",
                "user",
                [{"type": "text", "text": "[from claude] deploy token verified"}],
            ),
        ],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="deploy token",
            agents=(),
            project=None,
            since=None,
            from_author="claude",
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [(m["turn"], m["author"], m["sender"]) for m in payload["matches"]] == [
        (2, "agent", "claude")
    ]

    assert (
        run_search(
            explicit_archive=archive,
            text="deploy token",
            agents=(),
            project=None,
            since=None,
            from_author="system",
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    sys_payload = json.loads(capsys.readouterr().out)
    assert [(m["turn"], m["author"], m["sender"]) for m in sys_payload["matches"]] == [
        (1, "system", None)
    ]


def test_search_reasoning_labels_source_and_suggests_show_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``search --reasoning`` finds thinking blocks and points to ``show --match``."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "reason.jsonl",
        session_id="sess-4444dddd",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "why did exfat fail"}]),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "macOS exFAT returns ENOTSUP"},
                    {"type": "text", "text": "Fixed on macOS."},
                ],
            ),
        ],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="ENOTSUP",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            include_reasoning=False,
            as_json=False,
        )
        == 0
    )
    miss_out = capsys.readouterr().out
    assert "No matches" in miss_out
    assert "--reasoning" in miss_out

    assert (
        run_search(
            explicit_archive=archive,
            text="ENOTSUP",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            include_reasoning=True,
            as_json=False,
        )
        == 0
    )
    hit_out = capsys.readouterr().out
    assert "[reasoning]" in hit_out
    assert (
        f"Next: sessiontrove show 4444dddd --turns 1 --reasoning "
        f"--match ENOTSUP --archive {archive}" in hit_out
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="ENOTSUP",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            include_reasoning=True,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["reasoning"] is True
    assert payload["matches"][0]["source"] == "reasoning"


def test_search_omitted_text_matches_every_filtered_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Omitting ``TEXT`` works when a filter is set, and fails without filters."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "mixed.jsonl",
        session_id="sess-5555eeee",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "human opening"}]),
            _msg("m2", "m1", "user", [{"type": "text", "text": "[from helper] go"}]),
            _msg("m3", "m2", "user", [{"type": "text", "text": "[from claude] ok"}]),
        ],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text=None,
            agents=(),
            project=None,
            since=None,
            from_author=None,
            limit=20,
            include_tools=False,
            as_json=False,
        )
        == 2
    )
    assert "search text is required" in capsys.readouterr().err

    assert (
        run_search(
            explicit_archive=archive,
            text=None,
            agents=(),
            project=None,
            since=None,
            from_author="agents",
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] is None
    assert [(m["turn"], m["sender"]) for m in payload["matches"]] == [
        (2, "helper"),
        (3, "claude"),
    ]
    assert "--match" not in (payload["next"] or "")
    assert "--from agents" in (payload["next"] or "")


def test_search_prefers_whole_words_and_falls_back_to_word_prefixes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whole-word hits exclude prefixes; fallback matches word starts only."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "words.jsonl",
        session_id="sess-6666ffff",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "open hosting panel"}]),
            _msg("m2", "m1", "user", [{"type": "text", "text": "check remote host"}]),
            _msg("m3", "m2", "user", [{"type": "text", "text": "deployed service"}]),
            _msg("m4", "m3", "user", [{"type": "text", "text": "trust frustrated"}]),
        ],
    )

    # "host" has a whole-word hit in turn 2, so turn 1 ("hosting") is skipped.
    assert (
        run_search(
            explicit_archive=archive,
            text="host",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    whole_payload = json.loads(capsys.readouterr().out)
    assert whole_payload["match_mode"] == "whole_word"
    assert [m["turn"] for m in whole_payload["matches"]] == [2]

    # "deploy" has no whole-word hit, so search falls back to "deployed" and says so.
    assert (
        run_search(
            explicit_archive=archive,
            text="deploy",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=False,
        )
        == 0
    )
    fallback_out = capsys.readouterr().out
    assert (
        "No whole-word matches for 'deploy'; "
        "showing matches at the start of longer words." in fallback_out
    )
    assert "6666ffff  t3" in fallback_out

    assert (
        run_search(
            explicit_archive=archive,
            text="deploy",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    fallback_payload = json.loads(capsys.readouterr().out)
    assert fallback_payload["match_mode"] == "prefix"
    assert [m["turn"] for m in fallback_payload["matches"]] == [3]

    # "rust" must not match "trust" or "frustrated" even in fallback mode.
    assert (
        run_search(
            explicit_archive=archive,
            text="rust",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    rust_payload = json.loads(capsys.readouterr().out)
    assert rust_payload["total"] == 0
    assert rust_payload["matches"] == []


def test_search_caps_hits_per_session_and_counts_printed_hits_toward_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each session prints its 3 newest hits in turn order plus an overflow command."""
    archive = tmp_path / "arc"
    busy_records = [
        _msg(
            f"m{i}",
            f"m{i - 1}" if i > 1 else None,
            "user",
            [{"type": "text", "text": f"backward walk {i}"}],
        )
        for i in range(1, 16)
    ]
    _write_pi(
        archive,
        "newer.jsonl",
        session_id="sess-aaaa1111",
        started="2026-12-20T10:00:00Z",
        cwd="/work/repo",
        records=busy_records,
    )
    os.utime(
        archive / "laptop/pi/sessions/proj/newer.jsonl",
        (1_797_760_800.0, 1_797_760_800.0),
    )
    _write_pi(
        archive,
        "older.jsonl",
        session_id="sess-bbbb2222",
        started="2026-12-10T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("o1", None, "user", [{"type": "text", "text": "backward older 1"}]),
            _msg("o2", "o1", "user", [{"type": "text", "text": "backward older 2"}]),
            _msg("o3", "o2", "user", [{"type": "text", "text": "backward older 3"}]),
        ],
    )
    os.utime(
        archive / "laptop/pi/sessions/proj/older.jsonl",
        (1_796_896_800.0, 1_796_896_800.0),
    )

    # With limit=5, newer takes its newest 3 (13-15, +12 more) and older takes 2 (2-3).
    assert (
        run_search(
            explicit_archive=archive,
            text="backward",
            agents=(),
            project=None,
            since=None,
            limit=5,
            include_tools=False,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.index("aaaa1111  t13") < out.index("aaaa1111  t14")
    assert out.index("aaaa1111  t14") < out.index("aaaa1111  t15")
    assert any(
        line.startswith(
            "+12 more in this session: turns 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12; "
            f"sessiontrove show aaaa1111 --turns 1-12 --match backward "
            f"--archive {archive}"
        )
        for line in out.splitlines()
    )
    assert any(
        line.startswith(
            "+1 more in this session: turn 1; "
            f"sessiontrove show bbbb2222 --turns 1 --match backward "
            f"--archive {archive}"
        )
        for line in out.splitlines()
    )
    assert "Showing 5 of 18 matches" in out
    assert out.index("aaaa1111") < out.index("bbbb2222")

    # Even with limit=0, one session is still capped at its 3 newest printed hits.
    assert (
        run_search(
            explicit_archive=archive,
            text="backward",
            agents=(),
            project=None,
            since=None,
            limit=0,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 18
    assert payload["shown"] == 6
    assert [(m["id"], m["turn"]) for m in payload["matches"]] == [
        ("aaaa1111", 13),
        ("aaaa1111", 14),
        ("aaaa1111", 15),
        ("bbbb2222", 1),
        ("bbbb2222", 2),
        ("bbbb2222", 3),
    ]
    assert payload["matches"][2]["more_in_session"] == 12
    assert payload["matches"][2]["more_turns"] == list(range(1, 13))
    assert "--turns 1-12" in payload["matches"][2]["more_command"]


def test_search_hidden_turns_cap_at_twelve_numbers_with_remainder_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """More than 12 hidden turns list 12 numbers plus the remainder count."""
    archive = tmp_path / "arc"
    records = [
        _msg(
            f"m{i}",
            f"m{i - 1}" if i > 1 else None,
            "user",
            [{"type": "text", "text": f"overflow marker {i}"}],
        )
        for i in range(1, 19)
    ]
    _write_pi(
        archive,
        "many.jsonl",
        session_id="sess-cccc3333",
        started="2026-12-20T10:00:00Z",
        cwd="/work/repo",
        records=records,
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="overflow",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "+15 more in this session: "
        "turns 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, +3 more; "
        f"sessiontrove show cccc3333 --turns 1-15 --match overflow --archive {archive}"
        in out
    )


def test_search_prints_message_date_not_session_date_and_omits_when_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Search hits show the message's local date (not session updated) or omit it."""
    archive = tmp_path / "arc"
    dated = _msg(
        "m1", None, "user", [{"type": "text", "text": "backward calibration note"}]
    )
    dated["timestamp"] = "2026-07-20T12:30:00Z"
    undated = {
        "type": "message",
        "id": "m2",
        "parentId": "m1",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": "backward undated note"}],
        },
    }
    _write_pi(
        archive,
        "multi.jsonl",
        session_id="sess-8888bbbb",
        started="2026-07-10T10:00:00Z",
        cwd="/work/repo",
        records=[dated, undated],
    )
    # Set file mtime to a much later date (2026-08-12) so session date differs.
    os.utime(
        archive / "laptop/pi/sessions/proj/multi.jsonl",
        (1_786_536_000.0, 1_786_536_000.0),
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="backward",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    expected_stamp = format_optional_timestamp("2026-07-20T12:30:00Z")
    assert expected_stamp is not None
    assert f"8888bbbb  t1  pi  {expected_stamp}  user  /work/repo" in out
    assert "8888bbbb  t2  pi  user  /work/repo" in out
    assert "2026-08-12" not in out
    assert out.count("times in ") == 1


def test_search_project_prints_exact_folder_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exact-folder ``--project`` prints one line naming excluded sibling folders."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "main.jsonl",
        session_id="sess-aaaa1111",
        started="2026-12-18T10:00:00Z",
        cwd="/work/acme",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "check sensor"}])],
    )
    _write_pi(
        archive,
        "sibling.jsonl",
        session_id="sess-bbbb2222",
        started="2026-12-19T10:00:00Z",
        cwd="/work/acme-video",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "check sensor"}])],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="sensor",
            agents=(),
            project="acme",
            since=None,
            limit=20,
            include_tools=False,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "aaaa1111" in out
    assert "bbbb2222" not in out
    assert "Matched folder 'acme' only" in out
    assert "acme-video" in out
    assert "--project '*acme*'" in out


def test_search_no_match_in_messages_reports_tool_and_reasoning_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zero-match search reports tool output and reasoning counts in one scan."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-1111aaaa",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "deploy site"}]),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "checked proxy config"},
                    {"type": "text", "text": "Deployed to EdgeHost."},
                ],
            ),
            _msg(
                "m3",
                "m2",
                "toolResult",
                [{"type": "text", "text": "docs mention StaticHost headers"}],
                toolName="bash",
            ),
        ],
    )

    # StaticHost appears in 1 tool output and 0 reasoning, so Next adds --tools.
    assert (
        run_search(
            explicit_archive=archive,
            text="StaticHost",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            include_reasoning=False,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "1 in tool output, 0 in reasoning." in out
    assert f"Next: sessiontrove search StaticHost --tools --archive {archive}" in out

    # Nonexistent term reports 0 in tool output and 0 in reasoning with no hint.
    assert (
        run_search(
            explicit_archive=archive,
            text="never_happened_xyz",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            include_reasoning=False,
            as_json=False,
        )
        == 0
    )
    absent_out = capsys.readouterr().out
    assert "0 in tool output, 0 in reasoning." in absent_out
    assert "--tools" not in absent_out
    assert "--reasoning" not in absent_out
    assert "Next:" not in absent_out

    # JSON includes other_scopes counts.
    assert (
        run_search(
            explicit_archive=archive,
            text="StaticHost",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            include_reasoning=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["other_scopes"] == {"tools": 1, "reasoning": 0}


def test_search_next_preserves_filters_and_prefers_whole_word_hit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No-match Next keeps filters; match Next targets the first whole-word hit."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-1111aaaa",
        started="2026-12-18T10:00:00Z",
        cwd="/work/site",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "open localhost:3000"}]),
            _msg("m2", "m1", "user", [{"type": "text", "text": "remote host ready"}]),
            _msg(
                "m3",
                "m2",
                "toolResult",
                [{"type": "text", "text": "StaticHost headers"}],
                toolName="bash",
            ),
        ],
    )

    # Zero-match in messages with 1 in tool output preserves --agent and --project.
    assert (
        run_search(
            explicit_archive=archive,
            text="StaticHost",
            agents=("pi",),
            project="site",
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    miss_payload = json.loads(capsys.readouterr().out)
    assert (
        miss_payload["next"]
        == f"sessiontrove search StaticHost --agent pi --project site "
        f"--tools --archive {archive}"
    )

    # Search for "host" skips turn 1 ("localhost") and points Next to turn 2 ("host").
    assert (
        run_search(
            explicit_archive=archive,
            text="host",
            agents=("pi",),
            project="site",
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    hit_payload = json.loads(capsys.readouterr().out)
    assert "--turns 2" in (hit_payload["next"] or "")


def test_search_cli_accepts_multiple_unquoted_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``search DDS import`` without quotes joins words into one all-words query."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-7777cccc",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "only DDS here"}]),
            _msg(
                "m2",
                "m1",
                "user",
                [{"type": "text", "text": "future import breaks DDS layout"}],
            ),
        ],
    )

    assert main(["search", "DDS", "import", "--archive", str(archive), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "DDS import"
    assert [(m["id"], m["turn"]) for m in payload["matches"]] == [("7777cccc", 2)]

    assert (
        main(
            [
                "search",
                "--from",
                "user",
                "DDS",
                "import",
                "--archive",
                str(archive),
                "--json",
            ]
        )
        == 0
    )
    filtered_payload = json.loads(capsys.readouterr().out)
    assert [(m["id"], m["turn"]) for m in filtered_payload["matches"]] == [
        ("7777cccc", 2)
    ]


def _write_pi_fork(
    archive: Path,
    filename: str,
    *,
    session_id: str,
    started: str,
    cwd: str,
    parent_session: str,
    records: list[dict[str, Any]],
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
                "parentSession": parent_session,
            }
        )
    ]
    lines.extend(json.dumps(record) for record in records)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_search_deduplicates_shared_hits_for_forked_pi_sessions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Shared hits across forked Pi sessions print once for the original session."""
    archive = tmp_path / "arc"
    orig_file = "2026-12-10T10-00-00Z_orig-1111aaaa.jsonl"
    fork_file = "2026-12-15T10-00-00Z_fork-2222bbbb.jsonl"
    grand_file = "2026-12-20T10-00-00Z_grand-3333cccc.jsonl"

    shared_1 = _msg(
        "rec-shared-1", None, "user", [{"type": "text", "text": "picker shared start"}]
    )
    orig_only = _msg(
        "rec-orig-2",
        "rec-shared-1",
        "user",
        [{"type": "text", "text": "picker orig branch"}],
    )
    fork_shared = _msg(
        "rec-fork-2",
        "rec-shared-1",
        "user",
        [{"type": "text", "text": "picker fork branch"}],
    )
    grand_only = _msg(
        "rec-grand-3",
        "rec-fork-2",
        "user",
        [{"type": "text", "text": "picker grand branch"}],
    )

    _write_pi(
        archive,
        orig_file,
        session_id="orig-1111aaaa",
        started="2026-12-10T10:00:00Z",
        cwd="/work/configs",
        records=[shared_1, orig_only],
    )
    os.utime(
        archive / "laptop/pi/sessions/proj" / orig_file,
        (1_796_896_800.0, 1_796_896_800.0),
    )
    _write_pi_fork(
        archive,
        fork_file,
        session_id="fork-2222bbbb",
        started="2026-12-15T10:00:00Z",
        cwd="/work/configs",
        parent_session=f"/Users/u/.pi/agent/sessions/proj/{orig_file}",
        records=[shared_1, fork_shared],
    )
    os.utime(
        archive / "laptop/pi/sessions/proj" / fork_file,
        (1_797_328_800.0, 1_797_328_800.0),
    )
    _write_pi_fork(
        archive,
        grand_file,
        session_id="grand-3333cccc",
        started="2026-12-20T10:00:00Z",
        cwd="/work/configs",
        parent_session=f"/Users/u/.pi/agent/sessions/proj/{fork_file}",
        records=[shared_1, fork_shared, grand_only],
    )
    os.utime(
        archive / "laptop/pi/sessions/proj" / grand_file,
        (1_797_760_800.0, 1_797_760_800.0),
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="picker",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [(m["id"], m["turn"], m["snippet"]) for m in payload["matches"]] == [
        ("3333cccc", 3, "picker grand branch"),
        ("2222bbbb", 2, "picker fork branch"),
        ("1111aaaa", 1, "picker shared start"),
        ("1111aaaa", 2, "picker orig branch"),
    ]

    # When --since excludes the original and middle fork, the remaining fork keeps it.
    assert (
        run_search(
            explicit_archive=archive,
            text="picker",
            agents=(),
            project=None,
            since="2026-12-18",
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    since_payload = json.loads(capsys.readouterr().out)
    assert [(m["id"], m["turn"]) for m in since_payload["matches"]] == [
        ("3333cccc", 1),
        ("3333cccc", 2),
        ("3333cccc", 3),
    ]


@pytest.mark.parametrize("num_healthy", [1, 19])
def test_search_skips_damaged_session_and_reports_skipped_count(
    num_healthy: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unreadable session skips only itself, in-process and in workers."""
    archive = tmp_path / "arc"
    for index in range(num_healthy):
        _write_pi(
            archive,
            f"good-{index:02d}.jsonl",
            session_id=f"good-000000{index:02d}",
            started="2026-12-18T10:00:00Z",
            cwd="/work/repo",
            records=[
                _msg("m1", None, "user", [{"type": "text", "text": "healthy needle"}])
            ],
        )
    lines = [
        {
            "type": "session_meta",
            "timestamp": "2026-12-18T10:00:00Z",
            "payload": {"id": "bad-99999999", "cwd": "/work/repo"},
        },
        *(
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": f"message {number}"},
            }
            for number in range(5_000)
        ),
    ]
    damaged = archive / "mac/codex/sessions/bad.jsonl.zst"
    damaged.parent.mkdir(parents=True)
    text = "".join(json.dumps(line) + "\n" for line in lines)
    damaged.write_bytes(zstd.compress(text.encode())[:-2])

    assert (
        run_search(
            explicit_archive=archive,
            text="needle",
            agents=(),
            project=None,
            since=None,
            limit=30,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["skipped"] == 1
    assert payload["total"] == num_healthy
    assert "skipped 1 damaged or unreadable session" in captured.err


def test_all_suggestions_sanitize_controls_and_parse_with_dash_and_quotes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Suggestions never leak escapes and always round-trip through the CLI parser."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "dash.jsonl",
        session_id="-dash1234",
        started="2026-12-18T10:00:00Z",
        cwd="/work/-o'brien",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "pass --tools now"}]),
            _msg("m2", "m1", "user", [{"type": "text", "text": "pass --tools 2"}]),
            _msg("m3", "m2", "user", [{"type": "text", "text": "pass --tools 3"}]),
            _msg("m4", "m3", "user", [{"type": "text", "text": "pass --tools 4"}]),
        ],
    )
    _write_pi(
        archive,
        "sibling.jsonl",
        session_id="sib-56789012",
        started="2026-12-18T09:00:00Z",
        cwd="/work/-o'brien-extra",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "other"}])],
    )
    _write_pi(
        archive,
        "esc.jsonl",
        session_id="esc-11112222",
        started="2026-12-18T08:00:00Z",
        cwd="/work/\x1b[2J\nbadproj",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "dirty cwd"}])],
    )

    # Search for literal flag "--tools" in a dash/quote folder with dash session id.
    assert (
        run_search(
            explicit_archive=archive,
            text="--tools",
            agents=(),
            project="-o'brien",
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    search_payload = json.loads(capsys.readouterr().out)
    assert search_payload["next"] is not None
    parse_command(shlex.split(search_payload["next"])[1:])
    more_cmd = search_payload["matches"][-1]["more_command"]
    parse_command(shlex.split(more_cmd)[1:])
    note = search_payload["project_note"]
    hint_flag = note.split("use ", 1)[1].split(" to include", 1)[0]
    parse_command(["list", *shlex.split(hint_flag)])

    # List emits a parseable show command for dash-prefixed id and strips escapes.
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
    list_out = capsys.readouterr().out
    assert "\x1b" not in list_out
    next_line = [line for line in list_out.splitlines() if line.startswith("Next:")][0]
    parse_command(shlex.split(next_line.removeprefix("Next: "))[1:])

    # Stats over a project path with terminal controls omits the unsafe Next command.
    assert (
        run_stats(
            explicit_archive=archive,
            by="project",
            agents=(),
            project="badproj",
            since=None,
            limit=20,
            as_json=True,
        )
        == 0
    )
    stats_payload = json.loads(capsys.readouterr().out)
    assert stats_payload["next"] is None


def test_search_matches_ansi_cleaned_text_and_ignores_words_inside_escapes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Search matches ANSI-colored words and ignores words inside escape sequences."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "ansi.jsonl",
        session_id="sess-3579bdf1",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg(
                "m1",
                None,
                "user",
                [{"type": "text", "text": "colored \x1b[31mcolortoken\x1b[0m word"}],
            ),
            _msg(
                "m2",
                "m1",
                "user",
                [{"type": "text", "text": "\x1b]0;escapetoken\x07normal text"}],
            ),
        ],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text="colortoken",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    color_payload = json.loads(capsys.readouterr().out)
    assert [(m["id"], m["turn"]) for m in color_payload["matches"]] == [("3579bdf1", 1)]

    assert (
        run_search(
            explicit_archive=archive,
            text="escapetoken",
            agents=(),
            project=None,
            since=None,
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    esc_payload = json.loads(capsys.readouterr().out)
    assert esc_payload["total"] == 0


def test_search_author_only_with_missing_project_preserves_from_in_next(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing ``--project`` on author-only ``search`` keeps ``--from`` in Next."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-11112222",
        started="2026-12-18T10:00:00Z",
        cwd="/work/alpha",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "hello"}])],
    )

    assert (
        run_search(
            explicit_archive=archive,
            text=None,
            agents=(),
            project="missing-folder",
            since=None,
            from_author="user",
            limit=20,
            include_tools=False,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["next"] is not None
    assert "--from user" in payload["next"]
    parse_command(shlex.split(payload["next"])[1:])
