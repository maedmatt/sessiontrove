"""Tests for :mod:`sessiontrove.turn_render` and :mod:`sessiontrove.cmd_show`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.cmd_show import run_show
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


def test_show_hides_reasoning_and_tools_by_default_and_names_images(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default ``show`` prints user/assistant text, names images, omits tools."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "s1.jsonl",
        session_id="sess-abcd1234",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg(
                "m1",
                None,
                "user",
                [
                    {"type": "text", "text": "\x1b[31mLook at this\x1b[0m"},
                    {
                        "type": "image",
                        "mimeType": "image/png",
                        "data": "BASE64_SECRET_BYTES",
                    },
                ],
            ),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "private chain of thought"},
                    {"type": "text", "text": "Here is the answer."},
                    {
                        "type": "toolCall",
                        "name": "read",
                        "arguments": {"path": "x" * 1500},
                    },
                ],
                model="test-model",
            ),
            _msg(
                "m3",
                "m2",
                "toolResult",
                [{"type": "text", "text": "y" * 1500}],
                toolName="read",
            ),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="abcd1234",
            turns_spec=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "Look at this" in out
    assert "[image: image/png]" in out
    assert "BASE64_SECRET_BYTES" not in out
    assert "private chain of thought" not in out
    assert "Here is the answer." in out
    assert "2 tool items omitted; pass --tools" in out

    # With --tools and --reasoning, tool text is truncated to 1000 chars unless --full.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="abcd1234",
            turns_spec=None,
            include_tools=True,
            include_reasoning=True,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    tools_out = capsys.readouterr().out
    assert "private chain of thought" in tools_out
    assert "[tool call: read]" in tools_out
    assert "[tool result: read]" in tools_out
    assert "pass --full" in tools_out
    assert "y" * 1500 not in tools_out

    # With --full, the full 1500-char tool output is printed.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="abcd1234",
            turns_spec=None,
            include_tools=True,
            include_reasoning=False,
            full=True,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    full_out = capsys.readouterr().out
    assert "y" * 1500 in full_out


def test_show_bounds_output_at_turn_boundary_with_continuation_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--max-chars`` stops cleanly at a turn boundary and prints ``Continue:``."""
    archive = tmp_path / "arc"
    records: list[dict[str, Any]] = []
    parent: str | None = None
    for turn in range(1, 6):
        uid = f"u{turn}"
        aid = f"a{turn}"
        records.append(
            _msg(
                uid,
                parent,
                "user",
                [{"type": "text", "text": f"turn {turn} " + "a" * 150}],
            )
        )
        records.append(
            _msg(
                aid,
                uid,
                "assistant",
                [{"type": "text", "text": f"reply {turn} " + "b" * 150}],
            )
        )
        parent = aid
    _write_pi(
        archive,
        "long.jsonl",
        session_id="sess-feedbeef",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=records,
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="feedbeef",
            turns_spec=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=2500,
            as_json=True,
        )
        == 0
    )
    raw = capsys.readouterr().out.strip()
    assert len(raw) <= 2500
    payload = json.loads(raw)
    assert payload["session"]["turns"] == 5
    assert payload["truncated"] is True
    shown_turns = [t["turn"] for t in payload["turns"]]
    assert shown_turns[0] == 1
    assert len(shown_turns) < 5
    next_turn = shown_turns[-1] + 1
    assert f"--turns {next_turn}-" in payload["next"]
    assert "--max-chars 2500" in payload["next"]


def test_show_ambiguous_id_lists_candidates_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ambiguous session IDs fail with exit code 1 and list candidates."""
    archive = tmp_path / "arc"
    for prefix in ("alpha", "beta"):
        _write_pi(
            archive,
            f"{prefix}.jsonl",
            session_id=f"{prefix}-shared99",
            started="2026-12-18T10:00:00Z",
            cwd="/work/repo",
            records=[_msg("m1", None, "user", [{"type": "text", "text": prefix}])],
        )

    code = run_show(
        explicit_archive=archive,
        session_query="shared99",
        turns_spec=None,
        include_tools=False,
        include_reasoning=False,
        full=False,
        max_chars=20000,
        as_json=False,
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "matches 2 sessions" in err
    assert "a-shared99" in err
    assert "Example: sessiontrove show" in err


def test_show_labels_authors_and_filters_with_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``show`` names every author in text/JSON and filters turns via ``--from``."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "mixed.jsonl",
        session_id="sess-4444dddd",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "human start"}]),
            _msg(
                "m2",
                "m1",
                "user",
                [
                    {
                        "type": "text",
                        "text": "<task-notification>bg done</task-notification>",
                    }
                ],
            ),
            _msg("m3", "m2", "assistant", [{"type": "text", "text": "human reply"}]),
            _msg(
                "m4",
                "m3",
                "user",
                [{"type": "text", "text": "[from claude] peer task"}],
            ),
            _msg("m5", "m4", "assistant", [{"type": "text", "text": "peer reply"}]),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="4444dddd",
            turns_spec=None,
            from_author=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    full_out = capsys.readouterr().out
    stamp = format_optional_timestamp("2026-12-18T10:00:00Z")
    assert stamp is not None
    assert f"user [{stamp}]:\n  human start" in full_out
    assert (
        f"system [{stamp}]:\n  <task-notification>bg done</task-notification>"
        in full_out
    )
    assert f"agent (claude) [{stamp}]:\n  [from claude] peer task" in full_out
    assert "times in " in full_out

    assert (
        run_show(
            explicit_archive=archive,
            session_query="4444dddd",
            turns_spec=None,
            from_author="user",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    user_payload = json.loads(capsys.readouterr().out)
    assert [t["turn"] for t in user_payload["turns"]] == [1]
    assert [m["author"] for m in user_payload["turns"][0]["messages"]] == ["user"]

    assert (
        run_show(
            explicit_archive=archive,
            session_query="4444dddd",
            turns_spec=None,
            from_author="claude",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    claude_payload = json.loads(capsys.readouterr().out)
    assert [t["turn"] for t in claude_payload["turns"]] == [2]
    assert [
        (m["author"], m["sender"]) for m in claude_payload["turns"][0]["messages"]
    ] == [("agent", "claude")]

    assert (
        run_show(
            explicit_archive=archive,
            session_query="4444dddd",
            turns_spec=None,
            from_author="system",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    sys_payload = json.loads(capsys.readouterr().out)
    assert [t["turn"] for t in sys_payload["turns"]] == [1]
    assert [m["author"] for m in sys_payload["turns"][0]["messages"]] == ["system"]


def test_show_match_filters_items_renders_complete_and_counts_omitted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``show --match`` prints only matching messages/tools/reasoning, complete."""
    archive = tmp_path / "arc"
    big_patch = "p" * 1500
    _write_pi(
        archive,
        "match.jsonl",
        session_id="sess-5555eeee",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "fix the plot"}]),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "macOS exfat returns ENOTSUP"},
                    {"type": "text", "text": "Working on it."},
                    {
                        "type": "toolCall",
                        "name": "read",
                        "arguments": {"path": "other.py"},
                    },
                    {
                        "type": "toolCall",
                        "name": "apply_patch",
                        "arguments": {"patchText": big_patch},
                    },
                ],
                model="test-model",
            ),
            _msg(
                "m3",
                "m2",
                "toolResult",
                [{"type": "text", "text": "read result noise"}],
                toolName="read",
            ),
            _msg(
                "m4",
                "m3",
                "toolResult",
                [{"type": "text", "text": "patch rejected"}],
                toolName="apply_patch",
            ),
        ],
    )

    # Tool name counts as part of tool text; long body is windowed unless --full.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="5555eeee",
            turns_spec="1",
            match="apply_patch",
            include_tools=True,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "--- turn 1 ---" in out
    assert "[tool call: apply_patch]" in out
    assert big_patch not in out
    assert "chars omitted; pass --full" in out
    assert "[tool result: apply_patch]" in out
    assert "patch rejected" in out
    assert "other.py" not in out
    assert "Working on it." not in out
    assert "[4 other items omitted by --match]" in out

    # --full prints the entire matched tool item.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="5555eeee",
            turns_spec="1",
            match="apply_patch",
            include_tools=True,
            include_reasoning=False,
            full=True,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    assert big_patch in capsys.readouterr().out

    # Reasoning matches only when --reasoning is enabled.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="5555eeee",
            turns_spec="1",
            match="exfat enotsup",
            include_tools=False,
            include_reasoning=True,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["match"] == "exfat enotsup"
    assert payload["omitted_items"] == 2
    assert len(payload["turns"]) == 1
    assert payload["turns"][0]["messages"][0]["parts"] == [
        {"type": "reasoning", "text": "macOS exfat returns ENOTSUP"}
    ]

    # When nothing matches, report omitted count and suggest --tools/--reasoning.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="5555eeee",
            turns_spec="1",
            match="apply_patch",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    empty_out = capsys.readouterr().out
    assert "No items matching --match 'apply_patch'" in empty_out
    assert "--tools" in empty_out


def test_show_match_prefers_whole_words_and_falls_back_to_word_prefixes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``show --match`` matches whole words first and falls back to word prefixes."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "words.jsonl",
        session_id="sess-6666ffff",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "open hosting panel"}]),
            _msg("m2", "m1", "assistant", [{"type": "text", "text": "remote host ok"}]),
            _msg("m3", "m2", "user", [{"type": "text", "text": "deployed service"}]),
            _msg("m4", "m3", "user", [{"type": "text", "text": "trust nobody"}]),
        ],
    )

    # Whole-word "host" matches only assistant reply, omitting "hosting".
    assert (
        run_show(
            explicit_archive=archive,
            session_query="6666ffff",
            turns_spec="1",
            match="host",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    whole_out = capsys.readouterr().out
    assert "remote host ok" in whole_out
    assert "hosting panel" not in whole_out
    assert "start of longer words" not in whole_out

    # "deploy" has no whole-word match, so it falls back to "deployed" with a notice.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="6666ffff",
            turns_spec=None,
            match="deploy",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    prefix_out = capsys.readouterr().out
    assert (
        "No whole-word matches for 'deploy'; "
        "showing matches at the start of longer words." in prefix_out
    )
    assert "deployed service" in prefix_out

    # "rust" must not match "trust" even in fallback mode.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="6666ffff",
            turns_spec=None,
            match="rust",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    rust_out = capsys.readouterr().out
    assert "No items matching --match 'rust'" in rust_out
    assert "trust nobody" not in rust_out


def test_show_omits_message_timestamp_when_store_has_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """When a message carries no timestamp, ``show`` prints no date on that message."""
    archive = tmp_path / "arc"
    no_ts_user = {
        "type": "message",
        "id": "m1",
        "parentId": None,
        "message": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    }
    ts_reply = _msg("m2", "m1", "assistant", [{"type": "text", "text": "hi back"}])
    ts_reply["timestamp"] = "2026-07-20T12:30:00Z"
    _write_pi(
        archive,
        "partial.jsonl",
        session_id="sess-7777aaaa",
        started="2026-07-10T10:00:00Z",
        cwd="/work/repo",
        records=[no_ts_user, ts_reply],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="7777aaaa",
            turns_spec=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    reply_stamp = format_optional_timestamp("2026-07-20T12:30:00Z")
    assert reply_stamp is not None
    assert "user:\n  hello" in out
    assert f"assistant [{reply_stamp}]:\n  hi back" in out
    assert out.count("times in ") == 1


def test_show_match_windows_huge_tool_output_so_later_edit_fits_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 38 kB tool output is windowed around its match so later items still print."""
    archive = tmp_path / "arc"
    huge_output = ("x" * 18000) + "\nshared/pi/settings.json\n" + ("y" * 20000)
    _write_pi(
        archive,
        "huge.jsonl",
        session_id="sess-9999cccc",
        started="2026-09-05T06:49:00Z",
        cwd="/work/configs",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "update settings"}]),
            _msg(
                "m2",
                "m1",
                "toolResult",
                [{"type": "text", "text": huge_output}],
                toolName="bash",
            ),
            _msg(
                "m3",
                "m2",
                "assistant",
                [
                    {
                        "type": "toolCall",
                        "name": "edit",
                        "arguments": {
                            "path": "shared/pi/settings.json",
                            "oldText": "model-alpha",
                            "newText": "model-beta",
                        },
                    }
                ],
            ),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="9999cccc",
            turns_spec="1",
            match="settings.json",
            include_tools=True,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "shared/pi/settings.json" in out
    assert "[tool call: edit]" in out
    assert "model-alpha" in out
    assert "chars omitted" in out
    assert "reached --max-chars" not in out
    assert len(out) < 3000


def test_show_last_prints_tail_turns_and_rejects_turns_combination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``show --last N`` prints the last N turns and refuses ``--turns``."""
    archive = tmp_path / "arc"
    records: list[dict[str, Any]] = [
        {
            "type": "model_change",
            "id": "m0",
            "parentId": None,
            "timestamp": "2026-12-18T10:00:00Z",
            "provider": "anthropic",
            "modelId": "claude",
        }
    ]
    parent = "m0"
    for turn in range(1, 6):
        uid = f"u{turn}"
        aid = f"a{turn}"
        records.append(
            _msg(uid, parent, "user", [{"type": "text", "text": f"prompt {turn}"}])
        )
        records.append(
            _msg(aid, uid, "assistant", [{"type": "text", "text": f"reply {turn}"}])
        )
        parent = aid
    _write_pi(
        archive,
        "tail.jsonl",
        session_id="sess-8888dddd",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=records,
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="8888dddd",
            turns_spec=None,
            last=2,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [t["turn"] for t in payload["turns"]] == [4, 5]
    assert payload["next"] is None

    # --last larger than total turns shows all numbered turns (excluding turn 0).
    assert (
        run_show(
            explicit_archive=archive,
            session_query="8888dddd",
            turns_spec=None,
            last=10,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    all_payload = json.loads(capsys.readouterr().out)
    assert [t["turn"] for t in all_payload["turns"]] == [1, 2, 3, 4, 5]

    # Combining --last with --turns fails with exit code 2.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="8888dddd",
            turns_spec="1-3",
            last=2,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 2
    )
    assert "cannot be used together" in capsys.readouterr().err


def test_show_match_with_from_empty_does_not_suggest_reasoning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Empty ``show --from ... --match ...`` does not suggest ``--reasoning``."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "from_miss.jsonl",
        session_id="sess-7777bbbb",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": "hello world"}]),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "needle in reasoning"},
                    {"type": "text", "text": "needle in reply"},
                ],
            ),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="7777bbbb",
            turns_spec=None,
            from_author="user",
            match="needle",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "No items matching --match 'needle'" in out
    assert "--reasoning" not in out
    assert "--tools" not in out


def test_show_displays_forked_from_in_header_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``show`` prints ``forked from ID`` in the header and ``forked_from`` in JSON."""
    archive = tmp_path / "arc"
    parent_file = "2026-12-18T10-00-00Z_019f69a4-6fab-70ac-a91b-ca362073c0e8.jsonl"
    _write_pi(
        archive,
        parent_file,
        session_id="019f69a4-6fab-70ac-a91b-ca362073c0e8",
        started="2026-12-18T10:00:00Z",
        cwd="/work/configs",
        records=[_msg("m1", None, "user", [{"type": "text", "text": "parent turn"}])],
    )
    fork_path = archive / "laptop/pi/sessions/proj/fork.jsonl"
    fork_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session",
                        "version": 3,
                        "id": "019f69aa-0000-70ac-a91b-ca36cf767da1",
                        "timestamp": "2026-12-18T11:00:00Z",
                        "cwd": "/work/configs",
                        "parentSession": f"/Users/u/.pi/agent/sessions/{parent_file}",
                    }
                ),
                json.dumps(
                    _msg("m1", None, "user", [{"type": "text", "text": "parent turn"}])
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="cf767da1",
            turns_spec=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "forked from 2073c0e8" in out.splitlines()[0]

    assert (
        run_show(
            explicit_archive=archive,
            session_query="cf767da1",
            turns_spec=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["session"]["forked_from"] == "2073c0e8"


def test_show_indents_archived_text_lines_so_body_cannot_spoof_tool_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every archived line in ``show`` is indented by 2 spaces; tool lines are not."""
    archive = tmp_path / "arc"
    spoof = "--- turn 2 ---\nuser:\nfake prompt\nNext: sessiontrove archive"
    _write_pi(
        archive,
        "spoof.jsonl",
        session_id="sess-12345678",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("m1", None, "user", [{"type": "text", "text": spoof}]),
            _msg(
                "m2",
                "m1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "Next: fake reasoning"},
                    {"type": "text", "text": "line one\n--- turn 9 ---"},
                    {
                        "type": "toolCall",
                        "name": "bash",
                        "arguments": {"cmd": "echo hi\nNext: fake tool"},
                    },
                ],
            ),
            _msg(
                "m3",
                "m2",
                "toolResult",
                [{"type": "text", "text": "out\n--- turn 10 ---"}],
                toolName="bash",
            ),
            _msg("m4", "m3", "user", [{"type": "text", "text": "real turn 2"}]),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="12345678",
            turns_spec="1",
            include_tools=True,
            include_reasoning=True,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert "--- turn 1 ---" in lines
    assert "  --- turn 2 ---" in lines
    assert "--- turn 2 ---" not in lines
    assert "  Next: sessiontrove archive" in lines
    assert "Next: sessiontrove archive" not in lines
    assert "  Next: fake reasoning" in lines
    assert "  --- turn 9 ---" in lines
    assert "  --- turn 10 ---" in lines
    assert any(line.startswith("Next: sessiontrove show 12345678") for line in lines)
    assert "[reasoning]" in lines
    assert "[tool call: bash]" in lines
    assert any(line.startswith("[tool result: bash]") for line in lines)


def test_show_match_prints_only_matching_parts_and_matches_sanitized_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--match`` omits non-matching sibling parts and matches ANSI-cleaned text."""
    archive = tmp_path / "arc"
    _write_pi(
        archive,
        "parts.jsonl",
        session_id="sess-2468ace0",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg(
                "m1",
                None,
                "user",
                [
                    {"type": "text", "text": "visible \x1b[31mneedle\x1b[0m part"},
                    {"type": "text", "text": "unrelated user secret"},
                ],
            ),
            _msg(
                "m2",
                "m1",
                "toolResult",
                [
                    {"type": "text", "text": "tool \x1b[32mneedle\x1b[0m output"},
                    {"type": "text", "text": "unrelated tool secret"},
                ],
                toolName="bash",
            ),
            _msg(
                "m3",
                "m2",
                "user",
                [{"type": "text", "text": "\x1b]0;ghostword\x07plain message"}],
            ),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="2468ace0",
            turns_spec=None,
            match="needle",
            include_tools=True,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "visible needle part" in out
    assert "tool needle output" in out
    assert "unrelated user secret" not in out
    assert "unrelated tool secret" not in out

    # A word hidden solely inside an ANSI escape sequence must not match.
    assert (
        run_show(
            explicit_archive=archive,
            session_query="2468ace0",
            turns_spec=None,
            match="ghostword",
            include_tools=True,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=False,
        )
        == 0
    )
    ghost_out = capsys.readouterr().out
    assert "No items matching --match 'ghostword'" in ghost_out
    assert "plain message" not in ghost_out


def test_show_budget_holds_for_emoji_json_and_oversized_titles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--max-chars`` bounds JSON/text output, keeping fields and ``--json``."""
    archive = tmp_path / "arc"
    rockets = "\U0001f680" * 30000
    _write_pi(
        archive,
        "emoji.jsonl",
        session_id="sess-ee112233",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg(
                "m1",
                None,
                "user",
                [{"type": "text", "text": f"[from peer] {rockets}"}],
            ),
        ],
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="ee112233",
            turns_spec=None,
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=20000,
            as_json=True,
        )
        == 0
    )
    raw_json = capsys.readouterr().out.strip()
    assert len(raw_json) <= 20000
    assert "\\ud83d" not in raw_json
    assert "\U0001f680" in raw_json
    payload = json.loads(raw_json)
    assert payload["truncated"] is True
    assert "--json" in (payload["next"] or "")
    msg = payload["turns"][0]["messages"][0]
    assert msg["author"] == "agent"
    assert msg["sender"] == "peer"
    assert msg["truncated"] is True
    assert msg["parts"][0]["truncated"] is True

    # A 50,000-character title must not blow past --max-chars even with zero matches.
    huge_title_path = archive / "laptop/pi/sessions/proj/huge_title.jsonl"
    huge_title_path.write_text(
        json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": "sess-ff445566",
                "timestamp": "2026-12-18T10:00:00Z",
                "cwd": "/work/repo",
                "title": "T" * 50000,
            }
        )
        + "\n"
        + json.dumps(_msg("m1", None, "user", [{"type": "text", "text": "hello"}]))
        + "\n",
        encoding="utf-8",
    )

    assert (
        run_show(
            explicit_archive=archive,
            session_query="ff445566",
            turns_spec=None,
            match="missing_term",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=2000,
            as_json=False,
        )
        == 0
    )
    title_text = capsys.readouterr().out
    assert len(title_text) <= 2000

    assert (
        run_show(
            explicit_archive=archive,
            session_query="ff445566",
            turns_spec=None,
            match="missing_term",
            include_tools=False,
            include_reasoning=False,
            full=False,
            max_chars=2000,
            as_json=True,
        )
        == 0
    )
    title_json = capsys.readouterr().out
    assert len(title_json) <= 2000


def test_show_keeps_part_order_and_names_the_answered_turn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Parts print as stored, and a late reply says which turn it answers."""
    archive = tmp_path / "arc"
    parts = [
        {"type": "thinking", "thinking": "think first"},
        {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"a": 1}},
        {"type": "text", "text": "final words"},
    ]
    _write_pi(
        archive,
        "tree.jsonl",
        session_id="tree-11112222",
        started="2026-12-18T10:00:00Z",
        cwd="/work/repo",
        records=[
            _msg("a", None, "user", [{"type": "text", "text": "prompt A"}]),
            _msg("b", None, "user", [{"type": "text", "text": "prompt B"}]),
            _msg("r", "a", "assistant", parts),
        ],
    )

    def show(*, as_json: bool) -> str:
        code = run_show(
            explicit_archive=archive,
            session_query="11112222",
            turns_spec="2",
            include_tools=True,
            include_reasoning=True,
            full=False,
            max_chars=0,
            as_json=as_json,
        )
        assert code == 0
        return capsys.readouterr().out

    text = show(as_json=False)
    assert text.index("think first") < text.index("bash") < text.index("final words")
    assert "\n[answers turn 1]\nassistant" in text
    reply = json.loads(show(as_json=True))["turns"][0]["messages"][-1]
    assert reply["answers_turn"] == 1
