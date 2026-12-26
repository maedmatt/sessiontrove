"""Tests for ``sessiontrove context`` and the context readers of each harness."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.cli import main

STAMP = "2026-12-18T10:00:00Z"
TOOLS = [{"name": "bash", "description": "run a command"}]


def _write(archive: Path, relative: str, *lines: dict[str, Any]) -> None:
    path = archive / "laptop" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def _write_claude(archive: Path) -> None:
    def record(number: int, **fields: Any) -> dict[str, Any]:
        base = {"uuid": f"u{number}", "sessionId": "claude-11111111"}
        return base | {"timestamp": STAMP, "cwd": "/w"} | fields

    def attachment(number: int, **fields: Any) -> dict[str, Any]:
        return record(number, type="attachment", attachment=fields)

    prompt = {"type": "prompt_snapshot", "systemPrompt": ["be kind", "be brief"]}
    files = [{"path": "/w/CLAUDE.md", "content": "use uv"}]
    _write(
        archive,
        "claude-code/projects/p/claude-11111111.jsonl",
        record(1, type="user", message={"role": "user", "content": "hello"}),
        attachment(2, **prompt, tools=TOOLS),
        attachment(3, **prompt),
        attachment(4, type="instructions", files=files),
        attachment(5, type="date", date="2026-12-18"),
        attachment(6, type="queued_command", prompt="typed by the user"),
        attachment(7, type="credential_org", organizationUuid="private"),
        record(
            8, type="user", isMeta=True, message={"role": "user", "content": "skill"}
        ),
    )


def _write_codex(archive: Path) -> None:
    def message(role: str, text: str) -> dict[str, Any]:
        content = [{"type": "input_text", "text": text}]
        payload = {"type": "message", "role": role, "content": content}
        return {"type": "response_item", "timestamp": STAMP, "payload": payload}

    meta = {"id": "codex-22222222", "timestamp": STAMP, "cwd": "/w"}
    meta["base_instructions"] = {"text": "you are codex"}
    _write(
        archive,
        "codex/sessions/rollout-codex-22222222.jsonl",
        {"type": "session_meta", "timestamp": STAMP, "payload": meta},
        message("developer", "<permissions instructions>ask</permissions>"),
        message("user", "# AGENTS.md instructions for /w\n\nuse uv"),
        message("user", "<environment_context>zsh</environment_context>"),
        message("user", "typed by the user"),
    )


def _write_pi(archive: Path) -> None:
    system = {"role": "system", "content": "", "sections": {"rules": "be kind"}}
    _write(
        archive,
        "pi/sessions/p/pi-33333333.jsonl",
        {"type": "session", "id": "pi-33333333", "timestamp": STAMP, "cwd": "/w"},
        {"type": "message", "id": "s", "message": system | {"toolsAdded": TOOLS}},
        {
            "type": "message",
            "id": "u",
            "message": {"role": "user", "content": "typed by the user"},
        },
    )


def _write_omp(archive: Path) -> None:
    _write(
        archive,
        "omp/sessions/p/omp-44444444.jsonl",
        {"type": "session", "id": "omp-44444444", "timestamp": STAMP, "cwd": "/w"},
        {
            "type": "custom_message",
            "id": "c",
            "customType": "nudge",
            "content": "go on",
        },
    )


@pytest.mark.parametrize(
    ("write", "session", "expected"),
    [
        (
            _write_claude,
            "11111111",
            {
                "system prompt": "be kind\n\nbe brief",
                "tool definitions": json.dumps(TOOLS, indent=2),
                "instructions: /w/CLAUDE.md": "use uv",
                "date": '{\n  "date": "2026-12-18"\n}',
                "message added by Claude Code": "skill",
            },
        ),
        (
            _write_codex,
            "22222222",
            {
                "base instructions": "you are codex",
                "developer: permissions": "<permissions instructions>ask</permissions>",
                "AGENTS.md": "# AGENTS.md instructions for /w\n\nuse uv",
                "environment_context": "<environment_context>zsh</environment_context>",
            },
        ),
        (
            _write_pi,
            "33333333",
            {
                "system prompt: rules": "be kind",
                "tool definitions": json.dumps(TOOLS, indent=2),
            },
        ),
        (
            _write_omp,
            "44444444",
            {"custom message: nudge": "go on"},
        ),
    ],
)
def test_each_reader_returns_what_its_agent_added(
    write: Callable[[Path], None],
    session: str,
    expected: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Added texts are listed by name, and messages of the user are left out."""
    write(tmp_path)
    command = ["context", session, "--archive", str(tmp_path), "--json"]
    assert main(command) == 0
    entries = json.loads(capsys.readouterr().out)["entries"]
    assert [entry["name"] for entry in entries] == list(expected)
    for entry in entries:
        assert "texts" not in entry
        assert main([*command, "--item", str(entry["item"])]) == 0
        [shown] = json.loads(capsys.readouterr().out)["entries"]
        assert shown["texts"][0]["text"] == expected[entry["name"]]


def test_text_output_counts_repetitions_and_indents_archived_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The list suggests the longest item, and every archived line is indented."""
    _write_claude(tmp_path)
    archive = ["--archive", str(tmp_path)]
    assert main(["context", "11111111", *archive]) == 0
    listed = capsys.readouterr().out
    assert "   1       17      2         1  system prompt" in listed
    assert "Next: sessiontrove context 11111111 --item 2" in listed
    assert main(["context", "11111111", "--item", "1", *archive]) == 0
    assert "  be kind\n  \n  be brief\n" in capsys.readouterr().out


def test_item_is_shortened_and_out_of_range_items_are_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--max-chars`` cuts the text, and a wrong number names the valid ones."""
    _write_claude(tmp_path)
    command = ["context", "11111111", "--archive", str(tmp_path), "--item"]
    assert main([*command, "1", "--max-chars", "4"]) == 0
    assert "  be k... (+13 chars, pass --max-chars 0)" in capsys.readouterr().out
    assert main([*command, "9"]) == 2
    assert "--item must be from 1 to 5" in capsys.readouterr().err


def test_agent_without_saved_context_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session without added context is not an error."""
    _write(
        tmp_path,
        "pi/sessions/p/pi-55555555.jsonl",
        {"type": "session", "id": "pi-55555555", "timestamp": STAMP, "cwd": "/w"},
    )
    command = ["context", "55555555", "--archive", str(tmp_path)]
    assert main(command) == 0
    assert "No added context found" in capsys.readouterr().out
    assert main([*command, "--item", "1"]) == 2
    assert "has no added context" in capsys.readouterr().err
