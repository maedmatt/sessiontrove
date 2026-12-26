"""Tests for ``sessiontrove context`` and the context readers of each harness."""

from __future__ import annotations

import json
import os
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


def _context(
    capsys: pytest.CaptureFixture[str], archive: Path, session: str, *options: str
) -> dict[str, Any]:
    arguments = ["context", session, "--archive", str(archive), "--json", *options]
    assert main(arguments) == 0
    return json.loads(capsys.readouterr().out)


def _codex_line(kind: str, **payload: Any) -> dict[str, Any]:
    return {"type": kind, "timestamp": STAMP, "payload": payload}


def _codex_message(role: str, *texts: str) -> dict[str, Any]:
    content = [{"type": "input_text", "text": text} for text in texts]
    return _codex_line("response_item", type="message", role=role, content=content)


def _write_codex_lines(archive: Path, *lines: dict[str, Any]) -> None:
    meta = _codex_line("session_meta", id="codex-22222222", cwd="/w")
    _write(archive, "codex/sessions/rollout-codex-22222222.jsonl", meta, *lines)


def _write_pi_lines(archive: Path, *lines: dict[str, Any]) -> None:
    header = {"type": "session", "id": "pi-33333333", "timestamp": STAMP, "cwd": "/w"}
    _write(archive, "pi/sessions/p/pi-33333333.jsonl", header, *lines)


def _pi_system(**fields: Any) -> dict[str, Any]:
    return {"type": "message", "id": "s", "message": {"role": "system"} | fields}


def test_codex_requests_of_the_user_are_not_context(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text that only resembles added text, or was typed, is left out."""
    copied = "# AGENTS.md instructions for /w\n\ntyped by hand"
    _write_codex_lines(
        tmp_path,
        _codex_message("user", "# AGENTS.md changes\n\nplease"),
        _codex_message("user", "Caveat: only on macOS"),
        _codex_message("user", "<environment_contextual>x</environment_contextual>"),
        _codex_message("user", copied),
        _codex_line("event_msg", type="user_message", message=copied),
    )
    assert _context(capsys, tmp_path, "22222222")["entries"] == []


def test_codex_turn_instructions_are_read_when_no_message_repeats_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A field of the turn appears once, and only without an equal message."""
    _write_codex_lines(
        tmp_path,
        _codex_message("developer", "be brief"),
        _codex_line(
            "turn_context",
            developer_instructions="be brief",
            user_instructions="use uv",
        ),
    )
    entries = _context(capsys, tmp_path, "22222222")["entries"]
    names = [entry["name"] for entry in entries]
    assert names == ["developer: message", "user_instructions"]


def test_blocks_of_one_message_are_one_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Texts saved together stay together, in order."""
    _write_codex_lines(tmp_path, _codex_message("developer", "alpha", "beta", "alpha"))
    [entry] = _context(capsys, tmp_path, "22222222", "--item", "1")["entries"]
    assert (entry["times"], entry["versions"]) == (1, 1)
    assert entry["texts"][0]["text"] == "alpha\n\nbeta\n\nalpha"


def test_pi_prompt_without_sections_falls_back_to_its_content(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty set of sections does not hide the prompt."""
    _write_pi_lines(tmp_path, _pi_system(content="be kind", sections={}))
    [entry] = _context(capsys, tmp_path, "33333333")["entries"]
    assert (entry["name"], entry["chars"]) == ("system prompt", 7)


def test_claude_texts_in_blocks_and_notifications_are_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prompts and files made of text blocks count, and so do notifications."""

    def attachment(number: int, **fields: Any) -> dict[str, Any]:
        base = {"uuid": f"u{number}", "sessionId": "claude-11111111", "cwd": "/w"}
        return base | {"timestamp": STAMP, "type": "attachment", "attachment": fields}

    block = [{"type": "text", "text": "be kind"}]
    notice = {"commandMode": "task-notification", "prompt": "task done"}
    _write(
        tmp_path,
        "claude-code/projects/p/claude-11111111.jsonl",
        attachment(1, type="prompt_snapshot", systemPrompt=block),
        attachment(
            2, type="instructions", files=[{"path": "/w/A.md", "content": block}]
        ),
        attachment(3, type="queued_command", **notice),
        attachment(4, type="queued_command", prompt="typed by the user"),
    )
    entries = _context(capsys, tmp_path, "11111111")["entries"]
    names = [entry["name"] for entry in entries]
    assert names == ["system prompt", "instructions: /w/A.md", "notification"]


def test_deeply_nested_tools_are_not_inflated_by_indentation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The text stays close to the size of the saved data."""
    nested: list[Any] = []
    for _ in range(500):
        nested = [nested]
    _write_pi_lines(tmp_path, _pi_system(content="", toolsAdded=nested))
    [entry] = _context(capsys, tmp_path, "33333333")["entries"]
    assert entry["chars"] < 2_000


@pytest.mark.parametrize("as_json", [True, False])
def test_limit_covers_many_versions_and_long_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], as_json: bool
) -> None:
    """Headings and names count, and left out versions are reported."""
    name = "n" * 50_000
    prompts = [_pi_system(sections={name: str(number)}) for number in range(2_000)]
    _write_pi_lines(tmp_path, *prompts)
    arguments = ["context", "33333333", "--item", "1", "--archive", str(tmp_path)]
    assert main([*arguments, *(["--json"] if as_json else [])]) == 0
    printed = capsys.readouterr().out
    assert len(printed) < 30_000
    if as_json:
        [entry] = json.loads(printed)["entries"]
        assert entry["omitted_versions"] == 2_000 - len(entry["texts"]) > 0
    else:
        assert "more versions; pass --max-chars 0" in printed


def test_json_keeps_versions_that_differ_only_in_control_characters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Texts are returned exactly as saved."""
    texts = ["a\nb", "a\r\nb", "a\x1b[0m\nb"]
    _write_pi_lines(tmp_path, *(_pi_system(content=text) for text in texts))
    [entry] = _context(capsys, tmp_path, "33333333", "--item", "1")["entries"]
    assert [version["text"] for version in entry["texts"]] == texts


def test_unreadable_number_hides_only_its_own_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A number too long to convert does not stop the reader."""
    _write_pi_lines(tmp_path, _pi_system(content="one"), _pi_system(content="two"))
    path = tmp_path / "laptop/pi/sessions/p/pi-33333333.jsonl"
    lines = path.read_text().splitlines()
    lines.insert(2, '{"type": "custom", "data": ' + "9" * 5_000 + "}")
    path.write_text("\n".join(lines) + "\n")
    [entry] = _context(capsys, tmp_path, "33333333")["entries"]
    assert entry["versions"] == 2


def test_older_copy_is_announced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reader note of a damaged newer copy reaches text and JSON."""
    _write_codex(tmp_path)
    plain = tmp_path / "laptop/codex/sessions/rollout-codex-22222222.jsonl"
    os.utime(plain, (1_000, 1_000))
    plain.with_name(plain.name + ".zst").write_bytes(b"damaged")
    assert "damaged" in _context(capsys, tmp_path, "22222222")["note"]
    assert main(["context", "22222222", "--archive", str(tmp_path)]) == 0
    assert "note: The newest archived copy" in capsys.readouterr().out


def test_ambiguous_id_lists_the_candidates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Several matches are printed with an example for this command."""
    for name in ("match-aaaa1111", "match-bbbb2222"):
        header = {"type": "session", "id": name, "timestamp": STAMP, "cwd": "/w"}
        _write(tmp_path, f"pi/sessions/p/{name}.jsonl", header)
    assert main(["context", "match", "--archive", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "aaaa1111" in errors
    assert "bbbb2222" in errors
    assert "Example: sessiontrove context" in errors
