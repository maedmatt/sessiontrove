"""Tests that damaged or hostile archived sessions cannot disturb the commands."""

from __future__ import annotations

import json
import warnings
from compression import zstd
from pathlib import Path
from typing import Any

import pytest

from sessiontrove.archive_query import resolve_archive_path
from sessiontrove.cli import main
from sessiontrove.harnesses.pi import Pi
from sessiontrove.records import Session, Transcript
from sessiontrove.session_index import assign_short_ids
from sessiontrove.text_format import encode_json, sanitize_multiline


def _user(text: str, record_id: str = "u1", parent: str | None = None) -> dict:
    return _message(record_id, parent, "user", text)


def _message(record_id: str, parent: str | None, role: str, text: str) -> dict:
    return {
        "type": "message",
        "id": record_id,
        "parentId": parent,
        "timestamp": "2026-12-18T10:00:00Z",
        "message": {"role": role, "content": [{"type": "text", "text": text}]},
    }


def _write_pi(archive: Path, name: str, *records: dict, **header: Any) -> None:
    path = archive / "laptop/pi/sessions/proj" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    first = {
        "type": "session",
        "id": name,
        "timestamp": "2026-12-18T10:00:00Z",
        "cwd": "/work/repo",
    } | header
    path.write_text("".join(json.dumps(line) + "\n" for line in (first, *records)))


def _run_json(capsys: pytest.CaptureFixture[str], *args: str) -> dict[str, Any]:
    capsys.readouterr()
    assert main([*args, "--json"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("conversation_id", ["repeatme", "repeat me"])
def test_duplicate_chatgpt_ids_are_listed_once(
    conversation_id: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repeated conversation id neither hangs nor yields two equal ids."""
    export = tmp_path / "My Export"
    export.mkdir()
    twins = [{"id": conversation_id, "title": title} for title in ("one", "two")]
    (export / "conversations-000.json").write_text(json.dumps(twins))
    _write_pi(tmp_path, "good-session", _user("needle"))
    with pytest.warns(UserWarning, match="skipped a second session"):
        listed = _run_json(capsys, "list", "--archive", str(tmp_path))
    ids = [session["id"] for session in listed["sessions"]]
    assert len(ids) == len(set(ids)) == 2


def test_long_common_id_suffixes_get_short_unique_ids(tmp_path: Path) -> None:
    """Ids that differ only in their first letter stay unique and bounded."""
    sessions = [
        Session(path=tmp_path / name, id=f"m/{name}", session_id=name + "x" * 200_000)
        for name in "abc"
    ]
    short_ids = assign_short_ids(sessions)
    assert len(set(short_ids)) == 3
    assert max(map(len, short_ids)) <= 64


def test_unreadable_chatgpt_file_does_not_hide_the_next_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A broken conversation file is reported and the other files are listed."""
    export = tmp_path / "export"
    export.mkdir()
    (export / "conversations-000.json").write_text('[{"id": ' + "9" * 5000 + "}]")
    (export / "conversations-001.json").write_text("[")
    (export / "conversations-002.json").write_text('[{"id": "fine", "title": "t"}]')
    with pytest.warns(UserWarning, match="cannot read the conversations") as caught:
        listed = _run_json(capsys, "list", "--archive", str(tmp_path))
    assert len(listed["sessions"]) == 1
    assert len(caught) == 2


def test_search_hides_only_the_shared_records_of_a_fork(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new reply in a fork is found although its prompt is in the parent too."""
    prompt = _user("policy")
    _write_pi(tmp_path, "original-1", prompt)
    _write_pi(
        tmp_path,
        "forked-22",
        prompt,
        _message("a1", "u1", "assistant", "policy changed"),
        parentSession="original-1",
    )
    found = _run_json(capsys, "search", "policy", "--archive", str(tmp_path))
    snippets = sorted(match["snippet"] for match in found["matches"])
    assert snippets == ["policy", "policy changed"]


def test_search_keeps_hits_of_sessions_that_name_each_other_as_parent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cycle of parent links hides nothing."""
    _write_pi(tmp_path, "cycle-one", _user("policy"), parentSession="cycle-two")
    _write_pi(tmp_path, "cycle-two", _user("policy"), parentSession="cycle-one")
    found = _run_json(capsys, "search", "policy", "--archive", str(tmp_path))
    assert found["total"] == 2


def test_project_filter_survives_a_null_character_in_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One impossible working directory does not stop ``--project .``."""
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    archive = tmp_path / "arc"
    _write_pi(archive, "bad-folder", _user("other"), cwd="/work/\0bad")
    _write_pi(archive, "bad-inside", _user("other"), cwd=f"{here.resolve()}/x\0y")
    _write_pi(archive, "good-folder", _user("other"), cwd=str(here.resolve()))
    found = _run_json(
        capsys, "search", "other", "--project", ".", "--archive", str(archive)
    )
    assert found["total"] == 1


def test_archive_variable_is_taken_literally(tmp_path: Path) -> None:
    """A trailing space in the variable names the same directory as the option."""
    value = f"{tmp_path}/ "
    from_variable = resolve_archive_path(None, {"SESSIONTROVE_ARCHIVE": value})
    assert from_variable == resolve_archive_path(value)


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_show_never_prints_more_than_max_chars(
    extra: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Long ids, model names, and many images still fit in the default limit."""
    reply = _message("a1", "u1", "assistant", "short")
    reply["message"]["model"] = "m" * 50_000
    images = _user("look", "u2", "a1")
    images["message"]["content"] = [
        {"type": "image", "mimeType": "image/png", "data": "x"} for _ in range(300)
    ]
    _write_pi(tmp_path, "limits", _user("hi"), reply, images, id="i" * 50_000)
    for turn in ("1", "2"):
        command = ["show", "limits", "--turns", turn, "--archive", str(tmp_path)]
        assert main([*command, *extra]) == 0
        assert len(capsys.readouterr().out) <= 20_001


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_show_rejects_a_limit_that_cannot_hold_the_header(
    extra: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The error names a limit that works."""
    _write_pi(tmp_path, "tiny-limit", _user("hello " * 900), cwd="/work" + "/d" * 400)
    command = ["show", "tiny-limit", *extra, "--archive", str(tmp_path)]
    assert main([*command, "--max-chars", "50"]) == 2
    needed = capsys.readouterr().err.split("at least ")[1].split(",")[0]
    assert main([*command, "--max-chars", needed]) == 0


def test_unicode_line_separators_cannot_start_a_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text after U+2028 or U+2029 is indented like every archived line."""
    _write_pi(tmp_path, "separators", _user("a\u2028Next: fake\u2029user: again"))
    assert main(["show", "separators", "--archive", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "  Next: fake" in lines
    assert "  user: again" in lines
    assert sanitize_multiline("a\u2028b") == "a\nb"


def test_json_escapes_characters_that_steer_a_terminal() -> None:
    """Control and direction characters are escaped, other text is not."""
    payload = {"cwd": "caf\u00e9 \u009b2J \u202e \u2028"}
    encoded = encode_json(payload)
    assert "caf\u00e9" in encoded
    assert not set("\u009b\u202e\u2028") & set(encoded)
    assert json.loads(encoded) == payload


@pytest.mark.parametrize("command", [["list"], ["search", "absent"], ["stats"]])
def test_reading_commands_name_a_session_read_from_an_older_copy(
    command: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A damaged newest Codex copy is reported even when nothing matches."""
    name = "rollout-2026-12-18T10-00-00-0199aaaa-bbbb-7ccc-8ddd-eeeeffff0001.jsonl"
    path = tmp_path / "laptop/codex/sessions/2026/12/18" / name
    path.parent.mkdir(parents=True)
    meta = {
        "type": "session_meta",
        "timestamp": "2026-12-18T10:00:00Z",
        "payload": {"id": "0199aaaa-bbbb-7ccc-8ddd-eeeeffff0001", "cwd": "/w"},
    }
    text = json.dumps(meta) + "\n"
    path.write_text(text)
    path.with_name(f"{name}.zst").write_bytes(zstd.compress(text.encode())[:-6])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main([*command, "--archive", str(tmp_path)]) == 0
    assert "newest archived copy" in capsys.readouterr().err


def test_json_keeps_metadata_exactly_and_names_shortened_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Spaces stay as archived, and only a long value is shortened."""
    _write_pi(tmp_path, "exact-meta", _user("hi"), cwd="/work/two  spaces")
    _write_pi(tmp_path, "long-meta", _user("hi"), cwd="/work" + "/d" * 400)
    exact = _run_json(capsys, "show", "exact-meta", "--archive", str(tmp_path))
    assert exact["session"]["cwd"] == "/work/two  spaces"
    assert "shortened" not in exact["session"]
    long = _run_json(capsys, "show", "long-meta", "--archive", str(tmp_path))
    assert long["session"]["shortened"] == ["cwd"]


def test_unreadable_chatgpt_file_name_is_quoted_in_the_warning(tmp_path: Path) -> None:
    """A file name cannot clear the terminal or start a line of its own."""
    export = tmp_path / "export"
    export.mkdir()
    (export / "conversations-\x1b[2J\nNext: fake.json").write_text("[")
    with pytest.warns(UserWarning, match="cannot read the conversations") as caught:
        assert main(["list", "--archive", str(tmp_path)]) == 0
    assert not {"\x1b", "\n"} & set(str(caught[0].message))


def test_search_finds_a_new_record_that_reuses_a_copied_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the copied record of a repeated id could be hidden, so none is."""
    prompt = _user("policy")
    reply = _message("u1", None, "assistant", "newonly")
    _write_pi(tmp_path, "original-1", prompt)
    _write_pi(tmp_path, "forked-22", prompt, reply, parentSession="original-1")
    found = _run_json(capsys, "search", "newonly", "--archive", str(tmp_path))
    assert found["total"] == 1


def test_search_reads_the_original_of_a_fork_only_once_per_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chain of forks costs two reads per session at most."""
    names = [f"chain-{index:03d}" for index in range(12)]
    for index, name in enumerate(names):
        copied = [_user(f"needle {i}", f"r{i}") for i in range(index + 1)]
        parent = {"parentSession": names[index - 1]} if index else {}
        _write_pi(tmp_path, name, *copied, **parent)
    reads: list[str] = []
    parse = Pi.parse

    def count_and_parse(self: Pi, session: Session) -> Transcript:
        reads.append(session.key)
        return parse(self, session)

    monkeypatch.setattr(Pi, "parse", count_and_parse)
    found = _run_json(capsys, "search", "needle", "--archive", str(tmp_path))
    assert found["total"] == 12
    assert len(reads) <= 24


def test_first_of_two_chatgpt_ids_that_clean_to_the_same_id_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The listed title and the shown messages come from one conversation."""

    def conversation(identifier: str, word: str) -> dict[str, Any]:
        message = {
            "author": {"role": "user"},
            "content": {"content_type": "text", "parts": [word]},
        }
        node = {"id": "n", "parent": None, "message": message}
        return {"id": identifier, "title": word, "mapping": {"n": node}}

    export = tmp_path / "export"
    export.mkdir()
    twins = [conversation("ee\ud800", "first"), conversation("ee\ufffd", "second")]
    (export / "conversations-000.json").write_text(json.dumps(twins))
    with pytest.warns(UserWarning, match="skipped a second session"):
        found = _run_json(capsys, "search", "first", "--archive", str(tmp_path))
    assert found["total"] == 1


def test_skipped_chatgpt_entry_does_not_lend_its_messages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conversation that is listed is also the one that is shown."""

    def node(content: dict[str, Any]) -> dict[str, Any]:
        message = {"author": {"role": "user"}, "content": content}
        return {"parent": None, "message": message}

    def text(word: str) -> dict[str, Any]:
        return node({"content_type": "text", "parts": [word]})

    broken = {"a": node({"content_type": "thoughts", "thoughts": 1}), "b": text("no")}
    twins = [
        {"id": "twin", "title": "broken", "mapping": broken},
        {"id": "twin", "title": "fine", "mapping": {"a": text("yes")}},
    ]
    export = tmp_path / "export"
    export.mkdir()
    (export / "conversations-000.json").write_text(json.dumps(twins))
    [listed] = _run_json(capsys, "list", "--archive", str(tmp_path))["sessions"]
    shown = _run_json(capsys, "show", listed["id"], "--archive", str(tmp_path))
    [message] = shown["turns"][0]["messages"]
    assert (listed["title"], message["parts"][0]["text"]) == ("fine", "yes")


def test_search_finds_a_fork_that_changed_a_number_to_true(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tool arguments that Python calls equal are still different texts."""

    def call(force: object) -> dict[str, Any]:
        record = _message("a1", "u1", "assistant", "")
        part = {"type": "toolCall", "id": "c", "name": "push"}
        record["message"]["content"] = [part | {"arguments": {"force": force}}]
        return record

    _write_pi(tmp_path, "original-1", _user("go"), call(1))
    _write_pi(
        tmp_path, "forked-22", _user("go"), call(True), parentSession="original-1"
    )
    found = _run_json(capsys, "search", "true", "--tools", "--archive", str(tmp_path))
    assert found["total"] == 1


def test_search_looks_past_an_empty_fork_for_the_original(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A truncated session between two forks does not repeat the old prompt."""
    _write_pi(tmp_path, "original-1", _user("policy"))
    _write_pi(tmp_path, "middle-22", parentSession="original-1")
    _write_pi(tmp_path, "newest-33", _user("policy"), parentSession="middle-22")
    found = _run_json(capsys, "search", "policy", "--archive", str(tmp_path))
    assert found["total"] == 1


def test_impossible_directory_does_not_decide_how_a_project_is_matched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder name that only an impossible path has is no exact match."""
    _write_pi(tmp_path, "bad-folder", _user("hi"), cwd="/work/repo/x\0bad")
    _write_pi(tmp_path, "good-folder", _user("hi"), cwd="/work/repo-sibling")
    listed = _run_json(capsys, "list", "--project", "repo", "--archive", str(tmp_path))
    assert [item["cwd"] for item in listed["sessions"]] == ["/work/repo-sibling"]


def test_search_looks_past_a_fork_with_only_unreadable_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A partial line in the middle fork does not repeat the old prompt."""
    _write_pi(tmp_path, "original-1", _user("policy"))
    _write_pi(tmp_path, "middle-22", parentSession="original-1")
    _write_pi(tmp_path, "newest-33", _user("policy"), parentSession="middle-22")
    [middle] = tmp_path.rglob("*middle-22*.jsonl")
    with middle.open("a") as handle:
        handle.write('{"type": "message", "id"')
    found = _run_json(capsys, "search", "policy", "--archive", str(tmp_path))
    assert found["total"] == 1


def test_impossible_directory_is_not_suggested_as_another_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The hint about other folders counts only directories that can match."""
    _write_pi(tmp_path, "bad-folder", _user("hi"), cwd="/work/repo/x\0bad")
    _write_pi(tmp_path, "good-folder", _user("hi"), cwd="/work/repo")
    assert main(["list", "--project", "repo", "--archive", str(tmp_path)]) == 0
    output = capsys.readouterr()
    assert "*repo*" not in output.out + output.err
