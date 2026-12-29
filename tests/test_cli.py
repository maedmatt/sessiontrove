"""Tests for the command line in :mod:`sessiontrove.cli`."""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove.cli import main, read_skill_text
from sessiontrove.commands import (
    SUBCOMMAND_DESCRIPTIONS,
    SearchCommand,
    ShowCommand,
    parse_command,
)
from sessiontrove.file_copy import ArchiveWriter
from sessiontrove.harness import Harness, Source

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def session_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[..., None],
    make_harness: Callable[..., Harness],
) -> Path:
    """Register one harness named pi with one session and return the session."""
    session = tmp_path / "source/session.jsonl"
    write(session, "conversation")
    source = Source(path=session.parent, target=Path("sessions"))
    monkeypatch.setattr(
        "sessiontrove.cmd_archive.load_harnesses",
        lambda: (make_harness("pi", source),),
    )
    return session


def test_bare_command_prints_overview_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running ``sessiontrove`` with no arguments prints the overview and exits 0."""
    assert main([]) == 0
    out = capsys.readouterr().out
    for name in ("archive", "list", "search", "show", "stats", "schedule", "view"):
        assert name in out
    assert "--skill" in out


def test_version_flag_prints_version_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--version`` prints the program name and version and exits 0."""
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("sessiontrove ")


def test_version_does_not_load_the_commands_or_the_parser() -> None:
    """``--version`` starts fast because it imports neither tyro nor a command."""
    script = (
        "import sys; from sessiontrove.cli import main; main(['--version']); "
        "print(*(name for name in sys.modules if name.split('.')[0] in "
        "('sessiontrove', 'tyro')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )
    version, modules = result.stdout.splitlines()
    assert version.startswith("sessiontrove ")
    assert set(modules.split()) == {"sessiontrove", "sessiontrove.cli"}


def test_skill_flag_prints_bounded_skill_with_front_matter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--skill`` prints front matter and stays within 90 lines."""
    assert main(["--skill"]) == 0
    text = capsys.readouterr().out
    assert text == read_skill_text()
    assert text.startswith("---\nname: sessiontrove\ndescription:")
    assert len(text.splitlines()) <= 90
    assert "later changes" in text

    pointer = (_REPO_ROOT / "skills/sessiontrove/SKILL.md").read_text(encoding="utf-8")
    assert "sessiontrove --skill" in pointer


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["archive", "--help"],
        ["list", "--help"],
        ["search", "--help"],
        ["show", "--help"],
        ["stats", "--help"],
        ["schedule", "--help"],
        ["view", "--help"],
    ],
)
def test_progressive_help_exits_zero(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Each command exposes progressive ``--help`` without ``(default: None)``."""
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "sessiontrove" in out
    assert "(default: None)" not in out
    if argv == ["--help"]:
        assert "Examples:" not in out
    else:
        assert "Examples:" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["unknown-command"],
        ["search"],
        ["show"],
        ["list", "--unknown-flag"],
        ["list", "--limit", "-1"],
        ["list", "--since", "not-a-date"],
        ["list", "--agent", "nonexistent"],
        ["list", "--archive", ""],
        ["list", "--archive", "   "],
        ["list", "--project", ""],
        ["list", "--since", ""],
        ["list", "--from", ""],
        ["list", "--agent", ""],
        ["archive", "--archive", ""],
        ["archive", "--machine", ""],
        ["search", ""],
        ["search", "   "],
        ["show", ""],
        ["show", "abc", "--turns", ""],
        ["show", "abc", "--turns", "15-12"],
        ["show", "abc", "--last", "0"],
        ["show", "abc", "--last", "-2"],
        ["show", "abc", "--last", "None"],
        ["show", "abc", "--turns", "1-3", "--last", "2"],
        ["show", "abc", "--match", ""],
        ["show", "abc", "--match", "   "],
        ["show", "abc", "--from", ""],
        ["show", "abc", "--max-chars", "-5"],
        ["stats", "--by", "invalid"],
        ["stats", "--limit", "-1"],
        ["view", "--port", "70000"],
    ],
)
def test_wrong_usage_exits_with_code_two(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid subcommands, missing args, or wrong option values exit with 2."""
    archive = tmp_path / "arc"
    archive.mkdir()
    monkeypatch.setenv("SESSIONTROVE_ARCHIVE", str(archive))
    assert main(argv) == 2


def test_empty_archive_env_var_exits_two_and_does_not_touch_cwd(
    tmp_path: Path,
    session_harness: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Empty ``SESSIONTROVE_ARCHIVE`` or ``--archive ""`` exits 2 without writing."""
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("SESSIONTROVE_ARCHIVE", "")

    assert main(["archive", "--machine", "m"]) == 2
    assert "SESSIONTROVE_ARCHIVE" in capsys.readouterr().err
    assert list(cwd.iterdir()) == []

    monkeypatch.delenv("SESSIONTROVE_ARCHIVE")
    assert main(["archive", "--archive", "", "--machine", "m"]) == 2
    assert "--archive must not be empty" in capsys.readouterr().err
    assert list(cwd.iterdir()) == []


def test_literal_none_is_preserved_for_all_string_and_path_options(
    tmp_path: Path,
    session_harness: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Passing ``None`` to path or text flags keeps the literal string ``'None'``."""
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    other = tmp_path / "other"
    monkeypatch.setenv("SESSIONTROVE_ARCHIVE", str(other))

    assert main(["archive", "--archive", "None", "--machine", "None"]) == 0
    assert (cwd / "None/None/pi/sessions/session.jsonl").is_file()
    assert not other.exists()

    parsed_search = parse_command(["search", "None", "--project", "None"])
    assert isinstance(parsed_search, SearchCommand)
    assert parsed_search.text == ("None",)
    assert parsed_search.project == "None"

    parsed_show = parse_command(["show", "None", "--match", "None"])
    assert isinstance(parsed_show, ShowCommand)
    assert parsed_show.id == "None"
    assert parsed_show.match == "None"


def test_archive_copies_sessions_and_reports_updates(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The archive command copies sessions and prints one line per harness."""
    destination = tmp_path / "archive"

    assert (
        main(["archive", "--archive", str(destination), "--machine", "macbookpro-m4"])
        == 0
    )
    assert capsys.readouterr().out == (
        f"archive: {destination}/macbookpro-m4\npi: 1 files updated\n"
    )
    archived = destination / "macbookpro-m4/pi/sessions/session.jsonl"
    assert archived.read_text() == "conversation"


def test_archive_uses_env_var_when_flag_omitted(
    tmp_path: Path, session_harness: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``SESSIONTROVE_ARCHIVE`` sets the archive path when ``--archive`` is omitted."""
    destination = tmp_path / "env-archive"
    monkeypatch.setenv("SESSIONTROVE_ARCHIVE", str(destination))

    assert main(["archive", "--machine", "m"]) == 0
    assert (destination / "m/pi/sessions/session.jsonl").is_file()


def test_machine_defaults_to_the_hostname(
    tmp_path: Path, session_harness: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``--machine`` the hostname without its domain names the directory."""
    monkeypatch.setattr("socket.gethostname", lambda: "workstation.example.org")
    destination = tmp_path / "archive"

    assert main(["archive", "--archive", str(destination)]) == 0
    assert (destination / "workstation/pi/sessions/session.jsonl").is_file()


def test_hostname_reuses_a_machine_directory_in_another_case(
    tmp_path: Path,
    session_harness: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One computer keeps one directory, also when the archive is a symlink."""
    monkeypatch.setattr("socket.gethostname", lambda: "WorkStation")
    destination = tmp_path / "archive"
    (destination / "workstation").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(destination)

    assert main(["archive", "--archive", str(link)]) == 0
    assert [path.name for path in destination.iterdir()] == ["workstation"]
    [first_line, *_] = capsys.readouterr().out.splitlines()
    assert first_line.endswith("/archive/workstation")


def test_unusable_hostname_asks_for_a_machine_name(
    tmp_path: Path,
    session_harness: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A hostname that is not a safe directory name fails with a hint."""
    monkeypatch.setattr("socket.gethostname", lambda: "my laptop")

    assert main(["archive", "--archive", str(tmp_path / "archive")]) == 1
    assert "Pass a name with --machine" in capsys.readouterr().err


def test_dry_run_reports_and_writes_nothing(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--dry-run`` prints the files to update and creates no archive."""
    destination = tmp_path / "archive"

    assert (
        main(["archive", "--archive", str(destination), "--machine", "m", "--dry-run"])
        == 0
    )
    assert "pi: 1 files to update\n" in capsys.readouterr().out
    assert not destination.exists()


def test_unknown_agent_filter_fails(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--agent`` with an unknown name exits with 2 and names the agents."""
    arguments = [
        "archive",
        "--archive",
        str(tmp_path / "archive"),
        "--agent",
        "cursor",
    ]

    assert main(arguments) == 2
    assert capsys.readouterr().err == (
        "error: unknown agent: cursor. Available agents: pi.\n"
    )


def test_failed_file_gives_exit_code_1_after_the_other_files(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that cannot be read is printed as an error and the run exits with 1."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    locked = session_harness.with_name("locked.jsonl")
    locked.write_text("conversation", encoding="utf-8")
    os.chmod(locked, 0o000)

    assert (
        main(["archive", "--archive", str(tmp_path / "archive"), "--machine", "m"]) == 1
    )

    captured = capsys.readouterr()
    assert captured.err == f"error: pi: {locked}: Permission denied\n"
    assert "pi: 1 files updated\n" in captured.out


def test_failures_alone_do_not_claim_that_no_sessions_exist(
    tmp_path: Path, session_harness: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the only source cannot be read, the error names that source."""
    if os.geteuid() == 0:
        pytest.skip("root can read every file")
    os.chmod(session_harness.parent.parent, 0o000)

    try:
        code = main(
            ["archive", "--archive", str(tmp_path / "archive"), "--machine", "m"]
        )
    finally:
        os.chmod(session_harness.parent.parent, 0o700)

    assert code == 1
    assert capsys.readouterr().err == (
        f"error: pi: {session_harness.parent}: Permission denied\n"
    )


def test_fails_when_no_harness_has_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command exits with 1 and an error when nothing can be archived."""
    monkeypatch.setattr("sessiontrove.cmd_archive.load_harnesses", lambda: ())

    assert (
        main(["archive", "--archive", str(tmp_path / "archive"), "--machine", "m"]) == 1
    )
    assert "no supported session stores found" in capsys.readouterr().err


def test_view_command_serves_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The view command passes the directory, port, and browser flag to the server."""
    calls: dict[str, tuple[Path, int, bool]] = {}

    def fake_serve(root: Path, port: int, *, open_browser: bool) -> int:
        calls["args"] = (root, port, open_browser)
        return 0

    monkeypatch.setattr("sessiontrove.cmd_view.serve", fake_serve)

    assert (
        main(["view", "--archive", str(tmp_path), "--port", "8123", "--no-browser"])
        == 0
    )
    assert calls["args"] == (tmp_path, 8123, False)


def test_view_command_requires_an_existing_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing archive directory exits with 1 and names ``sessiontrove archive``."""
    assert main(["view", "--archive", str(tmp_path / "missing")]) == 1
    assert "sessiontrove archive" in capsys.readouterr().err


def test_termination_signal_becomes_an_exit(
    tmp_path: Path, session_harness: Path
) -> None:
    """SIGTERM raises ``SystemExit``, so temporary files are cleaned up."""
    previous = signal.getsignal(signal.SIGTERM)
    try:
        main(
            [
                "archive",
                "--archive",
                str(tmp_path / "archive"),
                "--machine",
                "m",
                "--dry-run",
            ]
        )
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        with pytest.raises(SystemExit) as exit_info:
            handler(signal.SIGTERM, None)
        assert exit_info.value.code == 128 + signal.SIGTERM
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_prints_previous_versions_kept_only_when_nonzero(
    tmp_path: Path,
    session_harness: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kept versions are printed with singular and plural nouns, omitted for zero."""
    destination = tmp_path / "archive"
    second = session_harness.with_name("second.jsonl")
    second.write_text("long second conversation", encoding="utf-8")

    assert main(["archive", "--archive", str(destination), "--machine", "m"]) == 0
    assert capsys.readouterr().out == (
        f"archive: {destination}/m\npi: 2 files updated\n"
    )

    session_harness.write_text("short", encoding="utf-8")
    assert main(["archive", "--archive", str(destination), "--machine", "m"]) == 0
    assert capsys.readouterr().out == (
        f"archive: {destination}/m\npi: 1 files updated, 1 previous version kept\n"
    )

    session_harness.write_text("s", encoding="utf-8")
    second.write_text("s", encoding="utf-8")
    assert main(["archive", "--archive", str(destination), "--machine", "m"]) == 0
    assert capsys.readouterr().out == (
        f"archive: {destination}/m\npi: 2 files updated, 2 previous versions kept\n"
    )


def test_locked_machine_dir_exits_with_error_and_changes_nothing(
    tmp_path: Path,
    session_harness: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A concurrent run against a locked machine directory exits 1 without writing."""
    destination = tmp_path / "archive"
    machine_dir = destination / "m"

    with ArchiveWriter(machine_dir):
        code = main(["archive", "--archive", str(destination), "--machine", "m"])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "locked" in captured.err
    assert not (machine_dir / "pi").exists()


def test_closed_pipe_exits_quietly() -> None:
    """Piping output into a reader that closes early exits cleanly without traceback."""
    executable = Path(sys.executable).with_name("sessiontrove")
    command = (
        [str(executable), "--skill"]
        if executable.is_file()
        else [sys.executable, "-m", "sessiontrove.cli", "--skill"]
    )
    proc = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    proc.stdout.readline()
    proc.stdout.close()
    stderr = proc.stderr.read()
    proc.stderr.close()
    code = proc.wait(timeout=5)
    assert code == 0
    assert stderr == ""


def test_every_command_in_skill_readme_and_help_examples_parses() -> None:
    """Every ``sessiontrove`` command in skill, README, and help text is accepted."""
    sources: list[tuple[str, str]] = [
        ("skill.md", read_skill_text()),
        (
            "skills/sessiontrove/SKILL.md",
            (_REPO_ROOT / "skills/sessiontrove/SKILL.md").read_text(encoding="utf-8"),
        ),
        ("README.md", (_REPO_ROOT / "README.md").read_text(encoding="utf-8")),
        *[(f"help:{name}", text) for name, text in SUBCOMMAND_DESCRIPTIONS.items()],
    ]
    checked = 0
    for label, text in sources:
        for tokens in _extract_cli_invocations(text):
            _assert_valid_invocation(tokens, label)
            checked += 1
    assert checked >= 20


def _extract_cli_invocations(text: str) -> list[list[str]]:
    """Extract ``sessiontrove ...`` command invocations from markdown or help text."""
    invocations: list[list[str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("sessiontrove") and not stripped.startswith(
            "sessiontrove:"
        ):
            invocations.append(shlex.split(stripped))
            continue
        for match in re.finditer(r"`(sessiontrove(?:\s+[^`]+)?)`", raw_line):
            snippet = match.group(1).strip()
            if "..." in snippet or "<command>" in snippet:
                continue
            invocations.append(shlex.split(snippet))
    return invocations


def _assert_valid_invocation(tokens: list[str], source: str) -> None:
    """Verify that ``tokens`` (starting with ``sessiontrove``) parse cleanly."""
    assert tokens and tokens[0] == "sessiontrove", f"bad command in {source}: {tokens}"
    args = tokens[1:]
    if not args or args in (["--version"], ["--skill"]):
        return
    try:
        parse_command(args)
    except SystemExit as exc:
        if exc.code != 0:
            pytest.fail(f"parser rejected command from {source}: {tokens!r}")
