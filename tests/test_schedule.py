"""Tests for ``sessiontrove schedule`` and the files of the system schedulers."""

from __future__ import annotations

import os
import plistlib
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove import schedule
from sessiontrove.cli import main
from sessiontrove.harness import Harness, Host
from sessiontrove.registry import load_harnesses
from sessiontrove.schedule import (
    LaunchdScheduler,
    ScheduledBackup,
    Scheduler,
    SystemdScheduler,
    collect_environ,
    find_program,
    select_scheduler,
)

BACKUP = ScheduledBackup(
    command=(
        "/opt/my tools/bin/sessiontrove",
        "archive",
        "--archive",
        '/data/100% of $HOME "quoted" back\\slash',
        "--machine",
        "laptop",
    ),
    environ={"CODEX_HOME": '/data/50% "codex"'},
)


class _FakeSystem:
    """Stands in for ``launchctl`` and ``systemctl``."""

    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.is_active = False
        self.refuses = False

    def run(self, *command: str) -> None:
        self.commands.append(command)
        if command[1] == "print" or "is-active" in command:
            if not self.is_active:
                raise OSError("not found")
        elif command[1] == "bootstrap" or "enable" in command:
            if self.refuses:
                raise OSError("refused")
            self.is_active = True
        elif command[1] == "bootout" or "disable" in command:
            self.is_active = False


@pytest.fixture
def system(monkeypatch: pytest.MonkeyPatch) -> _FakeSystem:
    """Replace the commands of the operating system."""
    fake = _FakeSystem()
    monkeypatch.setattr(schedule, "_run", fake.run)
    return fake


@pytest.mark.parametrize("make", [LaunchdScheduler, SystemdScheduler])
def test_schedule_returns_the_command_until_it_is_turned_off(
    tmp_path: Path, system: _FakeSystem, make: Callable[[Path], Scheduler]
) -> None:
    """Paths with special characters survive, and nothing is left behind."""
    scheduler = make(tmp_path)
    assert scheduler.read_command() is None
    scheduler.turn_on(BACKUP)
    scheduler.turn_on(BACKUP)
    assert scheduler.read_command() == BACKUP.command
    scheduler.turn_off()
    scheduler.turn_off()
    assert scheduler.read_command() is None
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_launchd_job_runs_at_login_and_twice_a_month(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """A login makes up for dates on which the computer was off."""
    LaunchdScheduler(tmp_path).turn_on(BACKUP)
    [path] = (tmp_path / "Library/LaunchAgents").iterdir()
    job = plistlib.loads(path.read_bytes())
    assert job["RunAtLoad"] is True
    assert "KeepAlive" not in job
    assert [entry["Day"] for entry in job["StartCalendarInterval"]] == [1, 15]
    assert job["EnvironmentVariables"] == BACKUP.environ


def test_refused_launchd_job_leaves_no_file(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """A job that failed to start must not appear at the next login."""
    system.refuses = True
    with pytest.raises(OSError, match="refused"):
        LaunchdScheduler(tmp_path).turn_on(BACKUP)
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_systemd_units_escape_values_and_make_up_for_missed_dates(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """``%`` and ``$`` have a meaning of their own in a unit."""
    SystemdScheduler(tmp_path).turn_on(BACKUP)
    units = tmp_path / "systemd/user"
    timer = (units / "sessiontrove-archive.timer").read_text()
    service = (units / "sessiontrove-archive.service").read_text()
    assert "OnCalendar=*-*-01,15 12:00:00\n" in timer
    assert "Persistent=true\n" in timer
    assert r'"/data/100%% of $$HOME \"quoted\" back\\slash"' in service
    assert r'Environment="CODEX_HOME=/data/50%% \"codex\""' in service


def test_systemd_refuses_a_line_break(tmp_path: Path, system: _FakeSystem) -> None:
    """A path cannot add a setting to the unit."""
    backup = ScheduledBackup(command=("/bin/x", "archive\nExecStartPre=/bin/y"))
    with pytest.raises(ValueError, match="line break"):
        SystemdScheduler(tmp_path).turn_on(backup)
    assert system.commands == []


def test_only_variables_that_harnesses_read_are_stored(tmp_path: Path) -> None:
    """The job gets the data directories and no secrets."""
    environ = {"CODEX_HOME": "/c", "PI_CODING_AGENT_DIR": "/p", "API_KEY": "secret"}
    host = Host(home=tmp_path, environ=environ, platform="linux")
    assert collect_environ(load_harnesses(), host) == {
        "CODEX_HOME": "/c",
        "PI_CODING_AGENT_DIR": "/p",
    }


class _UnreadableHarness(Harness):
    """Harness whose data cannot be listed."""

    name = "unreadable"

    def sources(self, host: Host) -> tuple[()]:
        host.environ.get("DATA")
        raise OSError("unreadable")


def test_unreadable_harness_does_not_stop_the_schedule(tmp_path: Path) -> None:
    """The backup reports such a harness itself."""
    host = Host(home=tmp_path, environ={"DATA": "/d"})
    assert collect_environ((_UnreadableHarness(),), host) == {"DATA": "/d"}


def test_program_must_be_installed(tmp_path: Path) -> None:
    """A program that uvx keeps in its cache can disappear."""
    for prefix in (tmp_path / "tools/sessiontrove", tmp_path / "uv/archive-v0/abc"):
        (prefix / "bin").mkdir(parents=True)
        (prefix / "bin/sessiontrove").touch()
    program = find_program(tmp_path / "tools/sessiontrove")
    assert program == tmp_path / "tools/sessiontrove/bin/sessiontrove"
    for prefix in (tmp_path / "uv/archive-v0/abc", tmp_path / "empty"):
        with pytest.raises(ValueError, match="uv tool install sessiontrove"):
            find_program(prefix)


def test_other_systems_are_not_supported(tmp_path: Path) -> None:
    """The error names the system and the command to schedule by hand."""
    with pytest.raises(ValueError, match=r"not 'win32'.*sessiontrove archive"):
        select_scheduler(Host(home=tmp_path, platform="win32"))


def test_schedule_command_stores_absolute_paths_and_reports_the_state(
    tmp_path: Path,
    system: _FakeSystem,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``on`` resolves everything that depends on the current shell."""
    scheduler = SystemdScheduler(tmp_path / "config")
    monkeypatch.setattr(
        "sessiontrove.cmd_schedule.select_scheduler", lambda _: scheduler
    )
    monkeypatch.chdir(tmp_path)

    assert main(["schedule"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"
    assert main(["schedule", "on", "--archive", "arc", "--machine", "m"]) == 0
    printed = capsys.readouterr().out
    assert f"archive: {tmp_path / 'arc/m'}\nlast backup: none yet\n" in printed
    command = scheduler.read_command()
    assert command is not None
    assert Path(command[0]).is_absolute()
    assert command[1:] == ("archive", "--archive", f"{tmp_path}/arc", "--machine", "m")

    (tmp_path / "arc/m").mkdir(parents=True)
    os.utime(tmp_path / "arc/m", (1_797_000_000, 1_797_000_000))
    assert main(["schedule", "status"]) == 0
    assert "last backup: 2026-12-1" in capsys.readouterr().out
    assert main(["schedule", "off"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"


@pytest.mark.parametrize("option", ["--archive", "--machine"])
def test_options_without_effect_are_refused(
    system: _FakeSystem, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    """``status`` and ``off`` always use the stored values."""
    assert main(["schedule", "status", option, "x"]) == 2
    assert "work only with 'schedule on'" in capsys.readouterr().err
    assert system.commands == []


@pytest.mark.skipif(
    "SESSIONTROVE_TEST_SCHEDULER" not in os.environ,
    reason="changes the scheduler of the user, so it runs only on test machines",
)
def test_real_scheduler_runs_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The system starts a backup that finds data through a stored variable."""
    session = tmp_path / "my codex/sessions/rollout-a.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text('{"type": "session_meta", "payload": {"id": "a"}}\n')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "my codex"))
    archive = tmp_path / "100% archive"
    copy = archive / "m/codex/sessions/rollout-a.jsonl"
    try:
        for _ in range(2):
            arguments = ["schedule", "on", "--archive", str(archive), "--machine", "m"]
            assert main(arguments) == 0, capsys.readouterr().err
        deadline = time.monotonic() + 30
        while not copy.is_file() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert copy.read_bytes() == session.read_bytes()
        assert main(["schedule"]) == 0
        assert f"archive: {archive / 'm'}" in capsys.readouterr().out
    finally:
        assert main(["schedule", "off"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"
    assert main(["schedule"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"
