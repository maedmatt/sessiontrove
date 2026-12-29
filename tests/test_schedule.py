"""Tests for ``sessiontrove schedule`` and the files of the system schedulers."""

from __future__ import annotations

import os
import plistlib
import pwd
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from sessiontrove import schedule
from sessiontrove.cli import main
from sessiontrove.harness import Harness, Host
from sessiontrove.private_files import mark_backup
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

TIMER = "sessiontrove-archive.timer"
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
        self.properties: dict[str, str] = {}
        self.is_active = False
        self.is_enabled = False
        self.is_available = True
        self.refuses = False

    def run(self, *command: str) -> str:
        self.commands.append(command)
        if not self.is_available:
            raise OSError("no manager")
        if "show" in command:
            [name] = [word for word in command if word.startswith("--property=")]
            return self.properties.get(name.removeprefix("--property="), "") + "\n"
        is_job = command[1] == "print" and command[-1].count("/") == 2
        if (is_job or "is-active" in command) and not self.is_active:
            raise OSError("not found")
        if "is-enabled" in command and not self.is_enabled:
            raise OSError("disabled")
        if self.refuses and ("bootstrap" in command or "enable" in command):
            raise OSError("refused")
        if "enable" in command or "disable" in command:
            self.is_enabled = "enable" in command
        if {"bootstrap", "--now"} & set(command) or command[2:] == ("start", TIMER):
            self.is_active = True
        elif "bootout" in command or "stop" in command:
            self.is_active = False
        return ""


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
    assert job["EnvironmentVariables"].items() >= BACKUP.environ.items()


def _read_files(directory: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}


@pytest.mark.parametrize("make", [LaunchdScheduler, SystemdScheduler])
@pytest.mark.parametrize("failure", ["refuses", "is_available"])
def test_failed_change_keeps_what_was_there(
    tmp_path: Path,
    system: _FakeSystem,
    make: Callable[[Path], Scheduler],
    failure: str,
) -> None:
    """A refusal leaves no file of a first schedule and all of an earlier one."""
    scheduler = make(tmp_path)
    broken = failure == "refuses"
    setattr(system, failure, broken)
    with pytest.raises(OSError, match=r"refused|not available"):
        scheduler.turn_on(BACKUP)
    assert _read_files(tmp_path) == {}

    setattr(system, failure, not broken)
    scheduler.turn_on(BACKUP)
    before = _read_files(tmp_path)
    setattr(system, failure, broken)
    with pytest.raises(OSError, match=r"refused|not available"):
        scheduler.turn_on(ScheduledBackup(command=("/other", "archive")))
    assert _read_files(tmp_path) == before
    # launchd has to unload the old job before it can refuse the new one.
    assert system.is_active or (broken and make is LaunchdScheduler)


@pytest.mark.parametrize("make", [LaunchdScheduler, SystemdScheduler])
@pytest.mark.parametrize("was_active", [False, True])
@pytest.mark.parametrize("was_enabled", [False, True])
def test_failed_change_returns_to_the_earlier_state(
    tmp_path: Path,
    system: _FakeSystem,
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[Path], Scheduler],
    was_active: bool,
    was_enabled: bool,
) -> None:
    """The last step fails once, after the new schedule became active."""
    scheduler = make(tmp_path)
    scheduler.turn_on(BACKUP)
    system.is_active, system.is_enabled = was_active, was_enabled
    failures = iter([True])

    def fail_once(*command: str) -> str:
        is_last_step = "bootstrap" in command or "--no-block" in command
        if is_last_step and next(failures, False):
            raise OSError("refused")
        return system.run(*command)

    monkeypatch.setattr(schedule, "_run", fail_once)
    with pytest.raises(OSError, match="refused"):
        scheduler.turn_on(ScheduledBackup(command=("/other", "archive")))
    assert (system.is_active, system.is_enabled) == (was_active, was_enabled)
    system.is_active = True
    assert scheduler.read_command() == BACKUP.command


@pytest.mark.parametrize("make", [LaunchdScheduler, SystemdScheduler])
def test_full_disk_changes_no_file(
    tmp_path: Path,
    system: _FakeSystem,
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[Path], Scheduler],
) -> None:
    """The new content and the copies of the old one are written first."""
    scheduler = make(tmp_path)
    scheduler.turn_on(BACKUP)
    before = _read_files(tmp_path)

    def fail(*_: object) -> None:
        raise OSError("no space")

    monkeypatch.setattr("sessiontrove.schedule.shutil.copy2", fail)
    with pytest.raises(OSError, match="no space"):
        scheduler.turn_on(ScheduledBackup(command=("/other", "archive")))
    assert _read_files(tmp_path) == before
    assert system.is_active


@pytest.mark.parametrize("make", [LaunchdScheduler, SystemdScheduler])
def test_only_the_owner_can_edit_the_files(
    tmp_path: Path, system: _FakeSystem, make: Callable[[Path], Scheduler]
) -> None:
    """They hold a command that runs as the user."""
    tmp_path.chmod(0o755)
    previous = os.umask(0o002)
    try:
        make(tmp_path).turn_on(BACKUP)
    finally:
        os.umask(previous)
    for path in tmp_path.rglob("*"):
        assert path.stat().st_mode & 0o777 == (0o700 if path.is_dir() else 0o600)
    assert tmp_path.stat().st_mode & 0o777 == 0o755


def test_systemd_link_without_a_timer_is_disabled(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """A second ``off`` finishes what a failed first one left behind."""
    scheduler = SystemdScheduler(tmp_path)
    scheduler.turn_on(BACKUP)
    timer = tmp_path / "systemd/user" / TIMER
    link = timer.parent / "timers.target.wants" / TIMER
    link.parent.mkdir()
    link.symlink_to(timer)
    timer.unlink()
    system.is_active = False
    scheduler.turn_off()
    assert not system.is_enabled
    assert any("clean" in command for command in system.commands)


def test_foreign_plist_with_our_variable_is_kept(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """Only the label and the value together mark a file as ours."""
    path = tmp_path / "Library/LaunchAgents/io.github.maedmatt.sessiontrove.plist"
    path.parent.mkdir(parents=True)
    scheduler = LaunchdScheduler(tmp_path)
    for label, value in (("local.job", "1"), (path.stem, "0")):
        environ = {"SESSIONTROVE_SCHEDULE": value}
        content = plistlib.dumps({"Label": label, "EnvironmentVariables": environ})
        path.write_bytes(content)
        for change in (lambda: scheduler.turn_on(BACKUP), scheduler.turn_off):
            with pytest.raises(OSError, match="not written by sessiontrove"):
                change()
        assert path.read_bytes() == content


def test_systemd_reports_that_a_timer_cannot_be_disabled(
    tmp_path: Path, system: _FakeSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files stay, so that ``off`` can run again."""
    scheduler = SystemdScheduler(tmp_path)
    scheduler.turn_on(BACKUP)
    before = _read_files(tmp_path)

    def refuse_disable(*command: str) -> str:
        if "disable" in command:
            raise OSError("cannot disable")
        return system.run(*command)

    monkeypatch.setattr(schedule, "_run", refuse_disable)
    with pytest.raises(OSError, match="cannot disable"):
        scheduler.turn_off()
    assert _read_files(tmp_path) == before


def test_a_schedule_that_cannot_return_is_reported(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """The error must not hide that no backup will run."""
    scheduler = LaunchdScheduler(tmp_path)
    scheduler.turn_on(BACKUP)
    system.refuses = True
    with pytest.raises(OSError, match="earlier schedule may not be active"):
        scheduler.turn_on(BACKUP)


def test_systemd_timer_without_its_file_is_stopped(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """systemd keeps a timer active after its file was deleted."""
    scheduler = SystemdScheduler(tmp_path)
    scheduler.turn_on(BACKUP)
    (tmp_path / "systemd/user/sessiontrove-archive.timer").unlink()
    scheduler.turn_off()
    assert not system.is_active


@pytest.mark.parametrize("make", [LaunchdScheduler, SystemdScheduler])
@pytest.mark.parametrize("is_link", [False, True])
def test_files_of_the_user_are_never_changed(
    tmp_path: Path,
    system: _FakeSystem,
    make: Callable[[Path], Scheduler],
    is_link: bool,
) -> None:
    """A file with the same name, or the target of a link, stays as it is."""
    scheduler = make(tmp_path / "home")
    scheduler.turn_on(BACKUP)
    for path in _read_files(tmp_path / "home"):
        original = path.read_bytes()
        content = original if is_link else b"# SESSIONTROVE_SCHEDULE_DISABLED=1\n"
        path.unlink()
        target = tmp_path / "target" if is_link else path
        target.write_bytes(content)
        if is_link:
            path.symlink_to(target)
        for change in (lambda: scheduler.turn_on(BACKUP), scheduler.turn_off):
            with pytest.raises(OSError, match="not written by sessiontrove"):
                change()
        assert target.read_bytes() == content
        assert path.is_symlink() == is_link
        path.unlink()
        path.write_bytes(original)


def test_systemd_reports_a_schedule_in_another_directory(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """A changed ``XDG_CONFIG_HOME`` must not make an active timer look off."""
    system.properties["FragmentPath"] = "/old/sessiontrove-archive.timer"
    scheduler = SystemdScheduler(tmp_path)
    for call in (scheduler.read_command, scheduler.turn_off):
        with pytest.raises(OSError, match="the schedule is in /old/"):
            call()


def test_systemd_does_not_change_a_running_backup(
    tmp_path: Path, system: _FakeSystem
) -> None:
    """systemd would join the new start with the old run and its old archive."""
    system.properties["ActiveState"] = "activating"
    with pytest.raises(OSError, match="is running"):
        SystemdScheduler(tmp_path).turn_on(BACKUP)
    assert _read_files(tmp_path) == {}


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


def test_only_variables_that_harnesses_read_are_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job gets absolute data directories, empty defaults, and no secrets."""
    monkeypatch.chdir(tmp_path)
    environ = {"CODEX_HOME": "c", "PI_CODING_AGENT_DIR": "~/p", "API_KEY": "secret"}
    environ["GROK_HOME"] = "~team"
    host = Host(home=tmp_path, environ=environ, platform="linux")
    stored = collect_environ(load_harnesses(), host)
    assert stored["CODEX_HOME"] == str(tmp_path / "c")
    assert stored["PI_CODING_AGENT_DIR"] == "~/p"
    assert stored["GROK_HOME"] == str(tmp_path / "~team")
    assert stored["CLAUDE_CONFIG_DIR"] == ""
    assert "API_KEY" not in stored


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
        (prefix / "bin/sessiontrove").touch(mode=0o755)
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
    assert f"archive: {tmp_path / 'arc/m'}\nlast complete backup: none yet\n" in printed
    command = scheduler.read_command()
    assert command is not None
    assert Path(command[0]).is_absolute()
    assert command[1:] == ("archive", "--archive", f"{tmp_path}/arc", "--machine", "m")

    (tmp_path / "arc/m").mkdir(parents=True)
    mark_backup(tmp_path / "arc/m")
    os.utime(tmp_path / "arc/m/.last-backup", (1_797_000_000, 1_797_000_000))
    assert main(["schedule", "status"]) == 0
    printed = capsys.readouterr().out
    assert "last complete backup: 2026-12-1" in printed
    assert "problem" not in printed
    monkeypatch.setattr("sessiontrove.cmd_schedule.is_program", lambda path: False)
    assert main(["schedule"]) == 0
    assert "is missing, so no backup can run" in capsys.readouterr().out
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
    os.environ.get("SESSIONTROVE_TEST_SCHEDULER") != "1"
    or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted",
    reason="changes the scheduler of the user, so it runs only on test machines",
)
def test_real_scheduler_runs_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The system starts a backup that finds data through a stored variable."""
    # The system reads its jobs from the real home directory.
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    monkeypatch.setenv("HOME", str(home))
    for directory in ("Library/LaunchAgents", ".config/systemd/user"):
        assert list((home / directory).glob("*sessiontrove*")) == []
    assert main(["schedule"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"
    session = tmp_path / "my codex/sessions/rollout-a.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text('{"type": "session_meta", "payload": {"id": "a"}}\n')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "my codex"))
    try:
        for name in ("100% first", "$HOME second"):
            machine_dir = tmp_path / name / "m"
            arguments = ["schedule", "on", "--archive", str(machine_dir.parent)]
            _wait_until(lambda argv=arguments: main([*argv, "--machine", "m"]) == 0)
            marker = machine_dir / ".last-backup"
            _wait_until(marker.is_file)
            copy = machine_dir / "codex/sessions/rollout-a.jsonl"
            assert copy.read_bytes() == session.read_bytes()
            capsys.readouterr()
            assert main(["schedule"]) == 0
            assert f"archive: {machine_dir}\n" in capsys.readouterr().out
    finally:
        assert main(["schedule", "off"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"
    assert main(["schedule"]) == 0
    assert capsys.readouterr().out == "schedule: off\n"


def _wait_until(is_done: Callable[[], bool], timeout_s: float = 30.0) -> None:
    """Call ``is_done`` until it returns True, or fail after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while not is_done():
        assert time.monotonic() < deadline, "the scheduler took too long"
        time.sleep(0.2)
