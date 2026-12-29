"""Files and commands that make the operating system run a backup by itself."""

from __future__ import annotations

import os
import plistlib
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from xml.parsers.expat import ExpatError

from sessiontrove.harness import Harness, Host
from sessiontrove.private_files import lock_machine_dir, unlock_machine_dir

SCHEDULE_DAYS = (1, 15)
SCHEDULE_HOUR = 12

_LAUNCHD_LABEL = "io.github.maedmatt.sessiontrove"
_SYSTEMD_NAME = "sessiontrove-archive"
_UNLOAD_TIMEOUT_S = 10.0
# Marks the files of the scheduled job as written by sessiontrove.
_OWNER_VARIABLE = "SESSIONTROVE_SCHEDULE"
_OWNER_COMMENT = f"# {_OWNER_VARIABLE}=1"
# Directories in which uvx keeps environments that uv may delete at any time.
_UV_CACHE_DIR_RE = re.compile(r"(archive|builds|environments)-v\d+")


@dataclass(frozen=True, kw_only=True)
class ScheduledBackup:
    """The command that the operating system runs, with its environment."""

    command: tuple[str, ...]
    """Absolute path of the program, followed by its arguments."""

    environ: Mapping[str, str] = field(default_factory=dict)
    """Variables that move the data of a harness. A scheduled job gets no others."""


class Scheduler(ABC):
    """The part of the operating system that starts programs at set times."""

    extra_runs: str
    """When a backup runs besides the scheduled dates."""

    log: str
    """Where the output of the scheduled backups goes."""

    @abstractmethod
    def turn_on(self, backup: ScheduledBackup) -> None:
        """Install ``backup``, replace an earlier one, and start a first run.

        Raises:
          OSError: A file cannot be written, or the system refuses the job.
        """

    @abstractmethod
    def turn_off(self) -> None:
        """Remove the scheduled backup, if there is one.

        Raises:
          OSError: A file cannot be deleted, or the system refuses.
        """

    @abstractmethod
    def read_command(self) -> tuple[str, ...] | None:
        """Return the command of the active schedule, or None when it is off.

        Raises:
          OSError: The system cannot be asked, or the files cannot be read.
        """


class LaunchdScheduler(Scheduler):
    """A launch agent of the user on macOS."""

    extra_runs = "at every login"

    def __init__(self, home: Path) -> None:
        """Use the launch agent directory of the user with this ``home``."""
        self._plist = home / f"Library/LaunchAgents/{_LAUNCHD_LABEL}.plist"
        self._domain = f"gui/{os.getuid()}"
        self._service = f"{self._domain}/{_LAUNCHD_LABEL}"
        self.log = str(home / "Library/Logs/sessiontrove.log")

    def turn_on(self, backup: ScheduledBackup) -> None:
        self._check_manager()
        files = {self._plist: self._build_plist(backup)}
        with _lock(self._plist.parent):
            restore = self._load if self._is_loaded() else self._unload
            with _change_files(files, restore):
                self._unload()
                self._load()

    def turn_off(self) -> None:
        self._check_manager()
        with _lock(self._plist.parent):
            _check_owned(self._plist)
            self._unload()
            self._plist.unlink(missing_ok=True)

    def read_command(self) -> tuple[str, ...] | None:
        self._check_manager()
        if not self._is_loaded():
            return None
        _check_owned(self._plist)
        try:
            return tuple(plistlib.loads(self._plist.read_bytes())["ProgramArguments"])
        except (KeyError, TypeError, ValueError) as error:
            raise OSError(f"cannot read {self._plist}: {error!r}") from error

    # Private methods.

    def _build_plist(self, backup: ScheduledBackup) -> bytes:
        """Return the job description. ``launchd`` runs it late after sleep only.

        ``RunAtLoad`` covers dates on which the computer was off, and starts the
        first backup.
        """
        return plistlib.dumps(
            {
                "Label": _LAUNCHD_LABEL,
                "ProgramArguments": list(backup.command),
                "EnvironmentVariables": {**backup.environ, _OWNER_VARIABLE: "1"},
                "StartCalendarInterval": [
                    {"Day": day, "Hour": SCHEDULE_HOUR, "Minute": 0}
                    for day in SCHEDULE_DAYS
                ],
                "RunAtLoad": True,
                "ProcessType": "Background",
                "LowPriorityIO": True,
                "Umask": 0o077,
                "StandardOutPath": self.log,
                "StandardErrorPath": self.log,
            }
        )

    def _check_manager(self) -> None:
        """Raise :class:`OSError` in a session that cannot change launch agents."""
        if not _succeeds("launchctl", "print", self._domain):
            raise OSError(
                "launchd is not available for this user. "
                "Log in on the screen of this Mac first."
            )

    def _is_loaded(self) -> bool:
        """Return whether ``launchd`` knows the job."""
        return _succeeds("launchctl", "print", self._service)

    def _unload(self) -> None:
        """Remove the job from ``launchd`` and wait until it is gone."""
        if not self._is_loaded():
            return
        _run("launchctl", "bootout", self._service)
        deadline = time.monotonic() + _UNLOAD_TIMEOUT_S
        while self._is_loaded():
            if time.monotonic() > deadline:
                raise OSError(f"launchd did not remove {_LAUNCHD_LABEL}. Try again.")
            time.sleep(0.1)

    def _load(self) -> None:
        """Give the job to ``launchd``, unless it already has one."""
        if not self._is_loaded():
            _run("launchctl", "bootstrap", self._domain, str(self._plist))


class SystemdScheduler(Scheduler):
    """A timer of the user on Linux."""

    extra_runs = "after a missed date"
    log = f"journalctl --user -u {_SYSTEMD_NAME}"

    def __init__(self, config_dir: Path) -> None:
        """Use the unit directory below ``config_dir``, usually ``~/.config``."""
        units = config_dir / "systemd/user"
        self._service = units / f"{_SYSTEMD_NAME}.service"
        self._timer = units / f"{_SYSTEMD_NAME}.timer"
        self._timer_link = units / "timers.target.wants" / self._timer.name

    def turn_on(self, backup: ScheduledBackup) -> None:
        units = {
            self._service: _build_service(backup).encode(),
            self._timer: _build_timer().encode(),
        }
        self._check_manager()
        with _lock(self._timer.parent):
            # A start during a run would only join that run, with its old settings.
            if self._read_property("ActiveState", self._service) == "activating":
                raise OSError("a scheduled backup is running. Try again later.")
            restore = partial(
                self._restore,
                was_active=self._is_active(),
                was_enabled=self._is_enabled(),
            )
            with _change_files(units, restore):
                self._reload()
                _run("systemctl", "--user", "enable", "--now", self._timer.name)
                _run("systemctl", "--user", "start", "--no-block", self._service.name)

    def turn_off(self) -> None:
        self._check_manager()
        timer = self._timer.name
        with _lock(self._timer.parent):
            _check_owned(self._timer)
            _check_owned(self._service)
            has_timer = self._timer.exists() or self._timer_link.is_symlink()
            if has_timer or self._is_active():
                self._disable()
                # Older versions of systemd cannot delete the time of the last run.
                _succeeds("systemctl", "--user", "clean", "--what=state", timer)
            self._timer.unlink(missing_ok=True)
            self._service.unlink(missing_ok=True)
            self._reload()

    def read_command(self) -> tuple[str, ...] | None:
        self._check_manager()
        if not self._is_active():
            return None
        _check_owned(self._service)
        for line in self._service.read_text(encoding="utf-8").splitlines():
            if line.startswith("ExecStart="):
                command = line.removeprefix("ExecStart=").replace("%%", "%")
                program, *arguments = shlex.split(command)
                return program, *(word.replace("$$", "$") for word in arguments)
        raise OSError(f"{self._service} has no command")

    # Private methods.

    def _check_manager(self) -> None:
        """Raise :class:`OSError` when systemd is missing or uses other files."""
        try:
            loaded = self._read_property("FragmentPath", self._timer)
        except OSError as error:
            raise OSError(f"systemd is not available for this user: {error}") from error
        if loaded and os.path.realpath(loaded) != os.path.realpath(self._timer):
            raise OSError(
                f"the schedule is in {loaded}, not in {self._timer}. "
                "Use the same XDG_CONFIG_HOME as when it was turned on."
            )

    def _read_property(self, name: str, unit: Path) -> str:
        """Return a property of ``unit``, which is empty for an unknown unit."""
        option = f"--property={name}"
        return _run("systemctl", "--user", "show", "--value", option, unit.name).strip()

    def _is_active(self) -> bool:
        """Return whether systemd waits for the next date."""
        return _succeeds("systemctl", "--user", "is-active", self._timer.name)

    def _restore(self, *, was_active: bool, was_enabled: bool) -> None:
        """Return to the state before a change, once the old files are back."""
        if not was_active and not was_enabled:
            self._disable()
            return
        self._reload()
        # A command that would change nothing could still fail and do harm.
        if self._is_enabled() != was_enabled:
            action = "enable" if was_enabled else "disable"
            _run("systemctl", "--user", action, self._timer.name)
        if self._is_active() != was_active:
            action = "start" if was_active else "stop"
            _run("systemctl", "--user", action, self._timer.name)

    def _is_enabled(self) -> bool:
        """Return whether the timer starts at every login."""
        return _succeeds("systemctl", "--user", "is-enabled", self._timer.name)

    def _disable(self) -> None:
        """Stop the timer, also when its file is gone."""
        timer = self._timer.name
        if self._is_active():
            _run("systemctl", "--user", "stop", timer)
        try:
            _run("systemctl", "--user", "disable", timer)
        except OSError:
            # A missing file is an error, but systemd still deletes the link to it.
            if self._timer.exists() or self._timer_link.is_symlink():
                raise
        self._reload()

    def _reload(self) -> None:
        """Make systemd read the unit files again."""
        _run("systemctl", "--user", "daemon-reload")


@contextmanager
def _lock(directory: Path) -> Generator[None]:
    """Keep other runs from changing the schedule in ``directory`` meanwhile."""
    missing = [path for path in (directory, *directory.parents) if not path.exists()]
    for path in reversed(missing):
        # Whoever can write to a directory can replace the files in it.
        path.mkdir(mode=0o700, exist_ok=True)
    descriptor = lock_machine_dir(directory, None)
    try:
        yield
    finally:
        unlock_machine_dir(descriptor)


@contextmanager
def _change_files(
    files: Mapping[Path, bytes], restore: Callable[[], None]
) -> Generator[None]:
    """Write ``files`` for the block, and put the old ones back if it fails.

    ``restore`` then makes the system use the old files again. All content is
    written before the first file changes, because the disk can be full.

    Raises:
      OSError: A file belongs to someone else, or cannot be written.
    """
    for path in files:
        _check_owned(path)
    existing = {path for path in files if path.exists()}
    parent = next(iter(files)).parent
    with tempfile.TemporaryDirectory(dir=parent, prefix=".sessiontrove-") as name:
        new, old = Path(name, "new"), Path(name, "old")
        new.mkdir()
        old.mkdir()
        for path, content in files.items():
            (new / path.name).write_bytes(content)
            # Nobody else may edit a command that runs as this user.
            (new / path.name).chmod(0o600)
        for path in existing:
            shutil.copy2(path, old)
        try:
            for path in files:
                os.replace(new / path.name, path)
            yield
        except BaseException as error:
            for path in files:
                if path in existing:
                    os.replace(old / path.name, path)
                else:
                    path.unlink(missing_ok=True)
            try:
                restore()
            except OSError as second:
                raise OSError(
                    f"{error}. The earlier schedule may not be active: {second}. "
                    "Check it with 'sessiontrove schedule'."
                ) from error
            raise


def _check_owned(path: Path) -> None:
    """Raise :class:`OSError` when ``path`` holds something else than a schedule."""
    if not os.path.lexists(path):
        return
    is_file = path.is_file() and not path.is_symlink()
    if not is_file or not _is_owned(path.read_bytes()):
        raise OSError(f"{path} was not written by sessiontrove. Move it away first.")


def _is_owned(content: bytes) -> bool:
    """Return whether ``content`` is a unit or a plist from this module."""
    if content.startswith(f"{_OWNER_COMMENT}\n".encode()):
        return True
    try:
        job = plistlib.loads(content)
        environ = job["EnvironmentVariables"]
        return job["Label"] == _LAUNCHD_LABEL and environ[_OWNER_VARIABLE] == "1"
    except ExpatError, KeyError, TypeError, ValueError:
        return False


def select_scheduler(host: Host) -> Scheduler:
    """Return the scheduler of the operating system.

    Raises:
      ValueError: The system has neither ``launchd`` nor ``systemd``.
    """
    if host.platform == "darwin":
        return LaunchdScheduler(host.home)
    if host.platform == "linux":
        config = host.resolve_directory("XDG_CONFIG_HOME", host.home / ".config")
        return SystemdScheduler(config)
    raise ValueError(
        f"schedule supports macOS and Linux, not {host.platform!r}. "
        "Run 'sessiontrove archive' from the scheduler of your system."
    )


def find_program(prefix: Path) -> Path:
    """Return the installed ``sessiontrove`` program below ``prefix``.

    Raises:
      ValueError: There is none, or it is in a cache that uv may delete.
    """
    program = prefix / "bin/sessiontrove"
    is_cached = any(_UV_CACHE_DIR_RE.fullmatch(part) for part in prefix.parts)
    if is_cached or not is_program(program):
        raise ValueError(
            "schedule needs an installed sessiontrove. "
            "Run 'uv tool install sessiontrove' first."
        )
    return program


def is_program(path: Path) -> bool:
    """Return whether ``path`` is a file that can be run."""
    return path.is_file() and os.access(path, os.X_OK)


def collect_environ(harnesses: Sequence[Harness], host: Host) -> dict[str, str]:
    """Return the directory variables that ``harnesses`` read to find their data.

    A relative directory becomes absolute, because the job starts elsewhere. A
    variable that is not set is stored as empty, which means the default, so
    that the job does not use another value from the system.
    """
    environ = _RecordingEnviron(host.environ)
    recording = Host(home=host.home, environ=environ, platform=host.platform)
    for harness in harnesses:
        try:
            harness.sources(recording)
        except OSError:
            # The variables were read before the data turned out to be unreadable.
            continue
    return {
        name: _make_absolute(host.environ.get(name, "").strip())
        for name in sorted(environ.names)
    }


def _make_absolute(directory: str) -> str:
    """Return ``directory`` as an absolute path, unless it is empty or in ``~``."""
    if not directory or directory == "~" or directory.startswith(("~/", "~\\")):
        return directory
    return str(Path(directory).absolute())


class _RecordingEnviron(Mapping[str, str]):
    """Environment that remembers which of its variables were read."""

    def __init__(self, environ: Mapping[str, str]) -> None:
        self._environ = environ
        self.names: set[str] = set()

    def __getitem__(self, name: str) -> str:
        self.names.add(name)
        return self._environ[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._environ)

    def __len__(self) -> int:
        return len(self._environ)


def _build_service(backup: ScheduledBackup) -> str:
    """Return the unit that runs ``backup`` once with low priority."""
    program, *arguments = [_quote_unit(word) for word in backup.command]
    # systemd replaces variables in the arguments, but not in the program.
    command = " ".join([program, *(word.replace("$", "$$") for word in arguments)])
    variables = [
        f"Environment={_quote_unit(f'{name}={value}')}\n"
        for name, value in backup.environ.items()
    ]
    return (
        f"{_OWNER_COMMENT}\n"
        "[Unit]\n"
        "Description=Back up coding-agent sessions with sessiontrove\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"{''.join(variables)}"
        f"ExecStart={command}\n"
        "Nice=19\n"
        "IOSchedulingClass=idle\n"
    )


def _build_timer() -> str:
    """Return the timer. ``Persistent`` makes up for dates that were missed."""
    days = ",".join(f"{day:02}" for day in SCHEDULE_DAYS)
    return (
        f"{_OWNER_COMMENT}\n"
        "[Unit]\n"
        "Description=Schedule of the sessiontrove backup\n\n"
        "[Timer]\n"
        f"OnCalendar=*-*-{days} {SCHEDULE_HOUR:02}:00:00\n"
        "Persistent=true\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )


def _quote_unit(word: str) -> str:
    """Quote ``word`` for a systemd unit, where ``%`` starts a specifier.

    Raises:
      ValueError: ``word`` holds a line break, which would start a new setting.
    """
    if "\n" in word or "\r" in word:
        raise ValueError(f"cannot schedule a path with a line break: {word!r}")
    escaped = word.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return f'"{escaped}"'


def _run(*command: str) -> str:
    """Return the output of a system command, or raise :class:`OSError`."""
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        reason = result.stderr.strip() or f"exit code {result.returncode}"
        raise OSError(f"{shlex.join(command[:3])} failed: {reason}")
    return result.stdout


def _succeeds(*command: str) -> bool:
    """Return whether a system command exits with 0."""
    try:
        _run(*command)
    except OSError:
        return False
    return True
