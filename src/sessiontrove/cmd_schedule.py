"""Implementation of ``sessiontrove schedule``."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

from sessiontrove.archive_query import (
    UsageError,
    error_exit_code,
    resolve_archive_path,
)
from sessiontrove.cmd_archive import resolve_machine
from sessiontrove.harness import Host
from sessiontrove.private_files import read_last_backup
from sessiontrove.registry import load_harnesses
from sessiontrove.schedule import (
    SCHEDULE_DAYS,
    SCHEDULE_HOUR,
    ScheduledBackup,
    Scheduler,
    collect_environ,
    find_program,
    is_program,
    select_scheduler,
)
from sessiontrove.text_format import sanitize_line

type Action = Literal["on", "off", "status"]


def run_schedule(
    *, action: Action, explicit_archive: Path | None, machine: str | None
) -> int:
    """Turn the scheduled backup on or off, or print its state."""
    host = Host.current()
    try:
        if action != "on" and (explicit_archive is not None or machine is not None):
            raise UsageError("--archive and --machine work only with 'schedule on'.")
        scheduler = select_scheduler(host)
        if action == "on":
            scheduler.turn_on(_build_backup(host, explicit_archive, machine))
        elif action == "off":
            scheduler.turn_off()
        print("\n".join(_format_status(scheduler)))
    except (OSError, ValueError) as error:
        return error_exit_code(error)
    return 0


def _build_backup(
    host: Host, explicit_archive: Path | None, machine: str | None
) -> ScheduledBackup:
    """Return the backup with everything that depends on this shell written out."""
    archive = resolve_archive_path(explicit_archive).absolute()
    command = (
        str(find_program(Path(sys.prefix))),
        "archive",
        "--archive",
        str(archive),
        "--machine",
        resolve_machine(machine, archive),
    )
    return ScheduledBackup(
        command=command, environ=collect_environ(load_harnesses(), host)
    )


def _format_status(scheduler: Scheduler) -> list[str]:
    """Return the lines that describe the current schedule."""
    command = scheduler.read_command()
    if command is None:
        return ["schedule: off"]
    days = " and ".join(str(day) for day in SCHEDULE_DAYS)
    lines = [
        f"schedule: on, at {SCHEDULE_HOUR}:00 on day {days} of each month "
        f"and {scheduler.extra_runs}"
    ]
    options = dict(zip(command[2::2], command[3::2], strict=False))
    archive, machine = options.get("--archive"), options.get("--machine")
    if archive and machine:
        machine_dir = Path(archive) / machine
        lines.append(f"archive: {sanitize_line(str(machine_dir))}")
        lines.append(f"last complete backup: {_format_last_backup(machine_dir)}")
    if not is_program(Path(command[0])):
        lines.append(
            f"problem: {sanitize_line(command[0])} is missing, so no backup can run. "
            "Install sessiontrove and run 'sessiontrove schedule on' again."
        )
    lines.append(f"log: {sanitize_line(scheduler.log)}")
    return lines


def _format_last_backup(machine_dir: Path) -> str:
    """Return the local time of the last complete backup, by hand or scheduled."""
    moment = read_last_backup(machine_dir)
    if moment is None:
        return "none yet"
    return datetime.fromtimestamp(moment).strftime("%Y-%m-%d %H:%M")
