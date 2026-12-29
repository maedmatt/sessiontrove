"""Implementation of ``sessiontrove archive``."""

from __future__ import annotations

import os
import signal
import socket
import sys
from collections.abc import Sequence
from pathlib import Path

from sessiontrove.archive import ArchiveReport, archive
from sessiontrove.archive_query import (
    UsageError,
    error_exit_code,
    resolve_archive_path,
    silence_broken_pipe,
    validate_agent_names,
)
from sessiontrove.harness import Harness, check_directory_name
from sessiontrove.private_files import mark_backup
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import list_machine_dirs
from sessiontrove.text_format import encode_json, format_cli_command, sanitize_line


def run_archive(
    *,
    explicit_archive: Path | None,
    machine: str | None,
    agent_names: Sequence[str],
    dry_run: bool,
    as_json: bool,
) -> int:
    """Archive selected agents, print the outcome, and return the exit code."""
    exit_on_termination_signals()
    try:
        destination = resolve_archive_path(explicit_archive)
        harnesses = _select_agents(load_harnesses(), agent_names)
        machine_name = resolve_machine(machine, destination)
        report = archive(destination, machine_name, harnesses, dry_run=dry_run)
        if report.num_copied and not (report.failures or agent_names or dry_run):
            mark_backup(report.machine_dir)
    except (OSError, ValueError) as error:
        return error_exit_code(error)
    exit_code = 1 if (report.failures or not report.num_copied) else 0
    _emit_stderr_diagnostics(report)
    if not report.num_copied and (not report.failures or not as_json):
        return 1
    try:
        if as_json:
            _write_json_report(
                destination, report, dry_run=dry_run, explicit_archive=explicit_archive
            )
        else:
            _write_text_report(report, dry_run=dry_run)
        sys.stdout.flush()
    except BrokenPipeError:
        silence_broken_pipe()
        print("error: could not write archive report: broken pipe", file=sys.stderr)
        return 1
    return exit_code


def exit_on_termination_signals() -> None:
    """Turn SIGTERM and SIGHUP into an exit that deletes temporary files."""

    def exit_with_signal_code(signal_number: int, frame: object) -> None:
        raise SystemExit(128 + signal_number)

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), exit_with_signal_code)


def read_hostname() -> str:
    """Return the hostname without its domain, for use as the machine name."""
    hostname = socket.gethostname().split(".")[0]
    try:
        check_directory_name("machine", hostname)
    except ValueError:
        raise ValueError(
            f"the hostname {hostname!r} cannot be used as the machine name. "
            "Pass a name with --machine."
        ) from None
    return hostname


def resolve_machine(machine: str | None, destination: Path) -> str:
    """Validate explicit ``--machine`` (exit 2) or read the local hostname."""
    if machine is None:
        return _match_machine_dir(read_hostname(), destination)
    try:
        check_directory_name("machine", machine)
    except ValueError as error:
        raise UsageError(str(error)) from None
    return machine


def _match_machine_dir(hostname: str, destination: Path) -> str:
    """Return the machine directory that differs from ``hostname`` only in case.

    Without this, an archive could get a second directory for the same computer
    on a filesystem that distinguishes upper and lower case.
    """
    root = Path(os.path.realpath(destination))
    names = [name for name, _ in list_machine_dirs(root) if name]
    matches = [name for name in names if name.lower() == hostname.lower()]
    if hostname in matches or len(matches) != 1:
        return hostname
    return matches[0]


def _select_agents(
    harnesses: tuple[Harness, ...], names: Sequence[str]
) -> tuple[Harness, ...]:
    """Select harnesses by ``--agent`` name, raising :class:`UsageError` on unknown."""
    known = {harness.name: harness for harness in harnesses}
    selected = validate_agent_names(names, tuple(known))
    if selected is None:
        return harnesses
    return tuple(known[name] for name in sorted(selected))


def _emit_stderr_diagnostics(report: ArchiveReport) -> None:
    """Print archive warnings, failures, and empty-store errors to stderr."""
    for warning in report.warnings:
        print(f"warning: {sanitize_line(warning)}", file=sys.stderr)
    for failure in report.failures:
        subject = (
            f"{failure.harness}: {failure.path}" if failure.path else failure.harness
        )
        print(
            f"error: {sanitize_line(subject)}: {sanitize_line(failure.reason)}",
            file=sys.stderr,
        )
    if not report.num_copied and not report.failures:
        print(
            "error: no supported session stores found. "
            "Check that at least one supported agent has local sessions.",
            file=sys.stderr,
        )


def _write_text_report(report: ArchiveReport, *, dry_run: bool) -> None:
    """Print one line per archived agent to stdout."""
    print(f"archive: {sanitize_line(str(report.machine_dir))}")
    outcome = "files to update" if dry_run else "files updated"
    for name, count in sorted(report.num_copied.items()):
        kept = report.num_previous_kept.get(name, 0)
        line = f"{name}: {count} {outcome}"
        if kept:
            noun = "previous version" if kept == 1 else "previous versions"
            line = f"{line}, {kept} {noun} kept"
        print(line)


def _write_json_report(
    destination: Path,
    report: ArchiveReport,
    *,
    dry_run: bool,
    explicit_archive: Path | None,
) -> None:
    """Print the archive outcome as JSON to stdout."""
    payload = {
        "archive": str(destination),
        "machine_dir": str(report.machine_dir),
        "dry_run": dry_run,
        "agents": {
            name: {
                "updated": count,
                "previous_kept": report.num_previous_kept.get(name, 0),
            }
            for name, count in sorted(report.num_copied.items())
        },
        "warnings": list(report.warnings),
        "failures": [
            {
                "agent": failure.harness,
                "path": str(failure.path) if failure.path else None,
                "reason": failure.reason,
            }
            for failure in report.failures
        ],
        "next": format_cli_command(["list"], explicit_archive=explicit_archive),
    }
    print(encode_json(payload))
