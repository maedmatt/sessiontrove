"""Implementation of ``sessiontrove archive``."""

from __future__ import annotations

import signal
import socket
import sys
from collections.abc import Sequence
from pathlib import Path

from sessiontrove.archive import ArchiveReport, archive
from sessiontrove.archive_query import resolve_archive_path
from sessiontrove.harness import check_directory_name
from sessiontrove.registry import load_harnesses, select_harnesses
from sessiontrove.text_format import encode_json, format_cli_command


def run_archive(
    *,
    explicit_archive: Path | None,
    machine: str | None,
    harness_names: Sequence[str],
    dry_run: bool,
    as_json: bool,
) -> int:
    """Archive selected harnesses, print the outcome, and return the exit code."""
    exit_on_termination_signals()
    destination = resolve_archive_path(explicit_archive)
    selected_names = list(harness_names) if harness_names else None
    try:
        harnesses = select_harnesses(load_harnesses(), selected_names)
        machine_name = read_hostname() if machine is None else machine
        report = archive(destination, machine_name, harnesses, dry_run=dry_run)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if as_json:
        return _print_json_report(
            destination, report, dry_run=dry_run, explicit_archive=explicit_archive
        )
    return _print_text_report(report, dry_run=dry_run)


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


def _print_text_report(report: ArchiveReport, *, dry_run: bool) -> int:
    """Print one line per harness, then warnings and failures, and return the code."""
    for warning in report.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    for failure in report.failures:
        subject = (
            f"{failure.harness}: {failure.path}" if failure.path else failure.harness
        )
        print(f"error: {subject}: {failure.reason}", file=sys.stderr)
    if not report.num_copied:
        if not report.failures:
            print(
                "error: no supported session stores found. "
                "Check that at least one supported agent has local sessions.",
                file=sys.stderr,
            )
        return 1

    print(f"archive: {report.machine_dir}")
    outcome = "files to update" if dry_run else "files updated"
    for name, count in sorted(report.num_copied.items()):
        kept = report.num_previous_kept.get(name, 0)
        line = f"{name}: {count} {outcome}"
        if kept:
            noun = "previous version" if kept == 1 else "previous versions"
            line = f"{line}, {kept} {noun} kept"
        print(line)
    return 1 if report.failures else 0


def _print_json_report(
    destination: Path,
    report: ArchiveReport,
    *,
    dry_run: bool,
    explicit_archive: Path | None,
) -> int:
    """Print the archive outcome as JSON and return the exit code."""
    if not report.num_copied and not report.failures:
        print(
            "error: no supported session stores found. "
            "Check that at least one supported agent has local sessions.",
            file=sys.stderr,
        )
        return 1
    payload = {
        "archive": str(destination),
        "machine_dir": str(report.machine_dir),
        "dry_run": dry_run,
        "harnesses": {
            name: {
                "updated": count,
                "previous_kept": report.num_previous_kept.get(name, 0),
            }
            for name, count in sorted(report.num_copied.items())
        },
        "warnings": list(report.warnings),
        "failures": [
            {
                "harness": failure.harness,
                "path": str(failure.path) if failure.path else None,
                "reason": failure.reason,
            }
            for failure in report.failures
        ],
        "next": format_cli_command(["list"], explicit_archive=explicit_archive),
    }
    print(encode_json(payload))
    return 1 if report.failures else 0
