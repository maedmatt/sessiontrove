"""Sessiontrove command-line interface."""

from __future__ import annotations

import argparse
import signal
import socket
import sys
from importlib.metadata import version
from pathlib import Path

from sessiontrove.archive import ArchiveReport, archive
from sessiontrove.harness import check_directory_name
from sessiontrove.registry import load_harnesses, select_harnesses
from sessiontrove.viewer import serve


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run the chosen command, and return the exit code."""
    parser = argparse.ArgumentParser(
        prog="sessiontrove",
        description="Archive and view local coding-agent sessions.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('sessiontrove')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    archiver = commands.add_parser(
        "archive",
        help="copy new and changed sessions into the archive",
        description="Copy new and changed sessions without changing the originals.",
    )
    archiver.add_argument(
        "destination", type=Path, help="private shared archive directory"
    )
    archiver.add_argument(
        "--machine",
        help="directory name for this machine in the archive (default: the hostname)",
    )
    archiver.add_argument(
        "--harness",
        action="append",
        dest="harness_names",
        metavar="NAME",
        help="archive only this harness; repeat for several (default: all)",
    )
    archiver.add_argument(
        "--dry-run",
        action="store_true",
        help="count the files a run would copy, and write nothing",
    )

    viewer = commands.add_parser(
        "view", help="browse an archive read-only in the browser"
    )
    viewer.add_argument("archive", type=Path, help="archive directory to view")
    viewer.add_argument(
        "--port", type=int, default=0, help="port on 127.0.0.1 (default: automatic)"
    )
    viewer.add_argument(
        "--no-browser", action="store_true", help="do not open the browser"
    )

    args = parser.parse_args(argv)
    exit_on_termination_signals()
    if args.command == "view":
        return run_view(args.archive, args.port, open_browser=not args.no_browser)
    return run_archive(
        args.destination, args.machine, args.harness_names, dry_run=args.dry_run
    )


def run_archive(
    destination: Path,
    machine: str | None,
    harness_names: list[str] | None,
    *,
    dry_run: bool = False,
) -> int:
    """Archive the selected harnesses, print the outcome, and return the exit code."""
    try:
        harnesses = select_harnesses(load_harnesses(), harness_names)
        report = archive(
            destination,
            read_hostname() if machine is None else machine,
            harnesses,
            dry_run=dry_run,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return print_report(report, dry_run=dry_run)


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


def print_report(report: ArchiveReport, *, dry_run: bool) -> int:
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
            print("error: no supported session stores found", file=sys.stderr)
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


def run_view(root: Path, port: int, *, open_browser: bool) -> int:
    """Serve the archive at ``root`` until interrupted and return the exit code."""
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 1
    try:
        return serve(root, port, open_browser=open_browser)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
