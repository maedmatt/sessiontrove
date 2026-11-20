"""Sessiontrove command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.registry import load_harnesses
from sessiontrove.viewer import serve


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run the chosen command, and return the exit code."""
    parser = argparse.ArgumentParser(
        prog="sessiontrove",
        description="Archive and view local coding-agent sessions.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    archiver = commands.add_parser(
        "archive",
        help="copy local sessions into a private archive without changing them",
    )
    archiver.add_argument(
        "destination", type=Path, help="private shared archive directory"
    )
    archiver.add_argument(
        "--machine",
        required=True,
        help="stable name for this machine, such as macbookpro-m4",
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
    if args.command == "archive":
        return run_archive(args.destination, args.machine)
    return run_view(args.archive, args.port, open_browser=not args.no_browser)


def run_archive(destination: Path, machine: str) -> int:
    """Archive every harness, print one line per harness, and return the exit code."""
    try:
        num_copied = archive(destination, machine, load_harnesses())
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if not num_copied:
        print("error: no supported session stores found", file=sys.stderr)
        return 1
    for name, count in sorted(num_copied.items()):
        print(f"{name}: {count} files updated")
    return 0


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
