"""Sessiontrove command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sessiontrove.archive import archive
from sessiontrove.registry import load_harnesses


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run the archive, and return the exit code."""
    parser = argparse.ArgumentParser(
        description=(
            "Archive local coding-agent sessions without changing the originals."
        )
    )
    parser.add_argument(
        "destination", type=Path, help="private shared archive directory"
    )
    parser.add_argument(
        "--machine",
        required=True,
        help="stable name for this machine, such as macbookpro-m4",
    )
    args = parser.parse_args(argv)
    return run_archive(args.destination, args.machine)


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


if __name__ == "__main__":
    raise SystemExit(main())
