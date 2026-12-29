"""Sessiontrove command-line entry point.

Fast paths (no arguments, ``--version``, and ``--skill``) run before loading
``tyro`` or any command module so startup stays well under 0.1 seconds. Each
subcommand imports only its own module through :func:`importlib.import_module`.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

OVERVIEW_TEXT = """\
sessiontrove: archive, search, and read local coding-agent sessions.

Commands:
  archive      Copy new and changed sessions into the archive
  list         List recent archived sessions, newest first
  search [TEXT]  Search sessions and print matching turns with snippets
  show ID        Show the conversation of one session
  context ID     Show what an agent program added to one session
  stats          Summarize sessions, turns, messages, and activity by group
  schedule on|off  Back up twice a month without running a command
  view           Browse the archive read-only in the web viewer

Options:
  --skill      Print agent instructions for using sessiontrove
  --version    Print the installed version
  --help       Show full command-line help

Run 'sessiontrove --skill' for agent instructions, or
'sessiontrove <command> --help' for command options."""


def read_skill_text() -> str:
    """Return the packaged agent skill instructions shipped with sessiontrove."""
    return Path(__file__).with_name("skill.md").read_text(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the chosen command, and return the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    code = 0
    try:
        code = _run(args)
        sys.stdout.flush()
        return code
    except BrokenPipeError:
        _silence_broken_pipe()
        return code


def _run(args: list[str]) -> int:
    """Handle fast-path flags or parse and dispatch one subcommand."""
    if not args:
        print(OVERVIEW_TEXT)
        return 0
    if args == ["--version"]:
        print(f"sessiontrove {version('sessiontrove')}")
        return 0
    if args == ["--skill"]:
        sys.stdout.write(read_skill_text())
        return 0

    commands_mod = importlib.import_module("sessiontrove.commands")
    try:
        command = commands_mod.parse_command(args)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return _dispatch(command)


def _dispatch(command: Any) -> int:
    """Import only the chosen command module and execute ``command``."""
    kind = type(command).__name__
    explicit_archive = Path(command.archive) if command.archive is not None else None
    if kind == "ArchiveCommand":
        mod = importlib.import_module("sessiontrove.cmd_archive")
        return int(
            mod.run_archive(
                explicit_archive=explicit_archive,
                machine=command.machine,
                agent_names=command.agent,
                dry_run=command.dry_run,
                as_json=command.json,
            )
        )
    if kind == "ListCommand":
        mod = importlib.import_module("sessiontrove.cmd_list")
        return int(
            mod.run_list(
                explicit_archive=explicit_archive,
                agents=command.agent,
                project=command.project,
                since=command.since,
                from_author=command.from_author,
                limit=command.limit,
                as_json=command.json,
            )
        )
    if kind == "SearchCommand":
        mod = importlib.import_module("sessiontrove.cmd_search")
        query_text = " ".join(command.text) if command.text else None
        return int(
            mod.run_search(
                explicit_archive=explicit_archive,
                text=query_text,
                agents=command.agent,
                project=command.project,
                since=command.since,
                from_author=command.from_author,
                limit=command.limit,
                include_tools=command.tools,
                include_reasoning=command.reasoning,
                as_json=command.json,
            )
        )
    if kind == "ShowCommand":
        mod = importlib.import_module("sessiontrove.cmd_show")
        return int(
            mod.run_show(
                explicit_archive=explicit_archive,
                session_query=command.id,
                turns_spec=command.turns,
                last=command.last,
                from_author=command.from_author,
                match=command.match,
                include_tools=command.tools,
                include_reasoning=command.reasoning,
                full=command.full,
                max_chars=command.max_chars,
                as_json=command.json,
            )
        )
    if kind == "ContextCommand":
        mod = importlib.import_module("sessiontrove.cmd_context")
        return int(
            mod.run_context(
                explicit_archive=explicit_archive,
                session_query=command.id,
                item=command.item,
                max_chars=command.max_chars,
                as_json=command.json,
            )
        )
    if kind == "StatsCommand":
        mod = importlib.import_module("sessiontrove.cmd_stats")
        return int(
            mod.run_stats(
                explicit_archive=explicit_archive,
                by=command.by,
                agents=command.agent,
                project=command.project,
                since=command.since,
                from_author=command.from_author,
                limit=command.limit,
                as_json=command.json,
            )
        )
    if kind == "ScheduleCommand":
        mod = importlib.import_module("sessiontrove.cmd_schedule")
        return int(
            mod.run_schedule(
                action=command.action,
                explicit_archive=explicit_archive,
                machine=command.machine,
            )
        )
    if kind == "ViewCommand":
        mod = importlib.import_module("sessiontrove.cmd_view")
        return int(
            mod.run_view(
                explicit_archive=explicit_archive,
                port=command.port,
                no_browser=command.no_browser,
            )
        )
    raise ValueError(f"unsupported command: {kind}")


def _silence_broken_pipe() -> None:
    """Redirect stdout to devnull so Python exits quietly after a closed pipe."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
    except OSError, ValueError:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
