"""Command dataclasses and tyro parser for the ``sessiontrove`` CLI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import tyro
from tyro.conf import (
    FlagCreatePairsOff,
    Positional,
    PositionalMetavarFromFieldName,
    UseAppendAction,
    arg,
    subcommand,
)

from sessiontrove.text_format import DEFAULT_MAX_CHARS

SUBCOMMAND_DESCRIPTIONS: dict[str, str] = {
    "archive": (
        "Copy new and changed coding-agent sessions into the archive.\n\n"
        "Examples:\n"
        "  sessiontrove archive\n"
        "  sessiontrove archive --harness codex --dry-run"
    ),
    "list": (
        "List recent archived sessions, newest first.\n\n"
        "Examples:\n"
        "  sessiontrove list --limit 10\n"
        "  sessiontrove list --agent codex --since 7d"
    ),
    "search": (
        "Search archived sessions and print matching turns with snippets.\n\n"
        "Examples:\n"
        '  sessiontrove search "rate limit" --since 30d\n'
        '  sessiontrove search "pytest failed" --tools --project .'
    ),
    "show": (
        "Show the conversation of one archived session.\n\n"
        "Examples:\n"
        "  sessiontrove show a1b2c3d4\n"
        "  sessiontrove show a1b2c3d4 --turns 12-15 --tools"
    ),
    "view": (
        "Browse an archive read-only in the web viewer.\n\n"
        "Examples:\n"
        "  sessiontrove view\n"
        "  sessiontrove view --port 8123 --no-browser"
    ),
}

_ROOT_DESCRIPTION = (
    "Archive, search, and read local coding-agent sessions.\n\n"
    "Run 'sessiontrove --skill' for agent instructions or "
    "'sessiontrove --version' for the version."
)


@dataclass(frozen=True, kw_only=True)
class ArchiveOptions:
    """Shared archive location option accepted by every command."""

    archive: Annotated[Path | None, arg(metavar="PATH")] = None
    """Archive directory (default: SESSIONTROVE_ARCHIVE or ~/.sessiontrove)."""


@dataclass(frozen=True, kw_only=True)
class FilterOptions(ArchiveOptions):
    """Shared filtering and output options for ``list`` and ``search``."""

    agent: Annotated[tuple[str, ...], UseAppendAction, arg(metavar="NAME")] = ()
    """Filter by agent name. Repeat for several."""

    project: Annotated[str | None, arg(metavar="TEXT")] = None
    """Filter by working directory (substring, '.', or resolved path)."""

    since: Annotated[str | None, arg(metavar="WHEN")] = None
    """Only sessions since a duration or date (e.g. 7d, 24h, 2026-12-01)."""

    limit: Annotated[int, arg(metavar="N")] = 20
    """Maximum results to show (0 for no limit)."""

    json: bool = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class ArchiveCommand(ArchiveOptions):
    """Copy new and changed sessions into the archive."""

    machine: Annotated[str | None, arg(metavar="NAME")] = None
    """Directory name for this machine in the archive (default: the hostname)."""

    harness: Annotated[tuple[str, ...], UseAppendAction, arg(metavar="NAME")] = ()
    """Archive only this harness. Repeat for several (default: all)."""

    dry_run: bool = False
    """Count the files a run would copy without writing anything."""

    json: bool = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class ListCommand(FilterOptions):
    """List recent archived sessions, newest first."""


@dataclass(frozen=True, kw_only=True)
class SearchCommand(FilterOptions):
    """Search archived sessions by words or quoted phrases."""

    text: Positional[str]
    """Words to match in any order; put double quotes around a phrase."""

    tools: bool = False
    """Also search tool calls and tool output."""


@dataclass(frozen=True, kw_only=True)
class ShowCommand(ArchiveOptions):
    """Show the conversation of one archived session."""

    id: Positional[str]
    """Short session id, full native id, or any unique part of it."""

    turns: Annotated[str | None, arg(metavar="RANGE")] = None
    """Turn number or range to show (e.g. 12, 12-15, 12-, -5)."""

    tools: bool = False
    """Include tool calls and tool output."""

    reasoning: bool = False
    """Include model reasoning blocks."""

    full: bool = False
    """Do not truncate tool inputs and outputs to 1000 characters."""

    max_chars: Annotated[int, arg(metavar="N")] = DEFAULT_MAX_CHARS
    """Stop after about N characters at a turn boundary (0 for all)."""

    json: bool = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class ViewCommand(ArchiveOptions):
    """Browse an archive read-only in the browser."""

    port: Annotated[int, arg(metavar="PORT")] = 0
    """Port on 127.0.0.1 (0 picks an open port)."""

    no_browser: bool = False
    """Print the URL without opening a browser."""


type Command = (
    Annotated[
        ArchiveCommand,
        subcommand("archive", description=SUBCOMMAND_DESCRIPTIONS["archive"]),
    ]
    | Annotated[
        ListCommand,
        subcommand("list", description=SUBCOMMAND_DESCRIPTIONS["list"]),
    ]
    | Annotated[
        SearchCommand,
        subcommand("search", description=SUBCOMMAND_DESCRIPTIONS["search"]),
    ]
    | Annotated[
        ShowCommand,
        subcommand("show", description=SUBCOMMAND_DESCRIPTIONS["show"]),
    ]
    | Annotated[
        ViewCommand,
        subcommand("view", description=SUBCOMMAND_DESCRIPTIONS["view"]),
    ]
)


def parse_command(argv: Sequence[str]) -> Command:
    """Parse ``argv`` into one typed command dataclass using tyro."""
    return tyro.cli(
        Command,
        args=list(argv),
        prog="sessiontrove",
        description=_ROOT_DESCRIPTION,
        config=(FlagCreatePairsOff, PositionalMetavarFromFieldName),
    )
