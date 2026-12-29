"""Command dataclasses and tyro parser for the ``sessiontrove`` CLI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, cast

import tyro
from tyro.conf import (
    FlagCreatePairsOff,
    Positional,
    PositionalMetavarFromFieldName,
    UseAppendAction,
    arg,
    subcommand,
)

from sessiontrove.archive_query import UsageError
from sessiontrove.text_format import DEFAULT_MAX_CHARS


def _str_type() -> type[str]:
    """Return ``str`` so tyro keeps literal strings including ``'None'``."""
    return str


def _int_type() -> type[int]:
    """Return ``int`` so tyro rejects ``'None'`` for optional integer flags."""
    return int


SUBCOMMAND_SUMMARIES: dict[str, str] = {
    "context": "Show what an agent program added to one session, such as prompts.",
    "archive": "Copy new and changed coding-agent sessions into the archive.",
    "list": "List recent archived sessions, newest activity first.",
    "search": "Search archived sessions and print matching turns with snippets.",
    "show": "Show the conversation of one archived session.",
    "stats": "Summarize sessions, turns, messages, and activity by group.",
    "schedule": "Back up twice a month without running a command.",
    "view": "Browse an archive read-only in the web viewer.",
}

SUBCOMMAND_DESCRIPTIONS: dict[str, str] = {
    "context": (
        f"{SUBCOMMAND_SUMMARIES['context']}\n\n"
        "Examples:\n"
        "  sessiontrove context a1b2c3d4\n"
        "  sessiontrove context a1b2c3d4 --item 2"
    ),
    "archive": (
        f"{SUBCOMMAND_SUMMARIES['archive']}\n\n"
        "Examples:\n"
        "  sessiontrove archive\n"
        "  sessiontrove archive --agent codex --dry-run"
    ),
    "list": (
        f"{SUBCOMMAND_SUMMARIES['list']}\n\n"
        "Examples:\n"
        "  sessiontrove list --limit 10\n"
        "  sessiontrove list --agent codex --since 7d"
    ),
    "search": (
        f"{SUBCOMMAND_SUMMARIES['search']}\n\n"
        "Examples:\n"
        "  sessiontrove search rate limit --since 30d\n"
        '  sessiontrove search "pytest failed" --tools --reasoning --project .\n'
        "  sessiontrove search --from agents"
    ),
    "show": (
        f"{SUBCOMMAND_SUMMARIES['show']}\n\n"
        "Examples:\n"
        "  sessiontrove show a1b2c3d4\n"
        "  sessiontrove show a1b2c3d4 --last 5\n"
        '  sessiontrove show a1b2c3d4 --turns 12-15 --tools --match "rate limit"'
    ),
    "stats": (
        f"{SUBCOMMAND_SUMMARIES['stats']}\n\n"
        "Examples:\n"
        "  sessiontrove stats\n"
        "  sessiontrove stats --by sender --from agents\n"
        "  sessiontrove stats --by project --since 30d"
    ),
    "schedule": (
        f"{SUBCOMMAND_SUMMARIES['schedule']}\n\n"
        "The system scheduler runs 'sessiontrove archive' on the 1st and 15th.\n\n"
        "Examples:\n"
        "  sessiontrove schedule on --archive ~/Backups/agent-sessions\n"
        "  sessiontrove schedule status\n"
        "  sessiontrove schedule off"
    ),
    "view": (
        f"{SUBCOMMAND_SUMMARIES['view']}\n\n"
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
_TYRO_CONFIG = (FlagCreatePairsOff, PositionalMetavarFromFieldName)


@dataclass(frozen=True, kw_only=True)
class ArchiveOptions:
    """Shared archive location option accepted by every command."""

    archive: Annotated[
        str | None,
        arg(metavar="PATH", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Archive directory (default: SESSIONTROVE_ARCHIVE or ~/.sessiontrove)."""


@dataclass(frozen=True, kw_only=True)
class FilterOptions(ArchiveOptions):
    """Shared filtering and output options for ``list`` and ``search``."""

    agent: Annotated[
        tuple[str, ...], UseAppendAction, arg(metavar="NAME", help_behavior_hint="")
    ] = ()
    """Filter by agent name. Repeat for several."""

    project: Annotated[
        str | None,
        arg(metavar="TEXT", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Exact folder name when present, else path substring (use '*NAME*' for all)."""

    since: Annotated[
        str | None,
        arg(metavar="WHEN", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Only sessions active since a duration or date (e.g. 7d, 24h, 2026-12-01)."""

    from_author: Annotated[
        str | None,
        arg(
            name="from",
            metavar="WHO",
            help_behavior_hint="",
            constructor_factory=_str_type,
        ),
    ] = None
    """Filter by message author: user, agents, system, or an agent name."""

    limit: Annotated[int, arg(metavar="N")] = 20
    """Maximum results to show (0 for no limit)."""

    json: Annotated[bool, arg(help_behavior_hint="")] = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class ArchiveCommand(ArchiveOptions):
    """Copy new and changed sessions into the archive."""

    machine: Annotated[
        str | None,
        arg(metavar="NAME", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Directory name for this machine in the archive (default: the hostname)."""

    agent: Annotated[
        tuple[str, ...], UseAppendAction, arg(metavar="NAME", help_behavior_hint="")
    ] = ()
    """Archive only this agent. Repeat for several (default: all)."""

    dry_run: Annotated[bool, arg(help_behavior_hint="")] = False
    """Count the files a run would copy without writing anything."""

    json: Annotated[bool, arg(help_behavior_hint="")] = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class ListCommand(FilterOptions):
    """List recent archived sessions, newest activity first."""

    from_author: Annotated[
        str | None,
        arg(
            name="from",
            metavar="WHO",
            help_behavior_hint="",
            constructor_factory=_str_type,
        ),
    ] = None
    """Filter by who started the session: user, agents, system, or an agent name.
    Use 'stats --by sender' for all messages."""


@dataclass(frozen=True, kw_only=True)
class SearchCommand(FilterOptions):
    """Search archived sessions by words or quoted phrases."""

    text: Annotated[Positional[tuple[str, ...]], arg(help_behavior_hint="")] = ()
    """Whole words to match in any order (quotes for a phrase); optional if filtered."""

    limit: Annotated[int, arg(metavar="N")] = 20
    """Maximum printed hits (0 for no total limit; each session still caps at 3)."""

    tools: Annotated[bool, arg(help_behavior_hint="")] = False
    """Also search tool calls and tool output."""

    reasoning: Annotated[bool, arg(help_behavior_hint="")] = False
    """Also search model reasoning blocks."""


@dataclass(frozen=True, kw_only=True)
class ShowCommand(ArchiveOptions):
    """Show the conversation of one archived session."""

    id: Positional[str]
    """Short session id, full native id, or any unique part of it."""

    turns: Annotated[
        str | None,
        arg(metavar="RANGE", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Turn number or range to show (e.g. 12, 12-15, 12-, -5)."""

    last: Annotated[
        int | None,
        arg(metavar="N", help_behavior_hint="", constructor_factory=_int_type),
    ] = None
    """Show only the last N turns (cannot be combined with --turns)."""

    from_author: Annotated[
        str | None,
        arg(
            name="from",
            metavar="WHO",
            help_behavior_hint="",
            constructor_factory=_str_type,
        ),
    ] = None
    """Show only messages from WHO (user, agents, system, or agent name); no replies."""

    match: Annotated[
        str | None,
        arg(metavar="TEXT", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Show only matching items, windowed around matches (~600 chars) unless --full."""

    tools: Annotated[bool, arg(help_behavior_hint="")] = False
    """Include tool calls and tool output."""

    reasoning: Annotated[bool, arg(help_behavior_hint="")] = False
    """Include model reasoning blocks."""

    full: Annotated[bool, arg(help_behavior_hint="")] = False
    """Print complete items and tool text without windowing or truncation."""

    max_chars: Annotated[int, arg(metavar="N")] = DEFAULT_MAX_CHARS
    """Stop after about N characters at a turn boundary (0 for all)."""

    json: Annotated[bool, arg(help_behavior_hint="")] = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class ContextCommand(ArchiveOptions):
    """Show what the agent program added to one session."""

    id: Positional[str]
    """Short session id, full native id, or any unique part of it."""

    item: Annotated[
        int | None,
        arg(metavar="N", help_behavior_hint="", constructor_factory=_int_type),
    ] = None
    """Print the text of item N of the list."""

    max_chars: Annotated[int, arg(metavar="N")] = DEFAULT_MAX_CHARS
    """Shorten the text of an item to about N characters (0 for all)."""

    json: Annotated[bool, arg(help_behavior_hint="")] = False
    """Print JSON instead of text."""


@dataclass(frozen=True, kw_only=True)
class StatsCommand(FilterOptions):
    """Summarize sessions, turns, messages, and activity by group."""

    by: Literal["agent", "project", "sender"] = "agent"
    """Group results by agent, project, or message sender."""


@dataclass(frozen=True, kw_only=True)
class ScheduleCommand(ArchiveOptions):
    """Back up twice a month without running a command."""

    action: Positional[Literal["on", "off", "status"]] = "status"
    """Turn the scheduled backup on or off, or print its state."""

    machine: Annotated[
        str | None,
        arg(metavar="NAME", help_behavior_hint="", constructor_factory=_str_type),
    ] = None
    """Directory name for this machine in the archive (default: the hostname)."""


@dataclass(frozen=True, kw_only=True)
class ViewCommand(ArchiveOptions):
    """Browse an archive read-only in the browser."""

    port: Annotated[int, arg(metavar="PORT")] = 0
    """Port on 127.0.0.1 (0 picks an open port)."""

    no_browser: Annotated[bool, arg(help_behavior_hint="")] = False
    """Print the URL without opening a browser."""


type Command = (
    Annotated[
        ArchiveCommand,
        subcommand("archive", description=SUBCOMMAND_SUMMARIES["archive"]),
    ]
    | Annotated[
        ListCommand,
        subcommand("list", description=SUBCOMMAND_SUMMARIES["list"]),
    ]
    | Annotated[
        SearchCommand,
        subcommand("search", description=SUBCOMMAND_SUMMARIES["search"]),
    ]
    | Annotated[
        ShowCommand,
        subcommand("show", description=SUBCOMMAND_SUMMARIES["show"]),
    ]
    | Annotated[
        ContextCommand,
        subcommand("context", description=SUBCOMMAND_SUMMARIES["context"]),
    ]
    | Annotated[
        StatsCommand,
        subcommand("stats", description=SUBCOMMAND_SUMMARIES["stats"]),
    ]
    | Annotated[
        ScheduleCommand,
        subcommand("schedule", description=SUBCOMMAND_SUMMARIES["schedule"]),
    ]
    | Annotated[
        ViewCommand,
        subcommand("view", description=SUBCOMMAND_SUMMARIES["view"]),
    ]
)

_SUBCOMMAND_TYPES: dict[str, type[ArchiveOptions]] = {
    "archive": ArchiveCommand,
    "list": ListCommand,
    "search": SearchCommand,
    "show": ShowCommand,
    "context": ContextCommand,
    "stats": StatsCommand,
    "schedule": ScheduleCommand,
    "view": ViewCommand,
}


_OPTIONAL_TEXT_FLAGS: tuple[tuple[str, str], ...] = (
    ("archive", "--archive"),
    ("machine", "--machine"),
    ("project", "--project"),
    ("since", "--since"),
    ("from_author", "--from"),
    ("turns", "--turns"),
    ("match", "--match"),
)


def parse_command(argv: Sequence[str]) -> Command:
    """Parse ``argv`` into one typed command dataclass using tyro."""
    args = list(argv)
    if args and args[0] in _SUBCOMMAND_TYPES:
        name = args[0]
        parsed = cast(
            Command,
            tyro.cli(
                _SUBCOMMAND_TYPES[name],
                args=args[1:],
                prog=f"sessiontrove {name}",
                description=SUBCOMMAND_DESCRIPTIONS[name],
                config=_TYRO_CONFIG,
            ),
        )
    else:
        parsed = tyro.cli(
            Command,
            args=args,
            prog="sessiontrove",
            description=_ROOT_DESCRIPTION,
            config=_TYRO_CONFIG,
        )
    _validate_non_empty_options(parsed)
    return parsed


def _validate_non_empty_options(command: Command) -> None:
    """Reject empty or whitespace-only values for any path or text option."""
    for field_name, flag in _OPTIONAL_TEXT_FLAGS:
        value = getattr(command, field_name, None)
        if isinstance(value, str) and not value.strip():
            raise UsageError(f"{flag} must not be empty.")
    agents = getattr(command, "agent", ())
    if any(not name.strip() for name in agents):
        raise UsageError("--agent must not be empty.")
    if isinstance(command, (ShowCommand, ContextCommand)) and not command.id.strip():
        raise UsageError(
            "session id must not be empty. Run 'sessiontrove list' to see session ids."
        )
    if isinstance(command, SearchCommand) and any(
        not token.strip() for token in command.text
    ):
        raise UsageError(
            'search text must not be empty. Example: sessiontrove search "rate limit".'
        )
