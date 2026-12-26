"""The ``context`` command: show what a harness added to a conversation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.archive_query import (
    UsageError,
    check_non_negative,
    emit_freshness_warning,
    error_exit_code,
    require_archive_dir,
    resolve_archive_path,
)
from sessiontrove.harness import Harness
from sessiontrove.records import SessionContext
from sessiontrove.session_context import (
    ContextEntry,
    context_entry_json,
    group_context,
    limit_texts,
    shorten_name,
)
from sessiontrove.session_index import (
    AmbiguousSessionError,
    IndexedSession,
    load_indexed_sessions,
    print_ambiguous_error,
    resolve_session_id,
)
from sessiontrove.text_format import (
    encode_json,
    format_cli_command,
    format_optional_timestamp,
    indent_archived_text,
    sanitize_line,
    sanitize_multiline,
)

LIMITS_NOTE = "Only what the agent saved to disk. The model may have received more."


def run_context(
    *,
    explicit_archive: Path | None,
    session_query: str,
    item: int | None,
    max_chars: int,
    as_json: bool,
) -> int:
    """List the context entries of one session, or print one of them."""
    try:
        check_non_negative("--max-chars", max_chars)
        root = require_archive_dir(resolve_archive_path(explicit_archive))
        indexed, harnesses = load_indexed_sessions(root)
        target = resolve_session_id(session_query, indexed)
        context = _read_context(target, harnesses)
        entries = group_context(context.items)
        chosen = _choose_entry(entries, item) if item is not None else None
    except AmbiguousSessionError as error:
        print_ambiguous_error(
            error, command="context", explicit_archive=explicit_archive
        )
        return 1
    except (OSError, ValueError) as error:
        return error_exit_code(error)
    next_cmd = _next_command(entries, chosen, target, explicit_archive)
    if as_json:
        payload = {
            "session": target.short_id,
            "agent": target.session.agent,
            "limits": LIMITS_NOTE,
            "entries": [
                context_entry_json(entry, max_chars=max_chars if chosen else None)
                for entry in (entries if chosen is None else (chosen,))
            ],
            "next": next_cmd,
        }
        print(encode_json(payload | ({"note": context.note} if context.note else {})))
    else:
        print(_format_header(target, context.note))
        lines = _format_entry(chosen, max_chars) if chosen else _format_list(entries)
        print("\n".join(lines))
        print(f"\n{LIMITS_NOTE}")
        if next_cmd is not None:
            print(f"Next: {next_cmd}")
    emit_freshness_warning(
        root, [entry.session for entry in indexed], explicit_archive=explicit_archive
    )
    return 0


def _format_header(target: IndexedSession, note: str | None) -> str:
    """Return the lines above the entries, with any reader ``note``."""
    agent = sanitize_line(target.session.agent or "-")
    header = f"session: {target.short_id}  agent: {agent}\n"
    return f"{header}note: {sanitize_line(note)}\n" if note else header


def _read_context(
    target: IndexedSession, harnesses: Mapping[str, Harness]
) -> SessionContext:
    """Return the context of ``target``.

    Raises:
      OSError: The session cannot be read.
    """
    harness = harnesses[target.session.agent or ""]
    try:
        return harness.context(target.session)
    except Exception as error:
        raise OSError(f"cannot read session {target.short_id}: {error}") from error


def _choose_entry(entries: Sequence[ContextEntry], item: int) -> ContextEntry:
    """Return entry number ``item``, or raise :class:`UsageError`."""
    for entry in entries:
        if entry.number == item:
            return entry
    if not entries:
        raise UsageError("--item cannot be used: the session has no added context.")
    raise UsageError(f"--item must be from 1 to {len(entries)}, got {item}.")


def _format_list(entries: Sequence[ContextEntry]) -> list[str]:
    """Return one line per entry: number, longest version, repetitions, and name."""
    if not entries:
        return ["No added context found in this session."]
    lines = [f"{'item':>4}  {'chars':>7}  {'times':>5}  {'versions':>8}  name"]
    for entry in entries:
        name = shorten_name(sanitize_line(entry.name))
        lines.append(
            f"{entry.number:>4}  {entry.longest:>7}  {entry.times:>5}  "
            f"{len(entry.versions):>8}  {name}"
        )
    return lines


def _format_entry(entry: ContextEntry, max_chars: int) -> list[str]:
    """Return the heading and the indented versions of one entry."""
    texts = [sanitize_multiline(version.text) for version in entry.versions]
    limited = limit_texts(texts, max_chars)
    lines = [f"item {entry.number}: {shorten_name(sanitize_line(entry.name))}"]
    for number, (text, _) in enumerate(limited, start=1):
        version = entry.versions[number - 1]
        stamp = format_optional_timestamp(version.first)
        since = f", first {stamp}" if stamp else ""
        lines.append(
            f"\nversion {number} of {len(entry.versions)} "
            f"(saved {version.times}x{since}):"
        )
        lines.append(indent_archived_text(text))
    if hidden := len(entry.versions) - len(limited):
        lines.append(f"\n[{hidden} more versions; pass --max-chars 0]")
    return lines


def _next_command(
    entries: Sequence[ContextEntry],
    chosen: ContextEntry | None,
    target: IndexedSession,
    explicit_archive: Path | None,
) -> str | None:
    """Suggest printing the longest entry after a list."""
    if chosen is not None or not entries:
        return None
    longest = max(entries, key=lambda entry: entry.longest)
    return format_cli_command(
        ["context", "--item", str(longest.number)],
        explicit_archive=explicit_archive,
        positionals=(target.short_id,),
    )
