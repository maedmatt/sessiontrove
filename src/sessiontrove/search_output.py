"""Plain-text and JSON output formatters for ``sessiontrove search``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sessiontrove.filter_hints import OutsideHint
from sessiontrove.search_engine import OtherScopeCounts, SearchHit, SessionHitGroup
from sessiontrove.session_filters import ProjectMatchNote
from sessiontrove.text_format import (
    encode_json,
    format_optional_timestamp,
    format_timezone_label,
    parse_timestamp,
    sanitize_line,
)

_MAX_HIDDEN_TURNS = 12


@dataclass(frozen=True, slots=True)
class SearchReport:
    """Completed search results ready for plain-text or JSON rendering."""

    root: Path
    text: str | None
    filter_desc: str
    include_tools: bool
    include_reasoning: bool
    total_sessions: int
    matched_sessions: int
    hits: tuple[SearchHit, ...]
    groups: tuple[SessionHitGroup, ...]
    shown: tuple[SearchHit, ...]
    more_commands: dict[str, str]
    prefix_fallback: bool
    other_scopes: OtherScopeCounts | None
    project_note: ProjectMatchNote | None
    outside: OutsideHint | None
    suggestions: tuple[str, ...]
    next_cmd: str | None
    skipped: int = 0


def print_search_text(report: SearchReport) -> None:
    """Print search hits or tailored no-match guidance as compact plain text."""
    if not report.shown:
        _print_no_matches(report)
        return

    if report.prefix_fallback and report.text is not None:
        print(
            f"No whole-word matches for {sanitize_line(report.text)!r}; "
            "showing matches at the start of longer words."
        )

    for group in report.groups:
        for hit in group.hits:
            _print_hit(hit)
        if group.more_count > 0:
            turns_label = _format_hidden_turns(group.hidden_turns)
            more_cmd = report.more_commands.get(group.item.short_id)
            if more_cmd is not None:
                print(
                    f"+{group.more_count} more in this session: "
                    f"{turns_label}; {more_cmd}"
                )
            else:
                print(f"+{group.more_count} more in this session: {turns_label}")

    tz_note = _hits_timezone_note(report.shown)
    print(
        f"Showing {len(report.shown)} of {len(report.hits)} matches "
        f"(searched {report.matched_sessions} sessions{tz_note})."
    )
    if report.project_note is not None:
        print(report.project_note.message)
    if report.next_cmd is not None:
        print(f"Next: {report.next_cmd}")


def print_search_json(report: SearchReport) -> None:
    """Print the ``search`` payload as JSON."""
    payload: dict[str, Any] = {
        "archive": str(report.root),
        "query": report.text,
        "tools": report.include_tools,
        "reasoning": report.include_reasoning,
        "total_sessions": report.total_sessions,
        "matched_sessions": report.matched_sessions,
        "total": len(report.hits),
        "shown": len(report.shown),
        "skipped": report.skipped,
        "matches": _serialize_matches(report.groups, report.more_commands),
        "next": report.next_cmd,
    }
    _attach_optional_json_fields(payload, report)
    print(encode_json(payload))


def _print_no_matches(report: SearchReport) -> None:
    """Print tailored no-match guidance when search finds zero hits."""
    scope = _scope_label(
        include_tools=report.include_tools,
        include_reasoning=report.include_reasoning,
    )
    other_summary = (
        _format_other_scopes(report.other_scopes) if report.matched_sessions > 0 else ""
    )
    if report.text is not None:
        print(
            f"No matches for {sanitize_line(report.text)!r} in {scope} "
            f"across {report.matched_sessions} sessions"
            f"{report.filter_desc}.{other_summary}"
        )
    else:
        print(
            f"No messages matched across {report.matched_sessions} sessions"
            f"{report.filter_desc}."
        )
    if report.project_note is not None:
        print(report.project_note.message)
    if report.outside is not None:
        print(report.outside.message)
    elif report.suggestions:
        print(f"Try: {'; '.join(report.suggestions)}.")
    if report.next_cmd is not None:
        print(f"Next: {report.next_cmd}")


def _print_hit(hit: SearchHit) -> None:
    """Print one formatted search hit and its snippet."""
    session = hit.item.session
    short_id = sanitize_line(hit.item.short_id)
    agent = sanitize_line(session.agent or "-")
    date_str = format_optional_timestamp(hit.timestamp)
    author_label = (
        f"agent ({sanitize_line(hit.sender)})"
        if hit.author == "agent" and hit.sender
        else sanitize_line(hit.author)
    )
    source_tag = f"  [{hit.source}]" if hit.source != "message" else ""
    cwd = sanitize_line(session.cwd or "-")
    fields = [short_id, f"t{hit.turn}", agent]
    if date_str is not None:
        fields.append(date_str)
    fields.append(f"{author_label}{source_tag}")
    fields.append(cwd)
    print("  ".join(fields))
    print(f"  {hit.snippet}")


def _serialize_matches(
    groups: Sequence[SessionHitGroup], more_commands: dict[str, str]
) -> list[dict[str, Any]]:
    """Serialize capped session hit groups into flat JSON match entries."""
    matches: list[dict[str, Any]] = []
    for group in groups:
        for index, hit in enumerate(group.hits):
            entry: dict[str, Any] = {
                "id": hit.item.short_id,
                "native_id": hit.item.native_id,
                "turn": hit.turn,
                "role": hit.role,
                "author": hit.author,
                "sender": hit.sender,
                "source": hit.source,
                "agent": hit.item.session.agent,
                "machine": hit.item.session.machine,
                "timestamp": hit.timestamp,
                "started": hit.item.session.started,
                "updated": hit.item.session.updated,
                "cwd": hit.item.session.cwd,
                "snippet": hit.snippet,
            }
            if group.more_count > 0 and index == len(group.hits) - 1:
                entry["more_in_session"] = group.more_count
                entry["more_turns"] = list(group.hidden_turns)
                more_cmd = more_commands.get(group.item.short_id)
                if more_cmd is not None:
                    entry["more_command"] = more_cmd
            matches.append(entry)
    return matches


def _attach_optional_json_fields(payload: dict[str, Any], report: SearchReport) -> None:
    """Attach optional timezone, fallback, scope-count, and hint fields to JSON."""
    parsed_dts = [
        dt for hit in report.shown if (dt := parse_timestamp(hit.timestamp)) is not None
    ]
    if parsed_dts:
        payload["timezone"] = format_timezone_label(parsed_dts)
    if report.text is not None and report.shown:
        payload["match_mode"] = "prefix" if report.prefix_fallback else "whole_word"
    other_dict = _other_scopes_dict(report)
    if other_dict:
        payload["other_scopes"] = other_dict
    if report.project_note is not None:
        payload["project_note"] = report.project_note.message
    if report.outside is not None:
        payload["note"] = report.outside.message
    if not report.shown and report.suggestions:
        payload["suggestions"] = list(report.suggestions)


def _other_scopes_dict(report: SearchReport) -> dict[str, int]:
    """Build the optional ``other_scopes`` JSON map for zero-match searches."""
    if report.shown or report.other_scopes is None or report.matched_sessions == 0:
        return {}
    result: dict[str, int] = {}
    if report.other_scopes.tools is not None:
        result["tools"] = report.other_scopes.tools
    if report.other_scopes.reasoning is not None:
        result["reasoning"] = report.other_scopes.reasoning
    return result


def _hits_timezone_note(hits: Sequence[SearchHit]) -> str:
    """Return ``', times in TZ'`` when any hit has a timestamp, else ``''``."""
    parsed = [dt for hit in hits if (dt := parse_timestamp(hit.timestamp)) is not None]
    if not parsed:
        return ""
    return f", times in {format_timezone_label(parsed)}"


def _scope_label(*, include_tools: bool, include_reasoning: bool) -> str:
    """Describe which parts of transcripts were searched."""
    parts = ["messages"]
    if include_tools:
        parts.append("tools")
    if include_reasoning:
        parts.append("reasoning")
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def _format_hidden_turns(turns: Sequence[int]) -> str:
    """Format up to 12 hidden turn numbers, plus the count of any remainder."""
    if len(turns) == 1:
        return f"turn {turns[0]}"
    shown = ", ".join(str(turn) for turn in turns[:_MAX_HIDDEN_TURNS])
    rest = len(turns) - _MAX_HIDDEN_TURNS
    if rest > 0:
        return f"turns {shown}, +{rest} more"
    return f"turns {shown}"


def _format_other_scopes(other_scopes: OtherScopeCounts | None) -> str:
    """Format excluded-scope match counts for the zero-match line."""
    if other_scopes is None:
        return ""
    parts: list[str] = []
    if other_scopes.tools is not None:
        parts.append(f"{other_scopes.tools} in tool output")
    if other_scopes.reasoning is not None:
        parts.append(f"{other_scopes.reasoning} in reasoning")
    return f" {', '.join(parts)}." if parts else ""
