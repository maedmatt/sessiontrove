# Sessiontrove

Sessiontrove copies local coding-agent conversations into one private archive. It keeps each agent's raw format, updates changed files, never deletes an archived file when the original disappears, and keeps the previous archived copy under `.previous` whenever a replacement file is shorter or a SQLite snapshot loses a table or row.

It does not upload or normalize conversations. You can search and read the archive from the shell, or browse it locally in the built-in web viewer.

>[!IMPORTANT] 
>**For now, its purpose is simple**: preserve your own conversations as source data you could later use to fine-tune future agents on how you work.

## Archive location

Every command reads or writes the same archive location, resolved in order:

1. `--archive PATH` on the command line
2. `SESSIONTROVE_ARCHIVE` in the environment
3. `~/.sessiontrove` by default

If the archive directory does not exist yet, reading commands report the missing path and tell you to run `sessiontrove archive`.

## Archive

Sessiontrove requires Python 3.14 or newer and [uv](https://docs.astral.sh/uv/). Install the command:

```bash
uv tool install git+https://github.com/maedmatt/sessiontrove
```

Then run it:

```bash
sessiontrove archive --archive ~/Backups/agent-sessions --machine macbookpro-m4
```

Or use the default `~/.sessiontrove` archive directly:

```bash
sessiontrove archive
```

The machine name creates a stable top-level directory, such as `agent-sessions/macbookpro-m4`, so several computers can share one archive. Use the same name on every run; without `--machine`, the hostname is used. Missing agents are skipped automatically. Archive directories use mode `0700`, and copied files use `0600`.

`--dry-run` counts the files a run would copy and writes nothing. `--agent codex` archives one agent only and can be repeated. `--json` prints the report as JSON. A file that cannot be read is reported on stderr and the run continues with the rest; the exit code is then `1`.

`uv tool upgrade sessiontrove` updates an installed copy. From a clone of this repository, `uv run sessiontrove ...` runs it without installing, and `uv tool install --reinstall .` installs your local changes.

## Search and read from the shell

Run `sessiontrove` with no arguments for a short command overview, or `sessiontrove <command> --help` for full options.

```bash
sessiontrove stats --by agent
sessiontrove stats --by sender --from agents
sessiontrove list --limit 10 --from user
sessiontrove search "rate limit" --project . --since 30d
sessiontrove search --from agents
sessiontrove show a1b2c3d4 --turns 12-15
sessiontrove show a1b2c3d4 --turns 12 --tools --match apply_patch
```

- `stats` summarizes sessions, turns, messages, and first/last activity grouped by `--by agent` (default), `project`, or `sender`, using the same filters as `list`.
- `list` shows recent sessions ordered by last activity (file modification time, or per-session update time for multi-session stores) with their short id, local activity date, agent, starter author, turn count, and working directory. `list --from WHO` filters by who started the session; use `stats --by sender` or `search --from WHO` for all messages.
- `search [TEXT]` matches whole words case-insensitively in any order (put double quotes around a phrase), and automatically falls back to matching inside longer words with a one-line notice when whole words find nothing. By default `search` covers message text only; pass `--tools` for tool calls/output and `--reasoning` for model reasoning. When nothing matches in messages, `search` checks tool output and reasoning in the same scan and reports their counts with a suggested command. Each session prints at most 3 hits (newest activity first) followed by `+N more in this session` and a `show` command; `--limit` counts hits as printed. Each hit prints the message's own local date and time (omitted when a store has none), with the timezone named once. `TEXT` may be omitted when at least one filter is given.
- `list`, `search`, and `stats` share the same filters: `--agent NAME` (repeatable; unknown names fail with exit 2 and list valid agents), `--project NAME` (exact folder name when one exists, naming excluded sibling folders and `--project '*NAME*'` to include them, otherwise path substring, `.`, or path), `--since` (last activity: `7d`, `24h`, or `2026-12-01`), `--from WHO` (`user`, `agents`, `system`, or a sender agent's name), and `--limit N` (`0` for no limit). Suggested `Next:` commands preserve active filters, and when filters leave zero sessions, commands report what exists just outside them.
- `show ID` prints the conversation for a short id (the last 8 characters of the agent's session id, longer when ambiguous), full native id, or unique substring, naming the author and local timestamp (when recorded) of every message (`user`, `agent (NAME)`, `system`, or `assistant`) with the timezone named once in the header. `show --from WHO` prints only messages from `WHO` (omitting assistant replies; drop `--from` to read the full turn). Turns start at each user or agent message and are numbered from 1 in file order; system messages stay inside the current turn, and records before turn 1 are turn 0. Pass `--match TEXT` to print only matching items (whole words first, automatic substring fallback), showing ~600-character context windows around matches (nearby matches joined, omitted characters named) unless `--full` is passed. Output stops at `--max-chars` (default `20000`, `0` for all) at a turn or message boundary and prints the exact continuation command. Without `--match`, tool inputs and outputs are cut to 1000 characters unless `--full`; reasoning is omitted unless `--reasoning`, and images or attachments are named without printing binary data.
- Message authors are derived from harness metadata and text markers such as `[from NAME]`. A text marker is plain text and proves nothing about who really wrote a message.
- Add `--json` on `archive`, `list`, `search`, `show`, or `stats` for structured JSON using consistent field names (`total_sessions`, `matched_sessions`, `total`, `shown`, `turns`, `author`, `sender`, `next`).
- Reading commands print a one-line note on stderr when the archive is older than a day, pointing to `sessiontrove archive`.

## Use it from an agent

Sessiontrove ships its agent skill inside the CLI so instructions always match the installed version:

```bash
sessiontrove --skill
```

To expose the skill to coding agents that discover skills from disk, copy or symlink [`skills/sessiontrove/SKILL.md`](skills/sessiontrove/SKILL.md) into your skills directory:

```bash
mkdir -p ~/.agents/skills/sessiontrove
cp skills/sessiontrove/SKILL.md ~/.agents/skills/sessiontrove/SKILL.md
```

For Claude Code, place the same file at `~/.claude/skills/sessiontrove/SKILL.md`. The pointer file checks that `sessiontrove` is installed and tells the agent to run `sessiontrove --skill`.

## View

```bash
sessiontrove view --archive ~/Backups/agent-sessions
```

This starts a read-only server on `127.0.0.1` with an automatic port and opens
the browser. Use `--port` to pick a port and `--no-browser` to only print the
URL. The viewer shows a searchable session list sorted by last activity and,
per session, the conversation, reasoning, tool calls and results, the branch
tree, and basic metadata such as model and cost. Message cards label and color
`user`, peer agent senders, and `system` messages distinctly in both themes,
and an author filter (`All`, `User`, `Agents`, `System`) is remembered in the
browser: `User` hides agent-started sessions and folds other messages into one
expandable line so nothing disappears silently. What the agent did within a
turn starts collapsed behind a one-line summary; open blocks one at a time, or
everything at once with the expand-all button or the `e` key. Records the
viewer does not recognize fall back to their raw JSON. It follows the system
light or dark preference and ships the [Fira Code](https://github.com/tonsky/FiraCode)
font, which is redistributed under the SIL Open Font License.

The viewer never modifies the archive: sessions are parsed in memory only when
opened, symlinks are ignored, and files outside the archive are never served.
It serves no external resources and makes no network requests beyond your own
localhost.

A downloaded ChatGPT data export can also be viewed directly. Point the viewer
at the directory containing `conversations-000.json`, its parent, or an archive
root containing `chatGPT/<export-date>`:

```bash
sessiontrove view --archive ~/Downloads/chatgpt-export
```

Images present in the export are shown in the conversation. Audio files get a
local player, while PDFs and other attachments get local open or download
links. This only reads the export; the `archive` command does not copy it yet.

The interface is agent-neutral: each agent has a small reader that adapts its
native session format to the records the viewer renders. Readers exist for all
supported agents (Amp, Antigravity CLI, ChatGPT, Claude Code, Codex, Grok, OMP,
OpenClaw, OpenCode, and Pi); further agents can be added the same way. OMP and
OpenClaw store Pi-format sessions, so their readers share the Pi core. When an
archive holds several machines, a selector in the sidebar narrows the list to
one.

## Supported agents

| Agent | Session data |
| --- | --- |
| Amp | `threads/*.json` and `history.jsonl` under `~/.local/share/amp` (or `$XDG_DATA_HOME/amp` on Linux) |
| Antigravity CLI | Conversation databases, `brain` transcripts and step outputs, annotations, and `history.jsonl` under `~/.gemini/antigravity-cli` |
| ChatGPT | Downloaded data exports containing `conversations-*.json`; viewed directly |
| Claude Code | Project transcripts with their `tool-results`, and `history.jsonl`, under `$CLAUDE_CONFIG_DIR` or `~/.claude` |
| Codex | `sessions`, `archived_sessions`, `history.jsonl`, and the thread-name index `session_index.jsonl` under `$CODEX_HOME` or `~/.codex` |
| Grok | `sessions`, `agent-host/sessions` databases and metadata, `agent-host/projects/*/agent-transcripts`, and `projects/*/agent-tools` under `$GROK_HOME` or `~/.grok` |
| Oh My Pi (OMP) | `sessions` and referenced media `blobs` under `$PI_CODING_AGENT_DIR` or `~/.omp/agent` |
| OpenClaw | Every agent's `sessions` directory under `$OPENCLAW_STATE_DIR/agents` or `~/.openclaw/agents` |
| OpenCode | `opencode.db` and legacy JSON files under `storage`, in `$XDG_DATA_HOME/opencode` or `~/.local/share/opencode` |
| Pi | `sessions` under `$PI_CODING_AGENT_DIR` or `~/.pi/agent` |

Claude, Codex, and Amp history files hold long-lived user prompts; project, thread, and rollout files hold the full transcripts. Codex compresses finished rollouts to `.jsonl.zst`, and both forms are archived. Antigravity CLI, Grok, and OpenCode keep conversations in SQLite databases, which are copied as consistent snapshots even while the agent is running. Note that `opencode.db` also contains `account` and `credential` tables, so treat an archive containing OpenCode data as holding credentials as well as conversations. The OpenCode viewer reads `opencode.db` and does not read legacy JSON files under `storage`. Before replacing an archived copy, Sessiontrove moves the old copy into `<archive>/<machine>/<agent>/.previous` whenever a plain file shrinks or a SQLite snapshot drops a table or a row's primary key (skipping virtual and shadow tables). Pi and OMP read the same `PI_CODING_AGENT_DIR` and `PI_CODING_AGENT_SESSION_DIR` variables; if you set one, both tools share that directory and it is archived for both. OpenClaw archives include its session index, transcripts, reset and deleted sessions, trajectories, caches, and migration or repair artifacts. Grok skips its `session_search.sqlite` index, and Amp skips `secrets.json`. Temporary and lock files are skipped.

### Keep Claude Code transcripts

Claude Code deletes local transcripts after 30 days by default. Sessiontrove cannot archive a transcript that Claude Code has already deleted. 
> [!WARNING]
> Set a long retention period in `~/.claude/settings.json` before relying on the archive:
```json
{
  "cleanupPeriodDays": 36500
}
```
`36500` keeps transcripts for roughly 100 years. Claude Code has no "forever" value: the minimum is `1`, and `0` is invalid. See the official [`cleanupPeriodDays`](https://code.claude.com/docs/en/settings-reference#cleanupperioddays) reference.

### Keep Codex history

Codex has no documented retention setting for full rollout files. Its separate prompt history is saved without a size limit by default. To make that behavior explicit, use this in `~/.codex/config.toml`:

```toml
[history]
persistence = "save-all"
```

Do not set `history.max_bytes` if you want to retain every prompt: Codex drops the oldest entries when that limit is reached. This setting controls `history.jsonl`, not the full rollouts under `sessions` and `archived_sessions`. See the official [Codex configuration reference](https://developers.openai.com/codex/config-reference).

## Add an agent

Each agent is one module in `src/sessiontrove/harnesses/`, and Sessiontrove loads every module in that directory. Supporting a new agent means adding one file; nothing else changes. A module subclasses `Harness`, lists where the agent keeps its sessions, and exposes an instance as `HARNESS`:

```python
"""Example harness."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, JsonObject, Source
from sessiontrove.harnesses._common import (
    chain_records,
    format_preview,
    iter_head_records,
    iter_json_lines,
    iter_sessions,
    list_files,
    non_empty_str,
    real_dir,
    safe_convert,
    unreadable_line_record,
)
from sessiontrove.records import (
    AssistantRecord,
    Record,
    RecordHeader,
    Session,
    TextPart,
    Transcript,
    UnknownRecord,
    UserRecord,
)


class Example(Harness):
    """Session transcripts of Example."""

    name = "example"

    def sources(self, host: Host) -> Sequence[Source]:
        example_dir = host.resolve_directory("EXAMPLE_HOME", host.home / ".example")
        return (
            Source(
                path=example_dir / "sessions",
                target=Path("sessions"),
                patterns=("*.jsonl",),
            ),
        )

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        return iter_sessions(list_files(real_dir(store_dir, "sessions")), _summarize)

    def parse(self, session: Session) -> Transcript:
        records: list[Record] = []
        with open(session.path, encoding="utf-8", errors="replace") as handle:
            for number, line, record in iter_json_lines(handle):
                if record is None:
                    records.append(unreadable_line_record(number, line))
                    continue
                header = RecordHeader(
                    id=f"line-{number}",
                    timestamp=non_empty_str(record.get("timestamp")),
                )
                records.extend(
                    safe_convert(
                        lambda r=record, h=header: _convert(r, h), header, record
                    )
                )
        return Transcript(
            agent=self.name,
            records=chain_records(records),
            session_id=session.name,
            started=session.started,
        )


def _summarize(path: Path) -> Session | None:
    """Return the session row of one file, or None when empty."""
    has_record = False
    started: str | None = None
    preview = ""
    with open(path, encoding="utf-8", errors="replace") as handle:
        for record in iter_head_records(handle):
            if record is None:
                continue
            has_record = True
            if not isinstance(record, dict):
                continue
            started = started or non_empty_str(record.get("timestamp"))
            if not preview and record.get("role") == "user":
                preview = format_preview(non_empty_str(record.get("text")) or "")
            if started and preview:
                break
    if not has_record:
        return None
    return Session(path=path, name=path.stem, started=started, preview=preview)


def _convert(record: JsonObject, header: RecordHeader) -> Record:
    """Convert one parsed JSONL record into a viewer record."""
    role = record.get("role")
    parts = (TextPart(text=non_empty_str(record.get("text"))),)
    if role == "user":
        return UserRecord(header=header, parts=parts)
    if role == "assistant":
        return AssistantRecord(header=header, parts=parts)
    return UnknownRecord(header=header, raw=record)


HARNESS = Example()
```

`name` is the agent's directory inside `<archive>/<machine>`. `host` gives the home directory, the environment, and the platform of the computer. Each `Source` is a file or directory tree to copy: `path` on this computer, `target` inside the agent's directory, and optional `patterns` and `exclude_patterns`. A pattern without `/` is matched against the file name, and one with `/` against the path below `path`. `kind="sqlite"` marks files that are SQLite databases, so they are copied as consistent snapshots. Sources that do not exist are skipped. Modules whose names start with an underscore are not loaded, so shared code can live there. `tests/test_omp.py` is the shortest test to copy, and `harnesses/antigravity_cli.py` shows every option in use.

To show the agent's sessions in the viewer, the same class implements `find_sessions(store_dir)` and `parse(session)`. `find_sessions(store_dir)` yields a `Session` for each session in one harness directory of one machine, setting `path` and any list fields (`name`, `session_id`, `title`, `preview`, `started`, `cwd`, plus `key` when one file holds several sessions). `scan_archive()` fills in `id`, `agent`, and `machine`, skips symlinked store directories and session files, and isolates failing harnesses. `parse(session)` returns a `Transcript` of typed records from `sessiontrove.records` and raises `OSError` when the session cannot be read. Linear formats link records with `chain_records()`, while tree formats set `parent_id` on each `RecordHeader` directly. `asset(session, filename)` is optional and serves attachments, and `store_dirs(root)` is optional for stores outside `<machine>/<name>`. An agent without `find_sessions` and `parse` is archived but not listed in the viewer. Shared file, JSONL, SQLite, URI, timestamp, guard, and chaining helpers live in `harnesses/_common.py`, and shared Anthropic-style content-block converters live in `harnesses/_blocks.py`. `harnesses/amp.py` is the shortest standalone reader to copy, `harnesses/pi.py` with `harnesses/_pi_format.py` shows how Pi-format harnesses share a reader, and `static/viewer.css` holds optional per-agent tag colors.

## Development

```bash
make check   # ruff, ty, pyright
make test    # pytest
```

Conversation archives can contain prompts, code, tool output, local paths, and secrets. Keep them outside this repository and do not make them public.

Sessiontrove is available under the [MIT License](LICENSE).
