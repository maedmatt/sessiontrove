# Sessiontrove

Sessiontrove copies local coding-agent conversations into one private archive. It keeps each agent's raw format, updates changed files, never deletes an archived file when the original disappears, and keeps the previous archived copy under `.previous` whenever a replacement file is shorter or a SQLite snapshot loses a table or row.

It does not upload, parse, or normalize conversations. 

>[!IMPORTANT] 
>**For now, its purpose is simple**: preserve your own conversations as source data you could later use to fine-tune future agents on how you work.

## Use

Sessiontrove requires Python 3.14 or newer and [uv](https://docs.astral.sh/uv/). Install the command:

```bash
uv tool install git+https://github.com/maedmatt/sessiontrove
```

Then run it:

```bash
sessiontrove archive ~/Backups/agent-sessions --machine macbookpro-m4
```

The machine name creates a stable top-level directory, such as `agent-sessions/macbookpro-m4`, so several computers can share one archive. Use the same name on every run; without `--machine`, the hostname is used. Missing agents are skipped automatically. Archive directories use mode `0700`, and copied files use `0600`.

`--dry-run` counts the files a run would copy and writes nothing. `--harness codex` archives one agent only and can be repeated. A file that cannot be read is reported on stderr and the run continues with the rest; the exit code is then `1`.

`uv tool upgrade sessiontrove` updates an installed copy. From a clone of this repository, `uv run sessiontrove ...` runs it without installing, and `uv tool install --reinstall .` installs your local changes.

## Supported agents

| Agent | Session data |
| --- | --- |
| Amp | `threads/*.json` and `history.jsonl` under `~/.local/share/amp` (or `$XDG_DATA_HOME/amp` on Linux) |
| Antigravity CLI | Conversation databases, `brain` transcripts and step outputs, annotations, and `history.jsonl` under `~/.gemini/antigravity-cli` |
| Claude Code | Project transcripts with their `tool-results`, and `history.jsonl`, under `$CLAUDE_CONFIG_DIR` or `~/.claude` |
| Codex | `sessions`, `archived_sessions`, `history.jsonl`, and the thread-name index `session_index.jsonl` under `$CODEX_HOME` or `~/.codex` |
| Grok | `sessions`, `agent-host/sessions` databases and metadata, `agent-host/projects/*/agent-transcripts`, and `projects/*/agent-tools` under `$GROK_HOME` or `~/.grok` |
| Oh My Pi (OMP) | `sessions` and referenced media `blobs` under `$PI_CODING_AGENT_DIR` or `~/.omp/agent` |
| OpenClaw | Every agent's `sessions` directory under `$OPENCLAW_STATE_DIR/agents` or `~/.openclaw/agents` |
| OpenCode | `opencode.db` and legacy JSON files under `storage`, in `$XDG_DATA_HOME/opencode` or `~/.local/share/opencode` |
| Pi | `sessions` under `$PI_CODING_AGENT_DIR` or `~/.pi/agent` |

Claude, Codex, and Amp history files hold long-lived user prompts; project, thread, and rollout files hold the full transcripts. Codex compresses finished rollouts to `.jsonl.zst`, and both forms are archived. Antigravity CLI, Grok, and OpenCode keep conversations in SQLite databases, which are copied as consistent snapshots even while the agent is running. Note that `opencode.db` also contains `account` and `credential` tables, so treat an archive containing OpenCode data as holding credentials as well as conversations. Before replacing an archived copy, Sessiontrove moves the old copy into `<archive>/<machine>/<agent>/.previous` whenever a plain file shrinks or a SQLite snapshot drops a table or a row's primary key (skipping virtual and shadow tables). Pi and OMP read the same `PI_CODING_AGENT_DIR` and `PI_CODING_AGENT_SESSION_DIR` variables; if you set one, both tools share that directory and it is archived for both. OpenClaw archives include its session index, transcripts, reset and deleted sessions, trajectories, caches, and migration or repair artifacts. Grok skips its `session_search.sqlite` index, and Amp skips `secrets.json`. Temporary and lock files are skipped.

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

from collections.abc import Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Host, Source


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


HARNESS = Example()
```

`name` is the agent's directory inside `<archive>/<machine>`. `host` gives the home directory, the environment, and the platform of the computer. Each `Source` is a file or directory tree to copy: `path` on this computer, `target` inside the agent's directory, and optional `patterns` and `exclude_patterns`. A pattern without `/` is matched against the file name, and one with `/` against the path below `path`. `kind="sqlite"` marks files that are SQLite databases, so they are copied as consistent snapshots. Sources that do not exist are skipped. Modules whose names start with an underscore are not loaded, so shared code can live there. `tests/test_pi.py` is the shortest test to copy, and `harnesses/antigravity_cli.py` shows every option in use.

## Development

```bash
make check   # ruff, ty, pyright
make test    # pytest
```

Conversation archives can contain prompts, code, tool output, local paths, and secrets. Keep them outside this repository and do not make them public.

Sessiontrove is available under the [MIT License](LICENSE).
