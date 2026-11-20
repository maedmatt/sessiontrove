# Sessiontrove

Sessiontrove copies the conversations that coding agents store on your computer into one private archive directory. It supports Claude Code, Codex, Pi, Oh My Pi, and OpenClaw. This README calls each of these programs a harness, which means the program that runs an agent and writes its sessions to disk.

Sessiontrove copies every file in the format the harness wrote. It does not convert or upload conversations. Each run copies the files that are new or changed since the last run. Sessiontrove never deletes an archived file, so a conversation stays in the archive after the harness deletes the original.

The `view` command shows the archived conversations in your browser. It runs a web server on your computer only.

> [!IMPORTANT]
> The archive preserves your own conversations as source data that you could later use to fine-tune agents on how you work.

## Install

Sessiontrove needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. Install the `sessiontrove` command from GitHub:

```bash
uv tool install git+https://github.com/maedmatt/sessiontrove
```

Update an installed copy with `uv tool upgrade sessiontrove`.

To install from a clone of this repository, run `uv tool install .` in the clone. After you pull new commits, run `uv tool install --reinstall .` so that uv rebuilds the command.

## Archive sessions

```bash
sessiontrove archive ~/Backups/agent-sessions --machine macbookpro-m4
```

The first argument is the archive directory. `--machine` names the computer the sessions come from. Sessiontrove puts everything under a directory with that name, so several computers can share one archive. Use the same name on every run from the same computer.

```
agent-sessions/
  macbookpro-m4/
    claude-code/
    codex/
    pi/
  linux-workstation/
    codex/
```

Sessiontrove prints the number of files it copied for each harness and skips a harness that has no data on the computer:

```
claude-code: 12 files updated
codex: 3 files updated
```

Sessiontrove sets mode `0700` on the archive and machine directories and mode `0600` on every copied file. It does not follow symbolic links. It refuses an archive directory that lies inside a directory it copies from.

## View the archive

```bash
sessiontrove view ~/Backups/agent-sessions
```

The `view` command starts a web server on `127.0.0.1` and opens the archive in your browser. The server picks a free port. `--port` sets the port, and `--no-browser` prints the address without opening the browser. Press Ctrl+C to stop the server.

The page lists every session in the archive. A search field, one filter per harness, and a machine selector narrow the list. The machine selector appears when the archive holds more than one machine. An open session shows the conversation, the reasoning, the tool calls and their results, the branch tree, and metadata such as the model and the cost. The steps of the agent inside one turn start collapsed behind a one-line summary. Click a step to open it, or press `e` to open all steps. The viewer shows a record that it does not recognize as raw JSON. The page follows the light or dark setting of your system. It includes the [Fira Code](https://github.com/tonsky/FiraCode) font, which is distributed under the SIL Open Font License.

The viewer does not change the archive. The server answers only `GET` requests, parses a session in memory when you open it, ignores symbolic links, and serves no file outside the directory you passed. The page loads nothing from the internet.

### ChatGPT data exports

The viewer also reads a data export downloaded from ChatGPT. Pass the directory that contains `conversations-000.json`, the parent of that directory, or an archive directory that contains `chatGPT/<export-date>`:

```bash
sessiontrove view ~/Downloads/chatgpt-export
```

The viewer shows the images of the export inside the conversation, plays audio files in the page, and links PDFs and other attachments so that you can open or download them. The `archive` command does not copy ChatGPT exports.

## Supported harnesses

| Harness | Session data |
| --- | --- |
| Claude Code | Project transcripts and `history.jsonl` under `$CLAUDE_CONFIG_DIR` or `~/.claude` |
| Codex | `~/.codex/sessions`, `~/.codex/archived_sessions`, `~/.codex/history.jsonl`, and the thread-name index `~/.codex/session_index.jsonl` |
| Oh My Pi (OMP) | `sessions` and the media `blobs` that sessions reference, under `$PI_CODING_AGENT_DIR` or `~/.omp/agent` |
| OpenClaw | The `sessions` directory of every agent under `$OPENCLAW_STATE_DIR/agents` or `~/.openclaw/agents` |
| Pi | `~/.pi/agent/sessions` |

The Claude Code and Codex `history.jsonl` files hold the prompts you typed. The project and rollout files hold the full transcripts. Codex compresses finished rollouts to `.jsonl.zst` files, and Sessiontrove copies both the plain and the compressed files. For OpenClaw, Sessiontrove copies the whole `sessions` directory: the session index, transcripts, reset and deleted sessions, trajectories, caches, and migration or repair files. For OMP and OpenClaw it skips `*.lock` and `*.tmp` files.

### Keep Claude Code transcripts

Claude Code deletes local transcripts after 30 days by default. Sessiontrove cannot archive a transcript that Claude Code has already deleted.

> [!WARNING]
> Set a long retention period in `~/.claude/settings.json` before you rely on the archive.

```json
{
  "cleanupPeriodDays": 36500
}
```

`36500` keeps transcripts for about 100 years. Claude Code has no value that means forever. The minimum is `1`, and `0` is invalid. See the [`cleanupPeriodDays`](https://code.claude.com/docs/en/settings-reference#cleanupperioddays) reference.

### Keep Codex history

Codex documents no retention setting for the full rollout files. By default it saves the prompt history in `history.jsonl` without a size limit. To state that default in `~/.codex/config.toml`:

```toml
[history]
persistence = "save-all"
```

Leave `history.max_bytes` unset if you want to keep every prompt, because Codex drops the oldest entries when the file reaches that limit. The `[history]` settings apply to `history.jsonl` only, not to the rollouts under `sessions` and `archived_sessions`. See the [Codex configuration reference](https://developers.openai.com/codex/config-reference).

## Add a harness

Each harness is one module in `src/sessiontrove/harnesses/`. To support a new harness, add one file there. No other file changes, because Sessiontrove loads every module in that directory.

As an example, suppose a harness named Example keeps its sessions as `.jsonl` files under `~/.example/sessions`, and the variable `EXAMPLE_HOME` can move that directory. Its module is `src/sessiontrove/harnesses/example.py`:

```python
"""Example harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from sessiontrove.harness import Harness, Source, resolve_directory


class Example(Harness):
    """Session transcripts of Example."""

    name = "example"

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        example_dir = resolve_directory(environ, "EXAMPLE_HOME", home / ".example")
        return (
            Source(
                path=example_dir / "sessions",
                target=Path("sessions"),
                patterns=("*.jsonl",),
            ),
        )


HARNESS = Example()
```

The module has three parts:

- `name` is the directory of the harness inside `<archive>/<machine>`. It may contain letters, numbers, dots, dashes, and underscores.
- `sources()` returns one `Source` for each file or directory tree to copy. `path` is the location on the computer, `target` is the location inside the directory of the harness, and `patterns` are globs matched against file names. `exclude_patterns` is optional and lists globs for files to skip. Sessiontrove skips a `Source` whose `path` does not exist.
- `HARNESS` is the instance that Sessiontrove loads. A module without it fails with an error that names the module.

Sessiontrove does not load a module whose name starts with an underscore. Use such a module for code that several harnesses share.

Add `tests/test_example.py` next to the other harness tests. `tests/test_pi.py` is the shortest one to copy.

## Development

```bash
make check   # ruff format, ruff check, ty, and pyright
make test    # pytest
```

Conversation archives can contain prompts, code, tool output, local paths, and secrets. Keep them outside this repository and do not publish them.

Sessiontrove is available under the [MIT License](LICENSE).
