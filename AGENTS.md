# Sessiontrove

Sessiontrove copies the session files of coding-agent harnesses into a private archive and shows the archive in a web viewer that runs on the same computer. `README.md` describes the behavior and the steps to add a harness.

## Layout

- `src/sessiontrove/harness.py`: the `Harness` interface and the `Host`, `Source`, and `Asset` dataclasses. `sources()` serves the `archive` command. `find_sessions()`, `store_dirs()`, `parse()`, `context()`, and `asset()` serve the viewer.
- `src/sessiontrove/records.py`: the frozen dataclasses returned by readers (`Session`, `Transcript`, `RecordHeader`, records, and parts) and `to_json()`.
- `src/sessiontrove/scan.py`: `scan_archive()` and `list_machine_dirs()` for discovering archived sessions.
- `src/sessiontrove/harnesses/`: one module per harness. Each module defines `HARNESS`. Modules whose names start with an underscore hold shared code (`_common.py`, `_blocks.py`, `_pi_format.py`).
- `src/sessiontrove/registry.py`: loads every non-underscore module in `harnesses/`.
- `src/sessiontrove/archive.py`: `archive()`, `ArchiveReport`, `Failure`, source collection, and destination checks.
- `src/sessiontrove/source_files.py`: pattern matching and file listing for a `Source`.
- `src/sessiontrove/file_copy.py`: `ArchiveWriter`, change detection, and byte copy.
- `src/sessiontrove/previous_versions.py`: data-loss checks and `.previous` version retention.
- `src/sessiontrove/private_files.py`: private archive directories, file modes, and temporary files.
- `src/sessiontrove/sqlite_snapshot.py`: SQLite snapshot creation and data-loss comparison.
- `src/sessiontrove/mtime.py`: measuring and comparing the archive filesystem time step.
- `src/sessiontrove/viewer.py`: the web server of the `view` command. It gets its harnesses from `registry.py`.
- `src/sessiontrove/static/`: the viewer page.
- `src/sessiontrove/authors.py`: shared `user`/`agent`/`system` message-author classification and `--from` filter matching.
- `src/sessiontrove/session_context.py`: grouping of the `ContextItem` texts of a session by name, shared by `context` and the viewer.
- `src/sessiontrove/turns.py`: turn grouping (turns start at user or agent messages; system messages stay inside the turn), turn counting, and `--turns` range parsing shared by `list`, `search`, `show`, and `stats`.
- `src/sessiontrove/text_format.py`: control-character sanitization, local-time timestamp and timezone formatting, snippets, tool argument formatting, CLI command formatting, and strict JSON encoding.
- `src/sessiontrove/archive_query.py`: archive location resolution, option/agent validation, archive freshness checks, and shared parallel session-batch mapping.
- `src/sessiontrove/session_index.py`: session indexing, short IDs, ID lookup, shared transcript parsing, and shared session JSON metadata.
- `src/sessiontrove/project_filter.py`: exact-folder-first, wildcard, path-prefix, and substring matching for `--project`, plus sibling-folder notices.
- `src/sessiontrove/session_filters.py`: `SessionFilter`, `--since`/`--from`/`--project` filtering, and archive loading.
- `src/sessiontrove/filter_hints.py`: zero-match diagnostics describing sessions just outside active filters.
- `src/sessiontrove/search_query.py`: query parsing, whole-word and word-prefix matching, match-centered snippets, and `show --match` context-window excerpting.
- `src/sessiontrove/record_match.py`: record-level text extraction, record matching, and excluded-scope turn counting.
- `src/sessiontrove/search_engine.py`: parallel single-pass search (whole-word first, automatic word-prefix fallback, zero-match tool/reasoning counts, and 3-per-session capping).
- `src/sessiontrove/search_output.py`: plain-text and JSON output formatters for `search`.
- `src/sessiontrove/stats_engine.py`: parallel session, turn, message, and activity aggregation for `stats`.
- `src/sessiontrove/turn_render.py`: sanitized, bounded rendering of turns, message timestamps, tools, reasoning, images, attachments, `--from`, and `--match`.
- `src/sessiontrove/show_budget.py`: character-budget trimming and continuation command generation for `show`.
- `src/sessiontrove/schedule.py`: the `launchd` and `systemd` files and commands that run a backup twice a month.
- `src/sessiontrove/cmd_archive.py`, `cmd_list.py`, `cmd_search.py`, `cmd_show.py`, `cmd_stats.py`, `cmd_schedule.py`, `cmd_view.py`: one implementation module per CLI command.
- `src/sessiontrove/commands.py`: frozen command dataclasses, shared options, and the `tyro` parser.
- `src/sessiontrove/cli.py`: fast-path entry point (`--version`, `--skill`, overview) and lazy command dispatch.
- `src/sessiontrove/skill.md`: packaged skill instructions printed by `sessiontrove --skill`.
- `skills/sessiontrove/SKILL.md`: repository pointer skill for agents.
- `tests/test_<module>.py`: one test file per module (with `_pi_format.py` covered by `tests/test_pi.py`, `project_filter.py` and `filter_hints.py` by `tests/test_session_filters.py`, `record_match.py`, `search_engine.py`, and `search_output.py` by `tests/test_cmd_search.py`, `stats_engine.py` by `tests/test_cmd_stats.py`, `session_context.py` by `tests/test_cmd_context.py`, `cmd_schedule.py` by `tests/test_schedule.py`, and `turn_render.py` plus `show_budget.py` by `tests/test_cmd_show.py`). Shared builders are in `tests/conftest.py`.

## Rules

- Always use `uv run`, not `python`.
- Run `make check` before committing. Do not commit code that fails type checking.
- Run `make test` before opening a pull request.
- The line length limit is 88 columns for code, comments, and docstrings. Code is indented with four spaces.
- Avoid imports inside functions unless they are strictly necessary, for example to break a circular import.
- A new harness is a new file in `src/sessiontrove/harnesses/` plus its test file. Do not add harness-specific code to `archive.py`, `registry.py`, `viewer.py`, `cli.py`, or the command modules.
- The only runtime dependency is `tyro`. Keep it that way unless the user agrees to add one.
- Never read, copy, or commit real conversation archives into this repository. Tests build their inputs under `tmp_path`.
