# Sessiontrove

Sessiontrove copies the session files of coding-agent harnesses into a private archive and shows the archive in a web viewer that runs on the same computer. `README.md` describes the behavior and the steps to add a harness.

## Layout

- `src/sessiontrove/harness.py`: the `Harness` interface and the `Host`, `Source`, `SessionRef`, and `Asset` dataclasses. `sources()` serves the `archive` command. `find()`, `parse()`, and `asset()` serve the viewer.
- `src/sessiontrove/harnesses/`: one module per harness. Each module defines `HARNESS`. Modules whose names start with an underscore hold code that several harnesses share.
- `src/sessiontrove/registry.py`: loads every module in `harnesses/`.
- `src/sessiontrove/archive.py`: copies the files that the harnesses name.
- `src/sessiontrove/viewer.py`: the web server of the `view` command. It gets its harnesses from `registry.py`.
- `src/sessiontrove/static/`: the viewer page.
- `src/sessiontrove/cli.py`: the `sessiontrove` command.
- `tests/test_<module>.py`: one test file per module. Shared builders are in `tests/conftest.py`.

## Rules

- Always use `uv run`, not `python`.
- Run `make check` before committing. Do not commit code that fails type checking.
- Run `make test` before opening a pull request.
- The line length limit is 88 columns for code, comments, and docstrings. Code is indented with four spaces.
- Avoid imports inside functions unless they are strictly necessary, for example to break a circular import.
- A new harness is a new file in `src/sessiontrove/harnesses/` plus its test file. Do not add harness-specific code to `archive.py`, `registry.py`, `viewer.py`, or `cli.py`.
- The package has one runtime dependency: `backports.zstd` on Python older than 3.14, which the Codex reader needs to read compressed rollouts. From Python 3.14 on, the standard library does that. Do not add another dependency unless the user agrees.
- Never read, copy, or commit real conversation archives into this repository. Tests build their inputs under `tmp_path`.
