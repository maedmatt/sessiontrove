# Sessiontrove

Sessiontrove copies the session files of coding-agent harnesses into a private archive. `README.md` describes the behavior and the steps to add a harness.

## Layout

- `src/sessiontrove/harness.py`: the `Harness` interface and the `Host` and `Source` dataclasses.
- `src/sessiontrove/harnesses/`: one module per harness. Each module defines `HARNESS`.
- `src/sessiontrove/registry.py`: loads every module in `harnesses/`.
- `src/sessiontrove/archive.py`: copies the files that the harnesses name.
- `src/sessiontrove/cli.py`: the `sessiontrove` command.
- `tests/test_<module>.py`: one test file per module. Shared builders are in `tests/conftest.py`.

## Rules

- Always use `uv run`, not `python`.
- Run `make check` before committing. Do not commit code that fails type checking.
- Run `make test` before opening a pull request.
- The line length limit is 88 columns for code, comments, and docstrings. Code is indented with four spaces.
- Avoid imports inside functions unless they are strictly necessary, for example to break a circular import.
- A new harness is a new file in `src/sessiontrove/harnesses/` plus its test file. Do not add harness-specific code to `archive.py`, `registry.py`, or `cli.py`.
- The package has no runtime dependencies. Keep it that way unless the user agrees to add one.
- Never read, copy, or commit real conversation archives into this repository. Tests build their inputs under `tmp_path`.
