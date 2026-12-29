"""Tests for the web server in :mod:`sessiontrove.viewer`."""

from __future__ import annotations

import errno
import json
import shutil
import socket
import subprocess
import threading
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from http.client import HTTPConnection
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from sessiontrove.harness import Harness, Host, Source
from sessiontrove.records import RecordHeader, Session, TextPart, Transcript, UserRecord
from sessiontrove.viewer import (
    _ENOBUFS_MAX_RETRIES,
    _WRITE_CHUNK_BYTES,
    ViewerServer,
    _activity_key,
    _send_bytes,
)

SESSION_LINES = [
    {
        "type": "session",
        "version": 3,
        "id": "sess-1",
        "timestamp": "2026-08-20T10:00:00.000Z",
        "cwd": "/home/user/project",
    },
    {
        "type": "message",
        "id": "a",
        "parentId": None,
        "timestamp": "2026-08-20T10:01:00.000Z",
        "message": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    },
]


CLAUDE_LINES = [
    {
        "type": "user",
        "uuid": "u1",
        "parentUuid": None,
        "sessionId": "sess-2",
        "timestamp": "2026-08-21T10:00:00.000Z",
        "cwd": "/home/user/project",
        "message": {"role": "user", "content": "hello claude"},
    },
]


@pytest.fixture
def archive_root(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    session = root / "mac/pi/sessions/project/a.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(
        "".join(json.dumps(line) + "\n" for line in SESSION_LINES), encoding="utf-8"
    )
    claude = root / "mac/claude-code/projects/proj/b.jsonl"
    claude.parent.mkdir(parents=True)
    claude.write_text(
        "".join(json.dumps(line) + "\n" for line in CLAUDE_LINES), encoding="utf-8"
    )
    secret = tmp_path / "secret.jsonl"
    secret.write_text(
        "".join(json.dumps(line) + "\n" for line in SESSION_LINES), encoding="utf-8"
    )
    (root / "mac/pi/sessions/link.jsonl").symlink_to(secret)
    return root


@contextmanager
def run_server(root: Path) -> Generator[ViewerServer]:
    """Serve ``root`` in a background thread until the caller is done."""
    server = ViewerServer(root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def server(archive_root: Path) -> Iterator[ViewerServer]:
    """A running viewer for an archive with one Pi and one Claude Code session."""
    with run_server(archive_root) as server:
        yield server


class NotesHarness(Harness):
    """A harness that reads ``.txt`` files, one session each."""

    name = "notes"

    def sources(self, host: Host) -> Sequence[Source]:
        return ()

    def find_sessions(self, store_dir: Path) -> Iterator[Session]:
        for path in sorted(store_dir.glob("*.txt")):
            yield Session(path=path, name=path.stem)

    def parse(self, session: Session) -> Transcript:
        text = session.path.read_text(encoding="utf-8")
        record = UserRecord(header=RecordHeader("1"), parts=(TextPart(text=text),))
        return Transcript(agent=self.name, records=(record,))


def get(
    server: ViewerServer,
    path: str,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Return the status, headers, and body of one GET request."""
    connection = HTTPConnection("127.0.0.1", server.server_address[1])
    try:
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def raw_get(
    server: ViewerServer, path: str, header_lines: Sequence[str]
) -> tuple[int, bytes]:
    """Send a raw HTTP/1.1 GET request with exact header lines."""
    port = server.server_address[1]
    request = (
        f"GET {path} HTTP/1.1\r\n"
        + "".join(f"{line}\r\n" for line in header_lines)
        + "Connection: close\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", port)) as sock:
        sock.sendall(request.encode("ascii"))
        chunks: list[bytes] = []
        while chunk := sock.recv(4096):
            chunks.append(chunk)
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    status = int(head.split(b"\r\n", 1)[0].split(b" ")[1])
    return status, body


def test_binds_to_localhost_and_serves_locked_down_pages(server: ViewerServer) -> None:
    """The page is served on 127.0.0.1 with the security headers."""
    assert server.server_address[0] == "127.0.0.1"
    status, headers, body = get(server, "/")
    assert status == 200
    assert b"Sessiontrove" in body
    assert headers["Content-Security-Policy"].startswith("default-src 'none'")
    assert headers["X-Content-Type-Options"] == "nosniff"

    status, headers, _ = get(server, "/static/viewer.js")
    assert status == 200
    assert headers["Content-Type"].startswith("text/javascript")


def test_lists_and_parses_sessions_from_every_reader(server: ViewerServer) -> None:
    """Sessions of several harnesses are listed and parsed."""
    status, _, body = get(server, "/api/sessions")
    assert status == 200
    sessions = json.loads(body)
    assert [(s["agent"], s["id"]) for s in sessions] == [
        ("claude-code", "mac/claude-code/projects/proj/b.jsonl"),
        ("pi", "mac/pi/sessions/project/a.jsonl"),
    ]
    assert sessions[1]["machine"] == "mac"
    assert sessions[1]["preview"] == "hello"

    status, _, body = get(server, "/api/session?id=mac/pi/sessions/project/a.jsonl")
    assert status == 200
    parsed = json.loads(body)
    assert parsed["agent"] == "pi"
    assert parsed["meta"]["cwd"] == "/home/user/project"
    assert [record["kind"] for record in parsed["records"]] == ["user"]

    status, _, body = get(
        server, "/api/session?id=mac/claude-code/projects/proj/b.jsonl"
    )
    assert status == 200
    assert json.loads(body)["agent"] == "claude-code"


def test_serves_the_sessions_of_any_loaded_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harness needs no change in the viewer to be listed and opened."""
    note = tmp_path / "notes/idea.txt"
    note.parent.mkdir()
    note.write_text("a note", encoding="utf-8")
    monkeypatch.setattr("sessiontrove.viewer.load_harnesses", lambda: (NotesHarness(),))

    with run_server(tmp_path) as server:
        _, _, body = get(server, "/api/sessions")
        assert [summary["agent"] for summary in json.loads(body)] == ["notes"]

        status, _, body = get(server, "/api/session?id=notes/idea.txt")
        assert status == 200
        assert json.loads(body)["records"][0]["parts"][0]["text"] == "a note"

        assert get(server, "/api/asset?session=notes/idea.txt&file=idea.txt")[0] == 404


def test_rejects_traversal_symlinks_and_unknown_paths(server: ViewerServer) -> None:
    """Path traversal, symlinks, and unknown paths get a 404."""
    for path in (
        "/api/session?id=../secret.jsonl",
        "/api/session?id=mac/pi/sessions/../../../secret.jsonl",
        "/api/session?id=/etc/passwd",
        "/api/session?id=mac/pi/sessions/link.jsonl",
        "/api/session",
        "/static/../viewer.py",
        "/static/%2e%2e/secret.jsonl",
        "/secret.jsonl",
    ):
        status, _, body = get(server, path)
        assert status == 404, path
        assert b"secret" not in body, path

    _, _, body = get(server, "/api/sessions")
    assert "link.jsonl" not in body.decode()


def test_serves_chatgpt_exports_and_their_assets(tmp_path: Path) -> None:
    """A ChatGPT export is listed, parsed, and its attachment is served."""
    export = tmp_path / "export"
    export.mkdir()
    conversation = {
        "id": "chat-1",
        "title": "Exported chat",
        "create_time": 1721391525.0,
        "current_node": "u1",
        "mapping": {
            "u1": {
                "id": "u1",
                "parent": None,
                "message": {
                    "author": {"role": "user"},
                    "create_time": 1721391525.0,
                    "content": {
                        "content_type": "multimodal_text",
                        "parts": [
                            {
                                "content_type": "image_asset_pointer",
                                "asset_pointer": "file-service://file-image",
                            },
                            "hello",
                        ],
                    },
                    "metadata": {},
                },
            }
        },
    }
    (export / "conversations-000.json").write_text(
        json.dumps([conversation]), encoding="utf-8"
    )
    (export / "conversation_asset_file_names.json").write_text(
        json.dumps({"file-image.dat": "photo.png"}), encoding="utf-8"
    )
    image = b"\x89PNG\r\n\x1a\nimage"
    (export / "file-image.dat").write_bytes(image)

    with run_server(export) as server:
        status, _, body = get(server, "/api/sessions")
        assert status == 200
        sessions = json.loads(body)
        assert len(sessions) == 1
        assert sessions[0]["agent"] == "chatgpt"
        session_id = sessions[0]["id"]

        status, _, body = get(server, f"/api/session?id={quote(session_id)}")
        assert status == 200
        assert json.loads(body)["records"][0]["parts"][0]["file"] == "file-image.dat"

        asset_url = (
            f"/api/asset?session={quote(session_id)}&file={quote('file-image.dat')}"
        )
        status, headers, body = get(server, asset_url)
        assert status == 200
        assert headers["Content-Type"] == "image/png"
        assert "photo.png" in headers["Content-Disposition"]
        assert body == image

        for path in (
            f"/api/asset?session={quote(session_id)}&file=../outside.dat",
            f"/api/asset?session={quote(session_id)}&file=user.json",
            "/api/asset?session=unknown&file=file-image.dat",
        ):
            assert get(server, path)[0] == 404


def test_viewing_never_modifies_the_archive(
    server: ViewerServer, archive_root: Path
) -> None:
    """Listing and opening sessions leaves every archive file unchanged."""
    before = {
        path: path.stat().st_mtime_ns
        for path in archive_root.rglob("*")
        if path.is_file()
    }
    get(server, "/api/sessions")
    get(server, "/api/session?id=mac/pi/sessions/project/a.jsonl")
    after = {
        path: path.stat().st_mtime_ns
        for path in archive_root.rglob("*")
        if path.is_file()
    }
    assert after == before


class _FlakySender:
    """Stub socket sender that caps chunk size and injects ``ENOBUFS`` errors."""

    def __init__(self, *, fail_on: set[int], max_accept: int) -> None:
        self.fail_on = fail_on
        self.max_accept = max_accept
        self.calls = 0
        self.seen_sizes: list[int] = []
        self.received = bytearray()

    def send(self, data: memoryview, /) -> int:
        self.calls += 1
        self.seen_sizes.append(len(data))
        if self.calls in self.fail_on:
            raise OSError(errno.ENOBUFS, "No buffer space available")
        accepted = min(len(data), self.max_accept)
        self.received.extend(data[:accepted])
        return accepted


def test_send_bytes_chunks_and_retries_enobufs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient ``ENOBUFS`` and partial writes deliver every byte once."""
    sleeps: list[float] = []
    monkeypatch.setattr("sessiontrove.viewer.time.sleep", sleeps.append)
    payload = bytes(index % 251 for index in range(_WRITE_CHUNK_BYTES * 3 + 12345))
    sender = _FlakySender(fail_on={1, 4, 5, 8}, max_accept=20000)

    _send_bytes(sender, payload)

    assert bytes(sender.received) == payload
    assert max(sender.seen_sizes) == _WRITE_CHUNK_BYTES
    assert len(sleeps) == 4


def test_send_bytes_stops_after_max_enobufs_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent ``ENOBUFS`` stops retrying and re-raises."""
    monkeypatch.setattr("sessiontrove.viewer.time.sleep", lambda _: None)
    sender = _FlakySender(
        fail_on=set(range(1, _ENOBUFS_MAX_RETRIES + 5)), max_accept=1024
    )

    with pytest.raises(OSError) as exc_info:
        _send_bytes(sender, b"hello")

    assert exc_info.value.errno == errno.ENOBUFS
    assert sender.calls == _ENOBUFS_MAX_RETRIES + 1


def test_send_bytes_does_not_retry_other_errors_or_closed_sockets() -> None:
    """Non-ENOBUFS errors raise immediately, and 0 bytes sent raises BrokenPipeError."""

    class _ResetSender:
        def send(self, data: memoryview, /) -> int:
            raise OSError(errno.ECONNRESET, "Connection reset by peer")

    class _ClosedSender:
        def send(self, data: memoryview, /) -> int:
            return 0

    with pytest.raises(OSError) as exc_info:
        _send_bytes(_ResetSender(), b"hello")
    assert exc_info.value.errno == errno.ECONNRESET

    with pytest.raises(BrokenPipeError):
        _send_bytes(_ClosedSender(), b"hello")


class _EnobufsSocketProxy:
    """Socket wrapper that raises ``ENOBUFS`` periodically during ``send``."""

    def __init__(self, wrapped: socket.socket) -> None:
        self._wrapped = wrapped
        self._send_calls = 0
        self.enobufs_raised = 0

    def send(self, data: Any, flags: int = 0) -> int:
        self._send_calls += 1
        if self._send_calls % 3 == 0:
            self.enobufs_raised += 1
            raise OSError(errno.ENOBUFS, "No buffer space available")
        return self._wrapped.send(data, flags)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


def test_serves_large_session_across_enobufs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A large session arrives complete even when ``send`` raises ``ENOBUFS``."""
    monkeypatch.setattr("sessiontrove.viewer.time.sleep", lambda _: None)
    root = tmp_path / "archive"
    session_path = root / "mac/pi/sessions/large.jsonl"
    session_path.parent.mkdir(parents=True)
    header = SESSION_LINES[0]
    chunk_text = "x" * 100_000
    lines = [json.dumps(header)]
    for index in range(10):
        lines.append(
            json.dumps(
                {
                    "type": "message",
                    "id": f"m{index}",
                    "parentId": None if index == 0 else f"m{index - 1}",
                    "timestamp": "2026-08-20T10:01:00.000Z",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": chunk_text}],
                    },
                }
            )
        )
    session_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    server = ViewerServer(root)
    real_get_request = server.get_request
    proxies: list[_EnobufsSocketProxy] = []

    def flaky_get_request() -> tuple[Any, Any]:
        conn, address = real_get_request()
        proxy = _EnobufsSocketProxy(conn)
        proxies.append(proxy)
        return proxy, address

    monkeypatch.setattr(server, "get_request", flaky_get_request)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, body = get(
            server, "/api/session?id=mac/pi/sessions/large.jsonl"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert status == 200
    assert len(body) == int(headers["Content-Length"])
    assert sum(proxy.enobufs_raised for proxy in proxies) >= 5
    parsed = json.loads(body)
    assert len(parsed["records"]) == 10
    assert parsed["records"][-1]["parts"][0]["text"] == chunk_text


def test_hostile_files_do_not_break_session_list_or_drop_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Damaged JSON files do not break ``/api/sessions`` or drop ``/api/session``."""
    root = tmp_path / "archive"
    good = root / "mac/pi/sessions/good.jsonl"
    good.parent.mkdir(parents=True)
    good.write_text(
        json.dumps({"type": "session", "id": "g1", "timestamp": "2026-08-20T10:00:00Z"})
        + "\n",
        encoding="utf-8",
    )
    bad_ts = root / "mac/pi/sessions/bad_ts.jsonl"
    bad_ts.write_text(
        json.dumps({"type": "session", "id": "b1", "timestamp": 12345}) + "\n",
        encoding="utf-8",
    )
    bad_codex = root / "mac/codex/sessions/bad.jsonl"
    bad_codex.parent.mkdir(parents=True)
    bad_codex.write_text(
        json.dumps({"type": "session_meta", "payload": [1, 2]}) + "\n",
        encoding="utf-8",
    )
    bad_cc = root / "mac/claude-code/projects/p/bad.jsonl"
    bad_cc.parent.mkdir(parents=True)
    bad_cc.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "s1",
                "uuid": "u1",
                "timestamp": "2026-08-20T10:01:00Z",
                "message": {"content": "hello"},
            }
        )
        + "\n"
        + json.dumps({"type": ["bad"], "uuid": "u2", "sessionId": "s1"})
        + "\n",
        encoding="utf-8",
    )

    server = ViewerServer(root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, body = get(server, "/api/sessions")
        assert status == 200
        ids = {item["id"] for item in json.loads(body)}
        assert "mac/pi/sessions/good.jsonl" in ids
        assert "mac/pi/sessions/bad_ts.jsonl" in ids
        assert "mac/claude-code/projects/p/bad.jsonl" in ids

        status2, _, body2 = get(
            server, "/api/session?id=mac/claude-code/projects/p/bad.jsonl"
        )
        assert status2 == 200
        records = json.loads(body2)["records"]
        assert [record["kind"] for record in records] == ["user", "unknown"]

        # A parse bug that escapes a reader returns HTTP 500 instead of dropping.
        pi_harness = next(h for h in server._harnesses if h.name == "pi")
        monkeypatch.setattr(
            pi_harness,
            "parse",
            lambda session: (_ for _ in ()).throw(RuntimeError("unexpected")),
        )
        status3, _, body3 = get(server, "/api/session?id=mac/pi/sessions/good.jsonl")
        assert status3 == 500
        assert b"failed to parse session" in body3
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_svg_attachment_is_served_as_download(tmp_path: Path) -> None:
    """An SVG attachment gets ``Content-Disposition: attachment``, not ``inline``."""
    export = tmp_path / "export"
    export.mkdir()
    (export / "file-svg.dat").write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"/>')
    (export / "unrelated.dat").write_bytes(b"unrelated secret")
    (export / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "chat-svg",
                    "mapping": {
                        "u1": {
                            "id": "u1",
                            "message": {
                                "author": {"role": "user"},
                                "content": {"parts": ["icon"]},
                                "metadata": {
                                    "attachments": [
                                        {"id": "file-svg", "name": "icon.svg"}
                                    ]
                                },
                            },
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    server = ViewerServer(export)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, body = get(server, "/api/sessions")
        assert status == 200
        session_id = json.loads(body)[0]["id"]
        asset_status, headers, _ = get(
            server,
            f"/api/asset?session={quote(session_id, safe='')}&file=file-svg.dat",
        )
        assert asset_status == 200
        assert headers["Content-Type"] == "image/svg+xml"
        assert headers["Content-Disposition"].startswith("attachment;")

        unreferenced_status, _, unreferenced_body = get(
            server,
            f"/api/asset?session={quote(session_id, safe='')}&file=unrelated.dat",
        )
        assert unreferenced_status == 404
        assert b"unrelated secret" not in unreferenced_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_non_finite_floats_are_serialized_as_json_null(tmp_path: Path) -> None:
    """``NaN`` and ``Infinity`` values in source JSON become strict JSON ``null``."""
    root = tmp_path / "archive"
    thread_file = root / "mac/amp/threads/T-nan.json"
    thread_file.parent.mkdir(parents=True)
    thread_file.write_text(
        '{"id": "T-nan", "messages": [{"role": "assistant", "content": '
        '[{"type": "tool_use", "id": "c1", "name": "calc", '
        '"input": {"a": NaN, "b": Infinity, "c": -Infinity}}]}]}',
        encoding="utf-8",
    )

    server = ViewerServer(root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, _, body = get(server, "/api/session?id=mac/amp/threads/T-nan.json")
        assert status == 200
        assert b"NaN" not in body
        assert b"Infinity" not in body
        parsed = json.loads(body)
        args = parsed["records"][0]["parts"][0]["arguments"]
        assert args == {"a": None, "b": None, "c": None}
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_serves_the_context_of_a_session(tmp_path: Path) -> None:
    """``/api/context`` returns full texts, and unknown sessions are not found."""
    path = tmp_path / "laptop/pi/sessions/p/ctx.jsonl"
    path.parent.mkdir(parents=True)
    header = {"type": "session", "id": "ctx", "timestamp": "2026-12-18T10:00:00Z"}
    system = {"role": "system", "content": "be kind"}
    message = {"type": "message", "id": "s", "message": system}
    path.write_text(f"{json.dumps(header)}\n{json.dumps(message)}\n")
    with run_server(tmp_path) as server:
        session_id = quote(json.loads(get(server, "/api/sessions")[2])[0]["id"])
        status, _, body = get(server, f"/api/context?id={session_id}")
        [entry] = json.loads(body)["entries"]
        assert status == 200
        assert (entry["name"], entry["texts"][0]["text"]) == (
            "system prompt",
            "be kind",
        )
        assert get(server, "/api/context?id=unknown")[0] == 404


def test_deeply_nested_record_returns_an_error_response(tmp_path: Path) -> None:
    """A record too deep to encode answers with HTTP 500 instead of no response."""
    path = tmp_path / "laptop/pi/sessions/p/deep.jsonl"
    path.parent.mkdir(parents=True)
    header = {"type": "session", "id": "deep", "timestamp": "2026-12-18T10:00:00Z"}
    nested = "[" * 2_000 + "]" * 2_000
    custom = f'{{"type": "custom", "id": "c", "customType": "x", "data": {nested}}}'
    path.write_text(f"{json.dumps(header)}\n{custom}\n")
    with run_server(tmp_path) as server:
        _, _, body = get(server, "/api/sessions")
        session_id = quote(json.loads(body)[0]["id"])
        status, _, _ = get(server, f"/api/session?id={session_id}")
        assert status in (200, 500)
        assert get(server, "/api/sessions")[0] == 200


def test_viewer_refuses_session_swapped_for_symlink_after_scan(tmp_path: Path) -> None:
    """A session replaced by a symlink after scan gets 404 from ``/api/session``."""
    root = tmp_path / "archive"
    session_file = root / "mac/pi/sessions/a.jsonl"
    session_file.parent.mkdir(parents=True)
    session_file.write_text(json.dumps(SESSION_LINES[0]) + "\n", encoding="utf-8")
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps(SESSION_LINES[0]) + "\n", encoding="utf-8")

    with run_server(root) as server:
        status, _, body = get(server, "/api/sessions")
        assert status == 200
        assert len(json.loads(body)) == 1
        session_file.unlink()
        session_file.symlink_to(outside)

        status2, _, _ = get(server, "/api/session?id=mac/pi/sessions/a.jsonl")
        assert status2 == 404


def test_viewer_exposes_author_and_sender_on_sessions_and_records(
    tmp_path: Path,
) -> None:
    """``/api/sessions`` and ``/api/session`` carry ``author`` and ``sender``."""
    root = tmp_path / "archive"
    path = root / "mac/pi/sessions/agent_task.jsonl"
    path.parent.mkdir(parents=True)
    lines = [
        {
            "type": "session",
            "version": 3,
            "id": "sess-agent",
            "timestamp": "2026-08-20T10:00:00.000Z",
            "cwd": "/work/proj",
        },
        {
            "type": "message",
            "id": "m1",
            "parentId": None,
            "timestamp": "2026-08-20T10:01:00.000Z",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": "[from claude] run checks"}],
            },
        },
        {
            "type": "message",
            "id": "m2",
            "parentId": "m1",
            "timestamp": "2026-08-20T10:02:00.000Z",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<task-notification>done</task-notification>",
                    }
                ],
            },
        },
    ]
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )

    with run_server(root) as server:
        status, _, body = get(server, "/api/sessions")
        assert status == 200
        [summary] = json.loads(body)
        assert summary["author"] == "agent"
        assert summary["sender"] == "claude"
        assert summary["updated"]

        status2, _, body2 = get(server, f"/api/session?id={quote(summary['id'])}")
        assert status2 == 200
        records = json.loads(body2)["records"]
        assert [(r["author"], r.get("sender")) for r in records] == [
            ("agent", "claude"),
            ("system", None),
        ]


def test_viewer_rejects_foreign_host_and_origin_on_every_route(tmp_path: Path) -> None:
    """Every route requires one loopback Host and rejects any foreign Origin."""
    export = tmp_path / "export"
    export.mkdir()
    image = b"\x89PNG\r\n\x1a\nimage"
    (export / "file-image.dat").write_bytes(image)
    (export / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "chat-1",
                    "title": "Private Title",
                    "mapping": {
                        "u1": {
                            "id": "u1",
                            "message": {
                                "author": {"role": "user"},
                                "content": {
                                    "parts": [
                                        {
                                            "content_type": "image_asset_pointer",
                                            "asset_pointer": "file-service://file-image",
                                        },
                                        "secret prompt",
                                    ]
                                },
                            },
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    with run_server(export) as server:
        port = server.server_address[1]
        _, _, list_body = get(server, "/api/sessions")
        session_id = json.loads(list_body)[0]["id"]
        routes = (
            "/",
            "/static/viewer.js",
            "/api/sessions",
            f"/api/session?id={quote(session_id, safe='')}",
            f"/api/asset?session={quote(session_id, safe='')}&file=file-image.dat",
        )

        # Valid loopback Hosts and matching Origins succeed.
        for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            status, body = raw_get(server, "/api/sessions", [f"Host: {host}"])
            assert status == 200
            assert b"Private Title" in body
            status, body = raw_get(
                server, "/api/sessions", [f"Host: {host}", f"Origin: http://{host}"]
            )
            assert status == 200

        # Foreign Host, missing Host, duplicate Host, and foreign Origin are refused.
        bad_header_sets = (
            [],
            [f"Host: unrecognized.invalid:{port}"],
            [f"Host: 127.0.0.1:{port + 1}"],
            [f"Host: 127.0.0.1:{port}", f"Host: localhost:{port}"],
            [f"Host: 127.0.0.1:{port}", "Origin: http://evil.example"],
            [f"Host: 127.0.0.1:{port}", "Origin: null"],
            [f"Host: 127.0.0.1:{port}", f"Origin: https://127.0.0.1:{port}"],
            [
                f"Host: 127.0.0.1:{port}",
                f"Origin: http://127.0.0.1:{port}",
                "Origin: http://evil.example",
            ],
        )
        for route in routes:
            for header_lines in bad_header_sets:
                status, body = raw_get(server, route, header_lines)
                assert status == 403, (route, header_lines)
                assert b"Private Title" not in body
                assert b"secret prompt" not in body
                assert image not in body


def test_viewer_refuses_ancestor_directory_swapped_for_symlink_after_scan(
    tmp_path: Path,
) -> None:
    """Swapping a cached parent directory for an outside symlink gets 404."""
    archive_root = tmp_path / "archive"
    inside_export = archive_root / "export"
    outside_export = tmp_path / "outside-export"
    for directory, marker in (
        (inside_export, "inside-marker"),
        (outside_export, "outside-secret"),
    ):
        directory.mkdir(parents=True)
        (directory / "file-image.dat").write_bytes(
            b"\x89PNG\r\n\x1a\n" + marker.encode()
        )
        (directory / "conversations-000.json").write_text(
            json.dumps(
                [
                    {
                        "id": "chat-1",
                        "title": marker,
                        "mapping": {
                            "u1": {
                                "id": "u1",
                                "message": {
                                    "author": {"role": "user"},
                                    "content": {
                                        "parts": [
                                            {
                                                "content_type": "image_asset_pointer",
                                                "asset_pointer": (
                                                    "file-service://file-image"
                                                ),
                                            },
                                            marker,
                                        ]
                                    },
                                },
                            }
                        },
                    }
                ]
            ),
            encoding="utf-8",
        )

    with run_server(archive_root) as server:
        status, _, body = get(server, "/api/sessions")
        assert status == 200
        session_id = json.loads(body)[0]["id"]

        inside_export.rename(archive_root / "export-old")
        inside_export.symlink_to(outside_export, target_is_directory=True)

        session_status, _, session_body = get(
            server, f"/api/session?id={quote(session_id, safe='')}"
        )
        asset_status, _, asset_body = get(
            server,
            f"/api/asset?session={quote(session_id, safe='')}&file=file-image.dat",
        )

    assert session_status == 404
    assert b"outside-secret" not in session_body
    assert asset_status == 404
    assert b"outside-secret" not in asset_body


def test_viewer_js_markdown_and_branch_loops_terminate() -> None:
    """``static/viewer.js`` renders edge-case Markdown and handles parent cycles."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    viewer_js = files("sessiontrove").joinpath("static", "viewer.js").read_text("utf-8")
    harness = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");

let createdNodes = 0;
let nodeLimit = 5000;

function makeNode(tag) {
  createdNodes += 1;
  if (createdNodes > nodeLimit) throw new Error("DOM node limit exceeded");
  const node = {
    setAttribute() {},
    tag: String(tag).toLowerCase(),
    className: "",
    textContent: "",
    dataset: {},
    hidden: false,
    children: [],
    classList: {
      add() {},
      toggle() {},
    },
    addEventListener() {},
    append(...items) {
      for (const item of items) {
        if (typeof item === "string") {
          node.children.push({ tag: "#text", textContent: item, children: [] });
        } else if (item) {
          node.children.push(item);
        }
      }
    },
    replaceChildren(...items) {
      node.children = [];
      node.append(...items);
    },
  };
  return node;
}

function collectText(node) {
  if (!node) return "";
  if (node.textContent) return node.textContent;
  return (node.children || []).map(collectText).join("");
}

const byId = new Map();
const sandbox = {
  URLSearchParams,
  document: {
    createElement: makeNode,
    getElementById(id) {
      if (!byId.has(id)) byId.set(id, makeNode("div"));
      return byId.get(id);
    },
    addEventListener() {},
    querySelectorAll() {
      return [];
    },
  },
  history: { replaceState() {} },
  location: { hash: "" },
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve([]) }),
};
vm.createContext(sandbox);
const source = process.argv[1];
vm.runInContext(source, sandbox, { timeout: 2000 });

// Indented heading up to three spaces.
createdNodes = 0;
const windows = sandbox.renderMarkdown("# Title\r\n~~~ js\r\nx\r\n~~~\r\n");
assert.deepEqual(windows.children.map((node) => node.tag), ["h3", "pre"]);

const h = sandbox.renderMarkdown("  ## Heading");
assert.equal(h.children.length, 1);
assert.equal(h.children[0].tag, "h4");
assert.equal(collectText(h.children[0]), "Heading");

// Fence with multiple words in the info string.
createdNodes = 0;
const f = sandbox.renderMarkdown("~~~ sh example\necho hi\n~~~");
assert.equal(f.children.length, 1);
assert.equal(f.children[0].tag, "pre");
assert.equal(f.children[0].dataset.lang, "sh");
assert.equal(f.children[0].textContent, "echo hi");

// Unclosed multi-word fence and 4-space indented heading become blocks/paragraphs.
createdNodes = 0;
const p = sandbox.renderMarkdown("    ## Not a heading\n```inline```");
assert.equal(p.children.length, 1);
assert.equal(p.children[0].tag, "p");

// Seeded random line mixes must always finish within a tight node budget.
const fragments = [
  "",
  "plain text",
  "## Heading",
  "  ## Indented heading",
  "   ### Three spaces",
  "    ## Four spaces",
  "~~~ sh example",
  "```python title=demo",
  "```inline```",
  "```",
  "~~~",
  "    ~~~ indented",
  "> quote",
  "  > nested",
  "- item",
  "  1. ordered",
  "| a | b |",
  "| --- | --- |",
  "---",
  "***",
];
let seed = 123456789;
function nextRand() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed;
}
for (let trial = 0; trial < 200; trial += 1) {
  const count = 1 + (nextRand() % 20);
  const lines = [];
  for (let i = 0; i < count; i += 1) {
    lines.push(fragments[nextRand() % fragments.length]);
  }
  createdNodes = 0;
  nodeLimit = 500;
  sandbox.renderMarkdown(lines.join("\n"));
}

// 100,000-character adversarial inputs must not cause regex backtracking.
const longInputs = [
  "[".repeat(100000),
  "[a](".repeat(25000),
  "[x](y".repeat(20000),
  "`".repeat(100000) + "a",
  "``" + "a".repeat(100000),
  "**".repeat(50000),
  "*".repeat(100000),
  "_".repeat(100000),
  "-".repeat(100000) + "x",
  " ".repeat(50000) + "- " + " ".repeat(50000),
  "|" + " ".repeat(100000) + "x",
  "```" + " ".repeat(100000),
];
for (const text of longInputs) {
  createdNodes = 0;
  nodeLimit = 5000;
  const started = performance.now();
  sandbox.renderMarkdown(text);
  const elapsedMs = performance.now() - started;
  assert.ok(elapsedMs < 500, `renderMarkdown took ${elapsedMs}ms`);
}

// Inline code spans and links still render normally after backtracking fixes.
createdNodes = 0;
nodeLimit = 500;
const rendered = sandbox.renderMarkdown("`code` and `` `nested` `` [ok](https://example.com)");
assert.equal(rendered.children.length, 1);
assert.equal(rendered.children[0].children[0].tag, "code");
assert.equal(rendered.children[0].children[0].textContent, "code");
assert.equal(rendered.children[0].children[2].tag, "code");
assert.equal(rendered.children[0].children[2].textContent, " `nested` ");
assert.equal(rendered.children[0].children[4].tag, "a");

// Cyclic parentId graphs and duplicate record IDs must not hang.
const cyclicSessions = [
  {
    id: "self",
    meta: {},
    records: [{ id: "a", parentId: "a", kind: "user", parts: [] }],
  },
  {
    id: "two-cycle",
    meta: {},
    records: [
      { id: "a", parentId: "b", kind: "user", parts: [] },
      { id: "b", parentId: "a", kind: "assistant", parts: [] },
    ],
  },
  {
    id: "rooted-cycle",
    meta: {},
    records: [
      { id: "r", parentId: null, kind: "user", parts: [] },
      { id: "a", parentId: "r", kind: "assistant", parts: [] },
      { id: "b", parentId: "a", kind: "user", parts: [] },
      { id: "c", parentId: "b", kind: "assistant", parts: [] },
      { id: "a", parentId: "c", kind: "assistant", parts: [] },
    ],
  },
];
for (const session of cyclicSessions) {
  createdNodes = 0;
  nodeLimit = 500;
  sandbox.indexRecords(session);
  const path = sandbox.pathTo(session, session.records[0].id);
  assert.ok(path.length <= session.records.length);
  const tip = sandbox.tipBelow(session, session.records[0].id);
  assert.ok(typeof tip === "string");
  const roots = session.children.get(null) || [];
  sandbox.segmentsFrom(session, roots);
  sandbox.segmentsFrom(session, [session.records[0].id]);
}

// The context view shows a summary line and every version of a text.
sandbox.renderContext({ note: "older copy", entries: [
  {
    name: "system prompt", chars: 1200, times: 3, versions: 2,
    texts: [{ text: "one", times: 2 }, { text: "two", times: 1 }],
  },
] });
const contextText = collectText(byId.get("conversation"));
assert.match(contextText, /system prompt \(1,200 chars, saved 3x, 2 versions\)/);
assert.match(contextText, /one.*two/);
"""
    result = subprocess.run(
        [node, "-e", harness, viewer_js],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_root_with_dot_dot_after_a_symlink_lists_and_opens_the_same_archive(
    tmp_path: Path,
) -> None:
    """The list and the transcript come from the directory the system resolves."""
    lines = '{"type":"session","id":"s1"}\n'
    for name in ("live", "other"):
        path = tmp_path / name / "archive/mac/pi/sessions" / f"{name}.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(lines, encoding="utf-8")
    (tmp_path / "live/child").mkdir()
    (tmp_path / "other/link").symlink_to(tmp_path / "live/child")

    with run_server(tmp_path / "other/link/../archive") as server:
        [session] = json.loads(get(server, "/api/sessions")[2])
        assert session["name"] == "live"
        assert get(server, f"/api/session?id={quote(session['id'])}")[0] == 200


def test_sessions_are_sorted_by_moment_and_not_by_text() -> None:
    """09:00 in UTC is earlier than 10:30, however it is written."""
    earlier = Session(path=Path("a"), name="a", updated="2026-12-20T11:00:00+02:00")
    later = Session(path=Path("b"), name="b", updated="2026-12-20T10:30:00Z")
    undated = Session(path=Path("c"), name="c")
    ordered = sorted([undated, earlier, later], key=_activity_key, reverse=True)
    assert [session.name for session in ordered] == ["b", "a", "c"]
