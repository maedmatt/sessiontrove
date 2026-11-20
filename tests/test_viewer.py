"""Tests for the web server in :mod:`sessiontrove.viewer`."""

from __future__ import annotations

import json
import threading
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote

import pytest

from sessiontrove.harness import Harness, JsonObject, SessionRef, Source
from sessiontrove.viewer import ViewerServer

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
def run_server(root: Path) -> Generator[ViewerServer, None, None]:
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

    def sources(self, home: Path, environ: Mapping[str, str]) -> Sequence[Source]:
        return ()

    def find(self, root: Path) -> list[tuple[JsonObject, SessionRef]]:
        return [
            ({"id": path.name, "agent": self.name, "machine": ""}, SessionRef(path))
            for path in sorted(root.glob("*.txt"))
        ]

    def parse(self, session: SessionRef) -> JsonObject:
        text = session.path.read_text(encoding="utf-8")
        record = {"id": "1", "parentId": None, "timestamp": None, "kind": "user"}
        record["parts"] = [{"type": "text", "text": text}]
        return {"agent": self.name, "meta": {}, "records": [record]}


def get(server: ViewerServer, path: str) -> tuple[int, dict[str, str], bytes]:
    """Return the status, headers, and body of one GET request."""
    connection = HTTPConnection("127.0.0.1", server.server_address[1])
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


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
    (tmp_path / "idea.txt").write_text("a note", encoding="utf-8")
    monkeypatch.setattr("sessiontrove.viewer.load_harnesses", lambda: (NotesHarness(),))

    with run_server(tmp_path) as server:
        _, _, body = get(server, "/api/sessions")
        assert [summary["agent"] for summary in json.loads(body)] == ["notes"]

        status, _, body = get(server, "/api/session?id=idea.txt")
        assert status == 200
        assert json.loads(body)["records"][0]["parts"][0]["text"] == "a note"

        assert get(server, "/api/asset?session=idea.txt&file=idea.txt")[0] == 404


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
