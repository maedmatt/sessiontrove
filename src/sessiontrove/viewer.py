"""Read-only web server that shows an archive in the browser.

The server binds to 127.0.0.1 and answers GET requests only. The browser names
a session by an id that the server took from its own scan of the archive, so a
request cannot name a file path. A harness checks the name of an attachment
before the server sends the file.
"""

from __future__ import annotations

import errno
import os
import stat
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import parse_qs, quote, urlsplit

from sessiontrove.harness import Asset, Harness
from sessiontrove.records import Session, to_json
from sessiontrove.registry import load_harnesses
from sessiontrove.scan import scan_archive
from sessiontrove.session_context import context_entry_json, group_context
from sessiontrove.text_format import encode_json, parse_timestamp

type _Payload = dict[str, Any] | list[dict[str, Any]]

_WRITE_CHUNK_BYTES = 65536
_ENOBUFS_BACKOFF_S = 0.01
_ENOBUFS_MAX_BACKOFF_S = 0.25
_ENOBUFS_MAX_RETRIES = 20

_STATIC = {
    "index.html": "text/html; charset=utf-8",
    "favicon.svg": "image/svg+xml",
    "viewer.css": "text/css; charset=utf-8",
    "viewer.js": "text/javascript; charset=utf-8",
    "fonts/FiraCode-Regular.woff2": "font/woff2",
    "fonts/FiraCode-Medium.woff2": "font/woff2",
    "fonts/FiraCode-SemiBold.woff2": "font/woff2",
    "fonts/LICENSE-FiraCode.txt": "text/plain; charset=utf-8",
}
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'self'; script-src 'self'; "
        "img-src 'self' data:; media-src 'self'; font-src 'self'; connect-src 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class ViewerServer(ThreadingHTTPServer):
    """Serve one archive directory on 127.0.0.1."""

    def __init__(self, root: Path, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.root = Path(root)
        self._real_root = Path(os.path.realpath(self.root))
        self._harnesses = load_harnesses()
        self._sessions: dict[str, tuple[Harness, Session]] = {}
        self._lock = threading.Lock()

    # Properties.

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"

    # Methods.

    def sessions(self) -> list[dict[str, Any]]:
        """Scan the archive again and return the session list, newest first."""
        harnesses_by_name = {harness.name: harness for harness in self._harnesses}
        found = scan_archive(self.root, self._harnesses)
        found.sort(key=_activity_key, reverse=True)
        payloads = [to_json(session) for session in found]
        sessions: dict[str, tuple[Harness, Session]] = {}
        for session, payload in zip(found, payloads, strict=True):
            sessions[payload["id"]] = (harnesses_by_name[payload["agent"]], session)
        with self._lock:
            self._sessions = sessions
        return payloads

    def lookup(self, session_id: str) -> tuple[Harness, Session] | None:
        """Return the harness and reference of a session id from the last scan.

        An unknown id triggers one new scan, because the session may have been
        archived after the last scan.
        """
        with self._lock:
            is_known = session_id in self._sessions
        if not is_known:
            self.sessions()
        with self._lock:
            return self._sessions.get(session_id)

    def is_inside_archive(self, path: Path) -> bool:
        """Return whether ``path`` is a regular file whose real path lies in root."""
        try:
            status = os.lstat(path)
        except OSError:
            return False
        if not stat.S_ISREG(status.st_mode):
            return False
        real_path = Path(os.path.realpath(path))
        return real_path != self._real_root and real_path.is_relative_to(
            self._real_root
        )


class _Handler(BaseHTTPRequestHandler):
    """Answer the requests of the viewer page."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            if not self._is_allowed_request():
                self._send(403, "text/plain; charset=utf-8", b"forbidden")
                return
            if url.path == "/":
                self._send_static("index.html")
            elif url.path.startswith("/static/"):
                self._send_static(url.path.removeprefix("/static/"))
            elif url.path == "/api/sessions":
                body = _encode_payload(self._viewer.sessions())
                self._send(200, "application/json", body)
            elif url.path == "/api/session":
                self._send_session(query.get("id", [""])[0])
            elif url.path == "/api/context":
                self._send_context(query.get("id", [""])[0])
            elif url.path == "/api/asset":
                self._send_asset(
                    query.get("session", [""])[0], query.get("file", [""])[0]
                )
            else:
                self._send_not_found()
        except BrokenPipeError, ConnectionResetError:
            pass

    # Properties.

    @property
    def _viewer(self) -> ViewerServer:
        return cast(ViewerServer, self.server)

    # Private methods.

    def _is_allowed_request(self) -> bool:
        """Return whether the request carries an allowed Host and Origin."""
        port = self._viewer.server_address[1]
        allowed_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        hosts = self.headers.get_all("Host")
        if hosts is None or len(hosts) != 1:
            return False
        if hosts[0].strip().lower() not in allowed_hosts:
            return False
        origins = self.headers.get_all("Origin")
        if origins is None:
            return True
        if len(origins) != 1:
            return False
        allowed_origins = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
        return origins[0].strip().lower() in allowed_origins

    def _send_session(self, session_id: str) -> None:
        self._send_from_session(
            session_id,
            lambda harness, session: to_json(
                replace(harness.parse(session), id=session_id)
            ),
        )

    def _send_context(self, session_id: str) -> None:
        self._send_from_session(
            session_id,
            _read_context_payload,
        )

    def _send_from_session(
        self, session_id: str, read: Callable[[Harness, Session], _Payload]
    ) -> None:
        """Send what ``read`` returns for one session of the archive."""
        entry = self._viewer.lookup(session_id)
        if entry is None:
            self._send_not_found()
            return
        harness, session = entry
        if not self._viewer.is_inside_archive(session.path):
            self._send_not_found()
            return
        try:
            body = _encode_payload(read(harness, session))
        except OSError:
            self._send_not_found()
            return
        except Exception:
            self._send(500, "text/plain; charset=utf-8", b"failed to parse session")
            return
        self._send(200, "application/json", body)

    def _send_asset(self, session_id: str, filename: str) -> None:
        entry = self._viewer.lookup(session_id)
        if entry is None:
            self._send_not_found()
            return
        harness, session = entry
        if not self._viewer.is_inside_archive(session.path):
            self._send_not_found()
            return
        asset = harness.asset(session, filename)
        if asset is None or not self._viewer.is_inside_archive(asset.path):
            self._send_not_found()
            return
        try:
            handle = open(asset.path, "rb")
        except OSError:
            self._send_not_found()
            return
        with handle:
            try:
                size = os.fstat(handle.fileno()).st_size
            except OSError:
                self._send_not_found()
                return
            self.send_response(200)
            self.send_header("Content-Type", asset.content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", _content_disposition(asset))
            self._end_headers()
            while chunk := handle.read(_WRITE_CHUNK_BYTES):
                _send_bytes(self.connection, chunk)

    def _send_static(self, name: str) -> None:
        content_type = _STATIC.get(name)
        if content_type is None:
            self._send_not_found()
            return
        data = files("sessiontrove").joinpath("static", name).read_bytes()
        self._send(200, content_type, data)

    def _send_not_found(self) -> None:
        self._send(404, "text/plain; charset=utf-8", b"not found")

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._end_headers()
        _send_bytes(self.connection, body)

    def _end_headers(self) -> None:
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()


class _ByteSender(Protocol):
    """Minimal socket send interface used by :func:`_send_bytes`."""

    def send(self, data: memoryview, /) -> int: ...


def _send_bytes(sender: _ByteSender, data: bytes | memoryview) -> None:
    """Send all of ``data`` in bounded blocks, retrying transient ``ENOBUFS``."""
    view = memoryview(data)
    offset = 0
    retries = 0
    backoff_s = _ENOBUFS_BACKOFF_S
    while offset < len(view):
        chunk = view[offset : offset + _WRITE_CHUNK_BYTES]
        try:
            sent = sender.send(chunk)
        except OSError as error:
            if error.errno != errno.ENOBUFS or retries >= _ENOBUFS_MAX_RETRIES:
                raise
            retries += 1
            time.sleep(backoff_s)
            backoff_s = min(backoff_s * 2, _ENOBUFS_MAX_BACKOFF_S)
            continue
        if sent == 0:
            raise BrokenPipeError("socket connection closed while writing response")
        offset += sent
        retries = 0
        backoff_s = _ENOBUFS_BACKOFF_S


def _activity_key(session: Session) -> tuple[datetime, datetime]:
    """Return the last activity and the start, for sorting across time zones."""
    earliest = datetime.min.replace(tzinfo=UTC)
    started = parse_timestamp(session.started) or earliest
    return parse_timestamp(session.updated) or started, started


def _read_context_payload(harness: Harness, session: Session) -> _Payload:
    """Return the note and the full context entries of one session."""
    context = harness.context(session)
    entries = [context_entry_json(entry) for entry in group_context(context.items)]
    return {"note": context.note, "entries": entries}


def _encode_payload(payload: _Payload) -> bytes:
    """Encode ``payload`` as the body of a JSON response."""
    return encode_json(payload, indent=None).encode()


def _content_disposition(asset: Asset) -> str:
    """Return the header that shows safe images, audio, and PDFs in the page.

    SVG images and every other type are offered as a download.
    """
    is_shown_inline = (
        asset.content_type != "image/svg+xml"
        and asset.content_type.startswith(("image/", "audio/"))
    ) or asset.content_type == "application/pdf"
    disposition = "inline" if is_shown_inline else "attachment"
    return f"{disposition}; filename*=UTF-8''{quote(asset.name, safe='')}"


def serve(root: Path, port: int = 0, *, open_browser: bool = True) -> int:
    """Serve the archive until Ctrl+C and return the exit code."""
    server = ViewerServer(root, port)
    print(f"viewing {server.root} at {server.url} (press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
