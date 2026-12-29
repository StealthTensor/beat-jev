"""Shows the part 2 clip in a browser. Our own files come first, part 1's page fills in the rest.

Usage: .venv/bin/python -m match.clip_server, then open http://127.0.0.1:8124/clip.html
Film it from part 1's folder (jev-vs-slm):
  uv run --with playwright python -m scripts.record_clip GAME out.mp4 --port 8124
"""
from __future__ import annotations

import argparse
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from match.clip_data import CLIP
from match.post1 import POST1

PORT = 8124
HOSTS = ("127.0.0.1", "localhost")


def find(path: str, folders: list[Path]) -> Path | None:
    """The first folder that has this file. Paths that lead out of a folder are never followed."""
    for folder in folders:
        target = (folder / unquote(path).lstrip("/")).resolve()
        if target.is_relative_to(folder.resolve()) and target.is_file():
            return target
    return None


def make_server(port: int, folders: list[Path]) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if (self.headers.get("host") or "").rsplit(":", 1)[0] not in HOSTS:
                self._send(403, b"local use only", "text/plain")
                return
            file = find(urlsplit(self.path).path, folders)
            if file is None:
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            for name, value in (("content-type", kind), ("content-length", str(len(body))),
                                ("cache-control", "no-store"), ("x-content-type-options", "nosniff")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: Any) -> None:
            """Stay quiet."""

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=PORT)
    port = parser.parse_args().port
    print(f"Open http://127.0.0.1:{port}/clip.html", flush=True)
    try:
        make_server(port, [CLIP, POST1 / "web"]).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
