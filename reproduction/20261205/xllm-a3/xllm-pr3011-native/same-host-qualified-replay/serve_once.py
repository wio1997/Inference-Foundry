"""Deliver one fixed file to an authorized directly connected peer."""

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import time


def serve(archive, bind, peer, report, *, archive_sha256=None, wait_seconds=900, ready_file=None):
    token = "/" + secrets.token_urlsafe(24)
    size = archive.stat().st_size
    if archive_sha256 is None:
        digest = sha256()
        with archive.open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
        archive_sha256 = digest.hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", archive_sha256) or wait_seconds < 1:
        raise ValueError("Invalid archive digest or wait duration")
    complete = False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            nonlocal complete
            if self.client_address[0] != peer or self.path != token:
                self.send_error(404)
                return
            if ready_file is not None and not ready_file.exists():
                self.send_error(503)
                return
            self.connection.settimeout(90)
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with archive.open("rb") as source:
                shutil.copyfileobj(source, self.wfile, length=1 << 20)
                self.wfile.flush()
            complete = True

    with HTTPServer((bind, 0), Handler) as server:
        server.timeout = 5
        receipt = {"port": server.server_port, "route": token, "sha256": archive_sha256, "bytes": size}
        temp = report.with_suffix(".next")
        temp.write_text(json.dumps(receipt))
        temp.replace(report)
        deadline = time.monotonic() + wait_seconds
        while not complete and time.monotonic() < deadline:
            server.handle_request()
    if not complete:
        raise TimeoutError("The intended peer did not finish downloading")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("bind")
    parser.add_argument("peer")
    parser.add_argument("report", type=Path)
    parser.add_argument("--archive-sha256")
    parser.add_argument("--wait-seconds", type=int, default=900)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    serve(args.archive, args.bind, args.peer, args.report, archive_sha256=args.archive_sha256,
          wait_seconds=args.wait_seconds, ready_file=args.ready_file)
