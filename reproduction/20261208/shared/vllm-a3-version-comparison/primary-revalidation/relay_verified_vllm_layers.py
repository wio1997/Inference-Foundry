"""Serve a pinned, verified OCI directory only to the chosen comparison node."""

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time


MANIFEST = "49bbf712010a34848db69bfbdf4153c60b007711db76eb313bbe6555a5ccb97c"


def serve(root, bind, peer, status_path):
    raw = (root / "manifest.json").read_bytes()
    assert sha256(raw).hexdigest() == MANIFEST
    metadata = json.loads(raw)
    files = {v["digest"].removeprefix("sha256:"): v["size"] for v in (metadata["config"], *metadata["layers"])}
    files[MANIFEST] = len(raw)
    assert all((root / name).is_file() and (root / name).stat().st_size == size for name, size in files.items())

    class PeerRelay(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.removeprefix("/")
            if self.client_address[0] != peer or name not in files:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(files[name]))
            self.end_headers()
            with (root / name).open("rb") as stream:
                start = time.monotonic()
                written = 0
                for data in iter(lambda: stream.read(1 << 20), b""):
                    self.wfile.write(data)
                    written += len(data)
                    delay = written / (48 << 20) - (time.monotonic() - start)
                    if delay > 0:
                        time.sleep(delay)

    with HTTPServer((bind, 0), PeerRelay) as server:
        server.timeout = 15
        pending = status_path.with_suffix(".next")
        pending.write_text(json.dumps({"port": server.server_port, "manifest_sha256": MANIFEST}) + "\n")
        pending.replace(status_path)
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            server.handle_request()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bind")
    parser.add_argument("peer")
    parser.add_argument("status_path", type=Path)
    serve(**vars(parser.parse_args()))
