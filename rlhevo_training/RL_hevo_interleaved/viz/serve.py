#!/usr/bin/env python3
"""Serve the run dashboard.

    python3 viz/serve.py [--port 8770] [--host 127.0.0.1] [--config config.yaml]

Two routes and nothing else: `/` is the page, `/api/state` is `status.collect` as JSON. The
page polls; the server holds no state of its own, so it can be killed and restarted at any
point in a multi-day run without touching it.

BINDS TO LOCALHOST BY DEFAULT. This VM holds a live ControlMaster to two HPC machines, and
this endpoint reports queue contents and absolute paths. VS Code forwards a localhost port to
your machine on its own, which covers the intended case without opening anything. `--host
0.0.0.0` is available and is a deliberate act.

The SLURM half of every response is cached in `status.py` for a few seconds: a browser
polling every 10 s must not become an ssh round-trip per request on a socket the driver
process is also using.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rlhevo.config import Config                                         # noqa: E402
from viz import status as status_mod                                     # noqa: E402

_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    cfg_path: Path = HERE.parent / "config.yaml"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # The page is polled; a cached response would freeze the dashboard at whatever the
        # browser saw first, which for a status view is worse than an error.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:                                   # noqa: N802
        route = self.path.split("?")[0].rstrip("/") or "/"
        if route in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if route == "/api/state":
            try:
                # Config is re-read per request on purpose: a run that is edited mid-flight
                # should show the edited values, and this is not a hot path.
                with _lock:
                    payload = status_mod.collect(Config.load(self.cfg_path))
                body = json.dumps(payload, default=str).encode()
                self._send(200, body, "application/json")
            except Exception as e:                              # noqa: BLE001
                # Reported as JSON rather than a 500 page, so the dashboard can say WHICH
                # part failed instead of going blank.
                body = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()
                self._send(500, body, "application/json")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:
        pass                                                    # one line per poll is noise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--config", type=Path, default=HERE.parent / "config.yaml")
    args = ap.parse_args()

    Handler.cfg_path = args.config
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[viz] http://{args.host}:{args.port}   (config {args.config})", flush=True)
    print("[viz] ctrl-c to stop; the run is untouched either way", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[viz] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
