#!/usr/bin/env python3
"""Static file server for the browser demo, with a /health endpoint.

Usage:
    python3 web/serve.py [port]      # default: 8000

This serves web/ over HTTP. The ACP WebSocket endpoint lives on the Rust
server (default :8080/acp); this server only hosts index.html and /health.
"""

import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        # Always serve the latest demo files; avoids stale cached HTML after
        # an edit (a hard refresh would also work).
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0].rstrip("/") == "/health":
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("", port), DemoHandler)
    print(f"serving {ROOT} on http://localhost:{port} (GET /health -> ok)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
