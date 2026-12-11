#!/usr/bin/env python3
"""Static file server for the browser demo, the tenant-side access-token
broker, and a /health endpoint.

Usage:
    python3 web/serve.py --app-key KEY [--host HOST] [--port PORT] [--api-url URL] [--ws-url URL]

The ACP WebSocket URL is given to the page by GET /api/config, so the browser
never needs an address field.

The app's API key is a tenant secret: it is supplied to THIS PROCESS only
(--app-key) and is never sent to the browser. The browser calls
GET /api/access_token on this server; this server exchanges the app key plus the
browser's opaque ``subject`` (a persistent cookie) for a JWT by calling the
the API's POST /api/access_token, then returns only that JWT to the page.

The page also calls GET /api/app and POST /api/v1/chat/completions here. This
server attaches the cached access token as an Authorization header and forwards
the request to the upstream API, so the browser needs no credentials or CORS.
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COOKIE_NAME = "ha_sub"
COOKIE_MAX_AGE = 365 * 24 * 60 * 60
# Refresh a cached access token a minute before it expires.
REFRESH_MARGIN_SECS = 60

app_key = ""
api_url = ""
ws_url = ""
_token_cache = {}
_token_lock = threading.Lock()


class TokenError(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def subject_from_cookie(handler):
    """Return this browser's stable subject; mark the response to set it."""
    cookie = SimpleCookie()
    try:
        cookie.load(handler.headers.get("Cookie", ""))
    except Exception:
        pass
    morsel = cookie.get(COOKIE_NAME)
    if morsel and 1 <= len(morsel.value) <= 256:
        return morsel.value
    if not getattr(handler, "_new_subject", None):
        handler._new_subject = uuid.uuid4().hex
    return handler._new_subject


def fetch_access_token(subject):
    """Exchange the tenant app key + subject for a JWT from the API."""
    now = time.time()
    with _token_lock:
        cached = _token_cache.get(subject)
        if cached and cached["expires_at"] - now > REFRESH_MARGIN_SECS:
            return cached

    body = json.dumps({"app_key": app_key, "subject": subject}).encode("utf-8")
    request = urllib.request.Request(
        f"{api_url}/api/access_token",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            token = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            reason = json.loads(exc.read().decode("utf-8")).get("error", "upstream_error")
        except Exception:
            reason = "upstream_error"
        raise TokenError(502, reason) from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise TokenError(502, "api_unavailable") from exc
    if not token.get("access_token") or not isinstance(token.get("expires_at"), (int, float)):
        raise TokenError(502, "invalid_upstream_response")

    with _token_lock:
        _token_cache[subject] = token
    return token


def fetch_app_info(access_token):
    """Fetch the app row's model/context settings from the agent API."""
    request = urllib.request.Request(
        f"{api_url}/api/app",
        headers={"Authorization": f"Bearer {access_token}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            reason = json.loads(exc.read().decode("utf-8")).get("error", "upstream_error")
        except Exception:
            reason = "upstream_error"
        raise TokenError(exc.code, reason) from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise TokenError(502, "api_unavailable") from exc
    if not isinstance(data, dict):
        raise TokenError(502, "invalid_upstream_response")
    return data


def call_chat_completion(payload, access_token):
    """Forward an OpenAI-style completion to the API with the cached token."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{api_url}/api/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {access_token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            reason = json.loads(exc.read().decode("utf-8")).get("error", "upstream_error")
        except Exception:
            reason = "upstream_error"
        # Preserve upstream 4xx so the browser sees a real OpenAI-style error.
        raise TokenError(exc.code, reason) from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise TokenError(502, "api_unavailable") from exc
    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        raise TokenError(502, "invalid_upstream_response")
    return data


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        self._new_subject = None
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        # Always serve the latest demo files; avoids stale cached HTML.
        self.send_header("Cache-Control", "no-store, max-age=0")
        if self._new_subject:
            # HttpOnly: JavaScript never reads the subject; it only calls the
            # /api/* endpoints and lets the server set/refresh the cookie.
            self.send_header(
                "Set-Cookie",
                f"{COOKIE_NAME}={self._new_subject}; Path=/; "
                f"Max-Age={COOKIE_MAX_AGE}; SameSite=Lax; HttpOnly",
            )
        super().end_headers()

    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            self._json(200, {"status": "ok"})
            return
        if path == "/api/config":
            self._json(200, {"wsUrl": ws_url})
            return
        if path == "/api/app":
            try:
                subject = subject_from_cookie(self)
                token = fetch_access_token(subject)
                info = fetch_app_info(token["access_token"])
            except TokenError as exc:
                self._json(exc.status, {"error": exc.reason})
                return
            self._json(200, info)
            return
        if path == "/api/access_token":
            try:
                subject = subject_from_cookie(self)
                token = fetch_access_token(subject)
            except TokenError as exc:
                self._json(exc.status, {"error": exc.reason})
                return
            # Only the JWT crosses into the browser. The app key stays here.
            self._json(200, token)
            return
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path != "/api/v1/chat/completions":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                self._json(400, {"error": "invalid_request"})
                return
            subject = subject_from_cookie(self)
            token = fetch_access_token(subject)
            result = call_chat_completion(payload, token["access_token"])
        except TokenError as exc:
            self._json(exc.status, {"error": exc.reason})
            return
        except (ValueError, UnicodeDecodeError, KeyError):
            self._json(400, {"error": "invalid_request"})
            return
        self._json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="listen address (default 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="listen port (default 8000)",
    )
    parser.add_argument(
        "--app-key",
        default="",
        help="tenant app API key; never sent to browsers",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8080",
        help="base URL of the agent API service",
    )
    parser.add_argument(
        "--ws-url",
        default="ws://127.0.0.1:8080/acp",
        help="ACP WebSocket URL handed to the browser",
    )
    args = parser.parse_args()
    global app_key, api_url, ws_url
    app_key = args.app_key
    api_url = args.api_url.rstrip("/")
    ws_url = args.ws_url
    if not app_key:
        parser.error("an app API key is required: pass --app-key")

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(
        f"serving {ROOT} on http://{args.host}:{args.port} "
        f"(api {api_url}; ws {ws_url}; /api/config, /api/access_token, "
        f"/api/app, /api/v1/chat/completions)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
