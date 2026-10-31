#!/usr/bin/env python3
"""Serve the SUDO plan and persist its state to the adjacent JSON file."""

import argparse
import json
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
PLAN_FILE = ROOT / "SUDO_V2_TRAINING_PLAN.html"
STATE_FILE = ROOT / "SUDO_V2_TRAINING_STATE.json"
MAX_STATE_BYTES = 2 * 1024 * 1024


def validate_state(state):
    if not isinstance(state, dict) or state.get("version") != 2:
        raise ValueError("State phải là object schema version 2")
    for key in ("checks", "open_states", "code"):
        if not isinstance(state.get(key), dict):
            raise ValueError(f"State field {key!r} phải là object")
    return state


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/state":
            try:
                state = validate_state(json.loads(STATE_FILE.read_text(encoding="utf-8")))
                self._json(200, state)
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/" + PLAN_FILE.name)
            self.end_headers()
            return
        super().do_GET()

    def do_PUT(self):
        if urlparse(self.path).path != "/api/state":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_STATE_BYTES:
                raise ValueError("Kích thước state không hợp lệ")
            state = validate_state(json.loads(self.rfile.read(length)))
            temp = STATE_FILE.with_suffix(".json.tmp")
            temp.write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temp.replace(STATE_FILE)
            self._json(200, {"saved": True})
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    try:
        with urlopen(url + "api/state", timeout=0.4) as response:
            if response.status == 200:
                print(f"State server đã chạy: {url}")
                if not args.no_browser:
                    webbrowser.open(url)
                return
    except Exception:
        pass
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"SUDO training plan: {url}")
    print(f"State file: {STATE_FILE}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
