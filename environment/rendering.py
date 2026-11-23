"""Live 3D viewer for FarmEaseEnv.

The Three.js page (assets/viewer.html) cannot talk to Python directly, so we keep
it simple: Python writes the current state to assets/state.json every step, a tiny
local web server serves the assets folder, and the page polls the JSON a few
times per second.
"""

import json
import os
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
STATE_FILE = ASSETS_DIR / "state.json"


class QuietHandler(SimpleHTTPRequestHandler):
    """Serves files without printing a log line for every poll."""

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        # Make sure the browser always fetches the newest state.json
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class FarmViewer:
    def __init__(self, port=8765, open_browser=True):
        handler = partial(QuietHandler, directory=str(ASSETS_DIR))
        self.server = self._start_server(handler, port)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

        self.url = f"http://localhost:{self.port}/viewer.html"
        print(f"[viewer] 3D field view at {self.url}")
        if open_browser:
            webbrowser.open(self.url)

    @staticmethod
    def _start_server(handler, port):
        # If the port is busy (e.g. an old run still open), let the OS pick one
        try:
            return ThreadingHTTPServer(("localhost", port), handler)
        except OSError:
            return ThreadingHTTPServer(("localhost", 0), handler)

    def update(self, state):
        """Write the state atomically so the page never reads half a file."""
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        # On Windows the replace can fail while the server is reading the file
        for _ in range(10):
            try:
                os.replace(tmp, STATE_FILE)
                return
            except PermissionError:
                time.sleep(0.01)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
