"""Live 3D viewer for FarmEaseEnv.

The Three.js page (assets/viewer.html) cannot talk to Python directly, so we keep
it simple: Python writes the current state to assets/state.json every step, a tiny
local web server serves the project folder, and the page polls the JSON a few
times per second. The page must be opened through the server
(http://127.0.0.1:<port>/assets/viewer.html); a file:// page is not allowed to
fetch state.json.
"""

import json
import os
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_DIR / "assets" / "state.json"  # viewer.html fetches "state.json" next to itself


class QuietHandler(SimpleHTTPRequestHandler):
    """Serves files without printing a log line for every poll."""

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        # Make sure the browser always fetches the newest state.json
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class ViewerServer(ThreadingHTTPServer):
    # Python turns this on by default. On Windows it lets a second server bind a
    # port that is already in use, so the browser could talk to an old run.
    # With it off we get an error instead and pick another port.
    allow_reuse_address = False


class FarmViewer:
    def __init__(self, first_state, port=8765, open_browser=True):
        # 1. Write the start state, so the page has something to show at once
        self.update(first_state)

        # 2. Start the server in a background thread
        handler = partial(QuietHandler, directory=str(PROJECT_DIR))
        self.server = self._start_server(handler, port)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

        # 3. Only now open the browser
        self.url = f"http://127.0.0.1:{self.port}/assets/viewer.html"
        print(f"[viewer] 3D field view at {self.url}", flush=True)
        if open_browser:
            webbrowser.open(self.url)

    @staticmethod
    def _start_server(handler, port):
        # 127.0.0.1 rather than "localhost": some browsers try IPv6 (::1) first
        try:
            return ViewerServer(("127.0.0.1", port), handler)
        except OSError:
            print(f"[viewer] port {port} is busy, using a free one", flush=True)
            return ViewerServer(("127.0.0.1", 0), handler)  # 0 = let the OS pick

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

    def keep_open(self):
        """Keep serving the last state until the user presses Ctrl+C."""
        print("[viewer] Finished. The viewer stays open; press Ctrl+C to quit.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass

    def close(self):
        self.server.shutdown()
        self.server.server_close()
