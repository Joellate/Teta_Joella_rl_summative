"""Live 3D viewer for FarmEaseEnv.

The Three.js page (assets/viewer.html) cannot talk to Python directly, so a tiny
local web server sits in between: it serves the project folder, and answers
/assets/state.json with the latest state that Python handed to update(). The
page polls that URL a few times per second.

The state is kept in memory rather than written to a file: on Windows a file
that the server is reading cannot be replaced, which made updates fail and
requests break mid-way.

Open the page through the server (http://127.0.0.1:<port>/assets/viewer.html);
a file:// page is not allowed to fetch state.json.
"""

import json
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_URL = "/assets/state.json"  # viewer.html fetches "state.json" next to itself


class ViewerHandler(SimpleHTTPRequestHandler):
    """Serves the project files, plus the live state from memory."""

    def __init__(self, *args, viewer, **kwargs):
        self.viewer = viewer
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] == STATE_URL:
            self.viewer.page_connected.set()  # the page is open and polling
            body = self.viewer.state_json().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def end_headers(self):
        # Make sure the browser always fetches the newest state
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):
        pass  # no log line for every poll


class ViewerServer(ThreadingHTTPServer):
    # Python turns this on by default. On Windows it lets a second server bind a
    # port that is already in use, so the browser could talk to an old run.
    # With it off we get an error instead and pick another port.
    allow_reuse_address = False


class FarmViewer:
    def __init__(self, first_state, port=8765, open_browser=True):
        # Extra fields for the HUD that are not part of the env state,
        # e.g. {"episode": "Episode 2/3"} or {"error": "..."}
        self.extra = {}
        self.lock = threading.Lock()
        self.page_connected = threading.Event()  # set on the page's first poll
        self.update(first_state)  # the page has something to show straight away

        handler = partial(ViewerHandler, viewer=self, directory=str(PROJECT_DIR))
        self.server = self._start_server(handler, port)
        self.port = self.server.server_address[1]
        # Not a daemon thread: the server keeps running even if the main
        # program crashes, so the page can still show the last state and error.
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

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
        with self.lock:
            self.state = state

    def set_info(self, **fields):
        """Add HUD fields such as episode="Episode 2/3" or error="..."."""
        with self.lock:
            self.extra.update(fields)

    def state_json(self):
        # served_at is a heartbeat only this server adds: the page uses it to
        # tell a live state from an old state.json file read from disk.
        with self.lock:
            return json.dumps({**self.state, **self.extra, "served_at": time.time()})

    def wait_for_page(self, timeout=20.0):
        """Wait until the browser page polls us, so no steps are missed at the start.

        Opening the browser and loading Three.js can take several seconds.
        """
        print("[viewer] waiting for the page to connect...", flush=True)
        if self.page_connected.wait(timeout):
            time.sleep(1.0)  # give the 3D scene a moment to build after the first poll
            print("[viewer] page connected", flush=True)
        else:
            print(f"[viewer] no page after {timeout:.0f}s, starting anyway. Open {self.url}", flush=True)

    def keep_open(self):
        """Keep serving the last state until the user presses Ctrl+C."""
        print("[viewer] The viewer stays open; press Ctrl+C to quit.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass

    def close(self):
        self.server.shutdown()
        self.server.server_close()
