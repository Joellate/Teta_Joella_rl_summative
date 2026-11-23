"""The viewer server answers state.json from memory, with the extra HUD fields."""

import json
import urllib.request

from environment.custom_env import FarmEaseEnv
from environment.rendering import FarmViewer


def get_state(viewer):
    url = f"http://127.0.0.1:{viewer.port}/assets/state.json?t=1"
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read())


def test_viewer_serves_latest_state_and_info():
    env = FarmEaseEnv()
    env.reset(seed=0)
    viewer = FarmViewer(env.get_state_dict(), port=0, open_browser=False)
    try:
        assert get_state(viewer)["step"] == 0

        env.step(7)
        viewer.update(env.get_state_dict())
        viewer.set_info(episode="Episode 1/3", error="boom")
        for _ in range(50):  # many quick polls must all succeed
            state = get_state(viewer)
        assert state["step"] == 1
        assert state["episode"] == "Episode 1/3"
        assert state["error"] == "boom"
        assert state["done"] is False
    finally:
        viewer.close()
