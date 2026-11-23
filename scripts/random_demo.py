"""Run a random agent in the 3D viewer (useful for report screenshots).

    uv run scripts/random_demo.py --episodes 1 --delay 0.3
"""

import argparse
import time

from environment.custom_env import FarmEaseEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-render", action="store_true", help="run without the viewer")
    args = parser.parse_args()

    env = FarmEaseEnv(render_mode=None if args.no_render else "human")
    actions = env.action_meanings()
    if not args.no_render:
        env.reset(seed=args.seed)  # starts the viewer server and opens the browser
        time.sleep(2.0)  # give the page a moment to load

    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            print(f"day {info['day']:2d} | {actions[action]:24s} | reward {reward:6.2f} | budget {info['budget']:8.0f}")
            if not args.no_render:
                time.sleep(args.delay)
        print(f"episode {episode}: total {env.cumulative_reward:.2f}, ended because: {info['end_reason']}")

    if not args.no_render:
        env.keep_viewer_open()
    env.close()


if __name__ == "__main__":
    main()
