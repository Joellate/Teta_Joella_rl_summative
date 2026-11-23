"""Run the best trained FarmEase agent in the 3D viewer.

    uv run main.py                 # best model over all algorithms
    uv run main.py --algo ppo      # best PPO run
    uv run main.py --no-render     # terminal output only
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from environment.custom_env import ACTION_NAMES, FarmEaseEnv, observation_from_state
from training.common import build_mlp

MODELS_DIR = Path(__file__).resolve().parent / "models"
ALGOS = ["dqn", "reinforce", "ppo", "a2c"]


def find_models(algo=None):
    """Every saved run (DQN and policy-gradient) with its JSON info."""
    infos = []
    for json_path in list(MODELS_DIR.glob("dqn/run_*.json")) + list(MODELS_DIR.glob("pg/*_run_*.json")):
        info = json.loads(json_path.read_text())
        info["weights"] = json_path.with_suffix(".pt")
        if algo is None or info["algo"] == algo:
            infos.append(info)
    return infos


def load_best_model(algo=None):
    infos = find_models(algo)
    if not infos:
        raise SystemExit("No trained models found. Run the training scripts first (see README).")
    best = max(infos, key=lambda info: info["eval"]["mean_reward"])
    net = build_mlp(best["hidden_sizes"], best["num_actions"])
    net.load_state_dict(torch.load(best["weights"]))
    net.eval()
    return net, best


def recommend(state_dict, net, sample=False, generator=None):
    """What the FarmEase app would call: saved field state (JSON) -> advice.

    The network outputs one score per action (Q-values for DQN, logits for the
    policy-gradient models). DQN advice is the best-scoring action; a
    policy-gradient agent samples from its policy, which is how it was trained
    and evaluated.
    """
    obs = torch.as_tensor(observation_from_state(state_dict))
    with torch.no_grad():
        scores = net(obs)
    if sample:
        action = int(torch.multinomial(torch.softmax(scores, -1), 1, generator=generator))
    else:
        action = int(scores.argmax())
    return ACTION_NAMES[action]


def explain_ending(info, env):
    reason = info["end_reason"]
    if reason == "sold":
        return f"harvest sold at the cooperative on day {env.day} with {env.count_healthy()} healthy plots at {env.price:.0f} RWF/kg"
    if reason == "bankrupt":
        return "the budget ran out (spent more on treatment than the farmer had)"
    return "day 30 arrived before the harvest was sold"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGOS, help="use the best run of this algorithm only")
    parser.add_argument("--seed", type=int, default=10_000, help="field layout (10000+ were never seen in training)")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between steps, so the page (polling 4x a second) sees each one")
    parser.add_argument("--no-render", action="store_true", help="skip the 3D viewer")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # print each step at once, even when piped

    net, info = load_best_model(args.algo)
    ev = info["eval"]
    sample = ev["mode"] == "sampled"  # policy-gradient agents sample, DQN is greedy
    print(f"Loaded {info['algo'].upper()} {info['name']} ({info['hyperparameters']['note']})")
    print(
        f"  eval on unseen seeds ({ev['mode']} actions): {ev['mean_reward']:.2f} ± {ev['std_reward']:.2f}, "
        f"sold in {ev['success_rate']:.0%} of seasons\n"
    )

    env = FarmEaseEnv(render_mode=None if args.no_render else "human")
    if not args.no_render:
        env.reset(seed=args.seed)  # starts the viewer server and opens the browser
        time.sleep(2.0)  # let the page load before the farmer starts moving

    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        generator = torch.Generator().manual_seed(args.seed + episode)  # repeatable sampling
        print(f"=== Season {episode + 1} (seed {args.seed + episode}) ===")
        print(f"{'step':>4} {'day':>3} {'pos':>6}  {'action':<24} {'reward':>7} {'budget':>8} {'total':>8}")
        done = False
        while not done:
            # The agent only sees the same JSON state the app would store
            action_name = recommend(env.get_state_dict(), net, sample, generator)
            action = ACTION_NAMES.index(action_name)
            _, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            pos = f"({env.agent_x},{env.agent_y})"
            print(
                f"{env.step_count:4d} {step_info['day']:3d} {pos:>6}  {action_name:<24} "
                f"{reward:7.2f} {env.budget:8.0f} {env.cumulative_reward:8.2f}"
            )
            if not args.no_render:
                time.sleep(args.delay)
        print(f"Episode ended: {explain_ending(step_info, env)}")
        print(f"Total reward: {env.cumulative_reward:.2f}\n")

    if not args.no_render:
        env.keep_viewer_open()  # the server must outlive the episode, or the page freezes
    env.close()


if __name__ == "__main__":
    main()
