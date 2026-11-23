"""Run the best trained FarmEase agent in the 3D viewer.

    uv run main.py                 # best model over all algorithms
    uv run main.py --algo ppo      # best PPO run
    uv run main.py --no-render     # terminal output only
    uv run main.py --eval          # 20 unseen seasons, no viewer, summary only
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from environment.custom_env import ACTION_NAMES, FarmEaseEnv, observation_from_state
from training.common import EVAL_SEEDS, build_mlp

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


def explain_ending(env):
    """Short reason for the HUD and a longer one for the terminal."""
    if env.end_reason == "sold":
        short = "harvest sold"
        detail = f"harvest sold on day {env.day} with {env.count_healthy()} healthy plots at {env.price:.0f} RWF/kg"
    elif env.end_reason == "bankrupt":
        short = "budget ran out"
        detail = "the budget ran out (spent more on treatment than the farmer had)"
    else:
        short = "season over"
        detail = "day 30 arrived before the harvest was sold"
    return short, detail


MOVES = ACTION_NAMES[:4]  # north, south, west, east


def play_episode(env, net, sample, seed, label, delay, render, wait_for_page=False):
    """Play one season, printing every step. Returns a dict with the episode's numbers."""
    env.reset(seed=seed)  # the first reset also starts the viewer and opens the browser
    env.set_viewer_info(episode=label, finished=None)
    if wait_for_page:
        env.wait_for_viewer()  # do not start walking before the page can show it
    generator = torch.Generator().manual_seed(seed)  # repeatable sampling
    counts = {name: 0 for name in ACTION_NAMES}
    edge_bumps = 0  # moves into the field edge, which leave him where he is

    print(f"=== {label} (seed {seed}) ===")
    print(f"{'step':>4} {'day':>3}  {'position':<14} {'action':<24} {'reward':>7}")
    done = False
    while not done:
        before = (env.agent_x, env.agent_y)
        # The agent only sees the same JSON state the app would store
        action_name = recommend(env.get_state_dict(), net, sample, generator)
        _, reward, terminated, truncated, _ = env.step(ACTION_NAMES.index(action_name))
        done = terminated or truncated
        after = (env.agent_x, env.agent_y)
        counts[action_name] += 1
        if action_name in MOVES and after == before:
            edge_bumps += 1
        move = f"({before[0]},{before[1]})->({after[0]},{after[1]})"
        print(f"{env.step_count:4d} {env.day:3d}  {move:<14} {action_name:<24} {reward:7.2f}")
        if render:
            time.sleep(delay)  # the page polls 4x a second, so it sees every step

    short, detail = explain_ending(env)
    env.set_viewer_info(finished=f"{label} finished: {short}")
    result = {
        "label": label,
        "end": short,
        "sold_day": env.day if env.end_reason == "sold" else None,
        "reward": env.cumulative_reward,
        "scouts": counts[ACTION_NAMES[4]],
        "sprays": counts[ACTION_NAMES[5]],
        "uproots": counts[ACTION_NAMES[6]],
        "healthy": env.count_healthy(),
        "infected": env.count_infected(),
    }

    print(f"\n{label} finished: {detail}")
    print("  actions picked: " + ", ".join(f"{name} {n}" for name, n in counts.items()))
    print(f"  moves that hit the field edge (no movement): {edge_bumps}")
    sold = f"day {result['sold_day']}" if result["sold_day"] is not None else "not sold"
    print(
        f"  end: {short} | sold: {sold} | total reward {result['reward']:.2f} | "
        f"scouts {result['scouts']}, sprays {result['sprays']}, uproots {result['uproots']} | "
        f"plots at the end: {result['healthy']} healthy, {result['infected']} infected\n"
    )
    return result


def print_summary(results):
    print(f"=== Summary of {len(results)} episodes ===")
    print(f"{'episode':<14} {'end':<15} {'sold':>5} {'reward':>8} {'scout':>6} {'spray':>6} {'uproot':>7} {'healthy':>8} {'infected':>9}")
    for r in results:
        sold = str(r["sold_day"]) if r["sold_day"] is not None else "-"
        print(
            f"{r['label']:<14} {r['end']:<15} {sold:>5} {r['reward']:8.2f} {r['scouts']:6d} "
            f"{r['sprays']:6d} {r['uproots']:7d} {r['healthy']:8d} {r['infected']:9d}"
        )
    rewards = [r["reward"] for r in results]
    sold = sum(r["sold_day"] is not None for r in results)
    print(f"mean reward {np.mean(rewards):.2f} | sold in {sold}/{len(results)} episodes\n")


def evaluate_model(net, sample, seeds):
    """Play without the viewer and summarise the results."""
    rewards, selling_days, infected_at_sale = [], [], []
    for seed in seeds:
        env = FarmEaseEnv()
        env.reset(seed=seed)
        generator = torch.Generator().manual_seed(seed)
        done = False
        while not done:
            action_name = recommend(env.get_state_dict(), net, sample, generator)
            _, _, terminated, truncated, _ = env.step(ACTION_NAMES.index(action_name))
            done = terminated or truncated
        rewards.append(env.cumulative_reward)
        if env.end_reason == "sold":
            selling_days.append(env.day)
            infected_at_sale.append(env.count_infected())
    print(f"{len(seeds)} episodes (seeds {seeds[0]}-{seeds[-1]}):")
    print(f"  mean reward        {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  success rate       {len(selling_days) / len(seeds):.0%} (sold before day 30)")
    if selling_days:
        print(f"  selling day        {np.mean(selling_days):.1f} on average")
        print(f"  infected at sale   {np.mean(infected_at_sale):.1f} plots on average (of 24)")


def test_walk(render=True, delay=0.5):
    """No model: walk a square (east x4, south x4, west x4, north x4) to test the viewer."""
    square = ["move east"] * 4 + ["move south"] * 4 + ["move west"] * 4 + ["move north"] * 4
    env = FarmEaseEnv(render_mode="human" if render else None)
    env.reset(seed=10_000)
    env.set_viewer_info(episode="Test walk (no model)", finished=None)
    if render:
        env.wait_for_viewer()  # do not start walking before the page can show it
    print(f"start at ({env.agent_x}, {env.agent_y})")
    for step, action_name in enumerate(square, start=1):
        before = (env.agent_x, env.agent_y)
        env.step(ACTION_NAMES.index(action_name))
        print(f"step {step:2d}  {action_name:<11} ({before[0]}, {before[1]}) -> ({env.agent_x}, {env.agent_y})")
        if render:
            time.sleep(delay)
    env.set_viewer_info(finished="Test walk finished: back at the start")
    if render:
        env.keep_viewer_open()
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGOS, help="use the best run of this algorithm only")
    parser.add_argument("--seed", type=int, default=10_000, help="field layout (10000+ were never seen in training)")
    parser.add_argument("--episodes", type=int, default=3, help="seasons to play back to back")
    parser.add_argument("--delay", type=float, default=0.4, help="seconds between steps, so the walk is easy to follow")
    parser.add_argument("--no-render", action="store_true", help="skip the 3D viewer")
    parser.add_argument("--eval", action="store_true", help="play 20 unseen seasons without the viewer and print a summary")
    parser.add_argument("--test-walk", action="store_true", help="no model: walk a square around the field to test the viewer")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # print each step at once, even when piped

    if args.test_walk:
        test_walk(render=not args.no_render)
        return

    net, info = load_best_model(args.algo)
    ev = info["eval"]
    sample = ev["mode"] == "sampled"  # policy-gradient agents sample, DQN is greedy
    print(f"Loaded {info['algo'].upper()} {info['name']} ({info['hyperparameters']['note']})")
    print(f"  file: {info['weights']}")
    print(
        f"  saved eval on unseen seeds ({ev['mode']} actions): {ev['mean_reward']:.2f} ± {ev['std_reward']:.2f}, "
        f"sold in {ev['success_rate']:.0%} of seasons\n"
    )

    if args.eval:
        evaluate_model(net, sample, EVAL_SEEDS)
        return

    render = not args.no_render
    env = FarmEaseEnv(render_mode="human" if render else None)
    results = []
    try:
        for episode in range(args.episodes):
            label = f"Episode {episode + 1}/{args.episodes}"
            first = episode == 0
            result = play_episode(env, net, sample, args.seed + episode, label, args.delay, render, render and first)
            results.append(result)
            if render:
                time.sleep(2.0)  # show the result before the next season starts
        print_summary(results)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception:
        # Print the full error, and show its last line in the viewer too
        error = traceback.format_exc()
        print("\n[error] main.py stopped because of an error:\n" + error, flush=True)
        env.set_viewer_info(error=error.strip().splitlines()[-1])

    if render:
        env.keep_viewer_open()  # never stop the server just because the episodes ended
    env.close()


if __name__ == "__main__":
    main()
