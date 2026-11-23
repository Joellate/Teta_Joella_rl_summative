"""What does the best agent actually do? Numbers for the report.

Plays the best model of each algorithm on the 20 unseen evaluation seeds,
going through the same path the FarmEase app would use:
env.get_state_dict() (plain JSON) -> recommend() -> action name.
It then splits each season's reward into its parts, so we can see where the
negative total comes from.

    uv run scripts/behaviour_stats.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from environment.custom_env import (  # noqa: E402
    ACTION_NAMES,
    ACTIONS_PER_DAY,
    BUYER_POS,
    FarmEaseEnv,
    plot_index,
)
from main import load_best_model, recommend  # noqa: E402
from training.common import EVAL_SEEDS  # noqa: E402

ALGOS = ["dqn", "reinforce", "ppo", "a2c"]
SCOUT, SPRAY, UPROOT = 4, 5, 6  # action numbers


def play_season(env, net, sample, seed):
    """One season through get_state_dict -> recommend. Returns a dict of counts."""
    env.reset(seed=seed)
    generator = torch.Generator().manual_seed(seed)  # same sampling as the evaluation
    counts = {name: 0 for name in ACTION_NAMES}
    good_sprays = wrong_sprays = good_uproots = wrong_uproots = 0
    sell_reward = 0.0
    treatment_reward = 0.0
    done = False
    while not done:
        state = env.get_state_dict()  # what the app would store and send
        action_name = recommend(state, net, sample=sample, generator=generator)
        action = ACTION_NAMES.index(action_name)

        # Look at the hidden status before acting, to know if a treatment was right
        here = plot_index(env.agent_x, env.agent_y)
        on_buyer = (env.agent_x, env.agent_y) == BUYER_POS
        status = state["plots"][here]["status"]
        if action == SPRAY and not on_buyer:
            good_sprays += status == "fungal"
            wrong_sprays += status != "fungal"
            treatment_reward += 2.0 if status == "fungal" else -2.0
        if action == UPROOT and not on_buyer:
            good_uproots += status == "viral"
            wrong_uproots += status != "viral"
            treatment_reward += {"viral": 2.0, "fungal": -1.0}.get(status, -3.0)

        before = env.cumulative_reward
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        counts[action_name] += 1
        if info["end_reason"] == "sold":
            # the sale step also paid the -0.1 time cost
            sell_reward = env.cumulative_reward - before + 0.1

    time_cost = -0.1 * env.step_count
    scout_cost = -0.2 * counts[ACTION_NAMES[SCOUT]]
    end_penalty = {"bankrupt": -50.0, "season over without selling": -10.0}.get(info["end_reason"], 0.0)
    # Whatever is left is the -0.5 per sick plot paid at the end of each day
    disease_cost = env.cumulative_reward - time_cost - scout_cost - treatment_reward - sell_reward - end_penalty
    return {
        "reward": env.cumulative_reward,
        "scout_cost": scout_cost,
        "treatment_reward": treatment_reward,
        "end_penalty": end_penalty,
        "disease_cost": disease_cost,
        "sold": info["end_reason"] == "sold",
        "sell_day": env.day if info["end_reason"] == "sold" else None,
        "steps": env.step_count,
        "healthy_at_end": info["healthy"],
        "time_cost": time_cost,
        "scouts": counts[ACTION_NAMES[SCOUT]],
        "good_sprays": good_sprays,
        "wrong_sprays": wrong_sprays,
        "good_uproots": good_uproots,
        "wrong_uproots": wrong_uproots,
        "sell_reward": sell_reward,
        "counts": counts,
    }


def summarise(algo, info, seasons):
    def mean(key):
        values = [s[key] for s in seasons if s[key] is not None]
        return float(np.mean(values)) if values else float("nan")

    sold = [s for s in seasons if s["sold"]]
    print(f"\n=== {algo.upper()} best run: {info['name']} ({len(seasons)} unseen seeds) ===")
    print(f"mean reward          {mean('reward'):8.2f}  (std {np.std([s['reward'] for s in seasons]):.2f})")
    print(f"sold before day 30   {len(sold)}/{len(seasons)}")
    if sold:
        days = [s["sell_day"] for s in sold]
        print(f"selling day          mean {np.mean(days):.1f}, min {min(days)}, max {max(days)}")
        print(f"sale reward          mean {np.mean([s['sell_reward'] for s in sold]):.2f}")
    print(f"steps per season     {mean('steps'):8.1f}  (= {mean('steps') / ACTIONS_PER_DAY:.1f} days)")
    print(f"time cost (-0.1/step){mean('time_cost'):8.2f}")
    print(f"healthy plots at end {mean('healthy_at_end'):8.1f} of 24")
    print(f"scouts               {mean('scouts'):8.1f}")
    print(f"sprays good / wrong  {mean('good_sprays'):5.2f} / {mean('wrong_sprays'):.2f}")
    print(f"uproots good / wrong {mean('good_uproots'):5.2f} / {mean('wrong_uproots'):.2f}")
    print(
        "reward breakdown     "
        f"time {mean('time_cost'):.2f} | scouting {mean('scout_cost'):.2f} | treatments {mean('treatment_reward'):.2f} | "
        f"sick plots per day {mean('disease_cost'):.2f} | sale {np.mean([s['sell_reward'] for s in seasons]):.2f} | "
        f"end penalty {mean('end_penalty'):.2f}"
    )
    totals = {name: np.mean([s["counts"][name] for s in seasons]) for name in ACTION_NAMES}
    print("actions per season   " + ", ".join(f"{name} {n:.1f}" for name, n in totals.items()))


def main():
    for algo in ALGOS:
        net, info = load_best_model(algo)
        sample = info["eval"]["mode"] == "sampled"
        env = FarmEaseEnv()
        seasons = [play_season(env, net, sample, seed) for seed in EVAL_SEEDS]
        summarise(algo, info, seasons)
        # Sanity check: going through get_state_dict gives the same score as training/common.evaluate
        assert abs(np.mean([s["reward"] for s in seasons]) - info["eval"]["mean_reward"]) < 1e-3


if __name__ == "__main__":
    main()
