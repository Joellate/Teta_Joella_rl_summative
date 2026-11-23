"""Hand-written reference policies, scored on the same 20 unseen seeds as the agents.

    uv run scripts/baselines.py

They give a scale for reading the RL results:
- random:         uniform random actions
- wait and sell:  do nothing until day 19, walk to the cooperative, sell on day 20
- scout sweep:    walk the field in a snake, scout every plot, treat by the label,
                  then go and sell (uses only what the farmer can observe)
- oracle:         cheats by reading the hidden plot status; an upper bound
"""

import numpy as np

from environment.custom_env import (
    BUYER_POS,
    EAST,
    FUNGAL,
    K_FUNGAL,
    K_VIRAL,
    NORTH,
    SCOUT,
    SELL,
    SOUTH,
    SPRAY,
    UPROOT,
    VIRAL,
    WAIT,
    WEST,
    FarmEaseEnv,
    plot_index,
)
from training.common import EVAL_SEEDS

SNAKE = [(x if y % 2 == 0 else 4 - x, y) for y in range(5) for x in range(5)]


def step_towards(env, target):
    tx, ty = target
    if tx > env.agent_x:
        return EAST
    if tx < env.agent_x:
        return WEST
    if ty > env.agent_y:
        return SOUTH
    if ty < env.agent_y:
        return NORTH
    return None


def go_and_sell(env):
    """Wait until day 19, then walk to the buyer and sell on day 20."""
    if env.day < 19:
        return WAIT
    move = step_towards(env, BUYER_POS)
    if move is not None:
        return move
    return SELL if env.day >= 20 else WAIT


class RandomPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        return int(self.rng.integers(9))


class WaitAndSell:
    def act(self, env):
        return go_and_sell(env)


class ScoutSweep:
    def __init__(self):
        self.target = 0  # index into SNAKE
        self.scouted_here = False

    def act(self, env):
        here = plot_index(env.agent_x, env.agent_y)
        on_buyer = (env.agent_x, env.agent_y) == BUYER_POS
        if env.day >= 19:
            return go_and_sell(env)
        if not on_buyer:
            if not self.scouted_here:
                self.scouted_here = True
                return SCOUT
            if env.known[here] == K_FUNGAL:
                return SPRAY
            if env.known[here] == K_VIRAL:
                return UPROOT
        # Move along the snake; start again from the top when it is done
        if (env.agent_x, env.agent_y) == SNAKE[self.target]:
            self.target = (self.target + 1) % len(SNAKE)
        self.scouted_here = False
        return step_towards(env, SNAKE[self.target])


class Oracle:
    def act(self, env):
        sick = [i for i in range(25) if env.status[i] in (FUNGAL, VIRAL)]
        if not sick or env.day >= 19:
            return go_and_sell(env)
        here = plot_index(env.agent_x, env.agent_y)
        if here in sick:
            return SPRAY if env.status[here] == FUNGAL else UPROOT
        nearest = min(sick, key=lambda i: abs(i % 5 - env.agent_x) + abs(i // 5 - env.agent_y))
        return step_towards(env, (nearest % 5, nearest // 5))


def score(make_policy):
    rewards, sold = [], []
    for seed in EVAL_SEEDS:
        env = FarmEaseEnv()
        env.reset(seed=seed)
        policy = make_policy(seed)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(policy.act(env))
            done = terminated or truncated
        rewards.append(env.cumulative_reward)
        sold.append(info["success"])
    return np.mean(rewards), np.std(rewards), np.mean(sold)


def main():
    policies = {
        "random": RandomPolicy,
        "wait and sell": lambda seed: WaitAndSell(),
        "scout sweep": lambda seed: ScoutSweep(),
        "oracle (sees hidden state)": lambda seed: Oracle(),
    }
    print(f"{'policy':28s} {'mean reward':>12s} {'std':>7s} {'sold':>6s}")
    for name, make_policy in policies.items():
        mean, std, sold = score(make_policy)
        print(f"{name:28s} {mean:12.2f} {std:7.2f} {sold:6.0%}")


if __name__ == "__main__":
    main()
