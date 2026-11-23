"""Helpers shared by the DQN and policy-gradient training scripts."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchrl.envs import GymWrapper, RewardSum, StepCounter, TransformedEnv
from torchrl.envs.libs.gym import default_info_dict_reader

from environment.custom_env import OBS_SIZE, FarmEaseEnv

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
MODELS_DIR = ROOT / "models"

NUM_ACTIONS = 9
TRAIN_SEED = 0  # every algorithm and every run trains on the same seed
EVAL_SEEDS = list(range(10_000, 10_020))  # 20 field layouts never used in training

# Same frame budget for every algorithm so the comparison is fair.
# Chosen after timing one run (see README).
TOTAL_FRAMES = 307_200  # 300k-ish, and a multiple of every batch size we use
QUICK_FRAMES = 4_096
SHAPED_REWARD = True  # train on the shaped reward (see FarmEaseEnv._shaping_potential)


def make_env(seed=TRAIN_SEED):
    """FarmEaseEnv wrapped for TorchRL.

    StepCounter adds the episode length and RewardSum the (shaped) training
    return. We also copy the env's plain return out of `info`, so the logs
    show the real FarmEase reward even though training uses the shaped one.
    """
    env = GymWrapper(FarmEaseEnv(shaped_reward=SHAPED_REWARD), categorical_action_encoding=True)
    env.set_info_dict_reader(default_info_dict_reader(["plain_return"]))
    env = TransformedEnv(env)
    env.append_transform(StepCounter())
    env.append_transform(RewardSum())
    env.set_seed(seed)
    return env


def build_mlp(hidden_sizes, out_size, in_size=OBS_SIZE):
    """A plain fully connected network: in -> hidden... -> out."""
    layers = []
    last = in_size
    for size in hidden_sizes:
        layers.append(nn.Linear(last, size))
        layers.append(nn.ReLU())
        last = size
    layers.append(nn.Linear(last, out_size))
    return nn.Sequential(*layers)


def seed_everything(seed=TRAIN_SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)  # small nets: one thread is faster and lets runs go in parallel


def finished_episodes(data):
    """Pull (plain episode reward, episode length) for every episode that ended in this batch."""
    done = data["next", "done"].reshape(-1)
    rewards = data["next", "plain_return"].reshape(-1)[done]
    lengths = data["next", "step_count"].reshape(-1)[done]
    return list(zip(rewards.tolist(), lengths.tolist()))


class CsvLogger:
    """One row per finished episode."""

    FIELDS = ["frames", "episode_reward", "episode_length", "loss", "entropy", "value_loss"]

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.writer.writeheader()
        self.name = path.stem  # e.g. "run_03"
        self.rewards = []

    def log(self, frames, episodes, loss=None, entropy=None, value_loss=None):
        for reward, length in episodes:
            self.rewards.append(reward)
            self.writer.writerow(
                {
                    "frames": frames,
                    "episode_reward": round(reward, 3),
                    "episode_length": int(length),
                    "loss": "" if loss is None else round(loss, 5),
                    "entropy": "" if entropy is None else round(entropy, 5),
                    "value_loss": "" if value_loss is None else round(value_loss, 5),
                }
            )
        self.file.flush()

    def recent_mean(self, n=20):
        if not self.rewards:
            return float("nan")
        return float(np.mean(self.rewards[-n:]))

    def close(self):
        self.file.close()


def evaluate(net, sample=False, seeds=EVAL_SEEDS):
    """Run the trained network on unseen seeds with the plain (unshaped) reward.

    `net` maps an observation to 9 scores (Q-values or policy logits).
    sample=False: always take the highest score (how DQN acts).
    sample=True: sample from softmax(scores) (how a policy-gradient agent acts).
    The sampling uses a generator seeded per episode, so results repeat exactly.
    """
    rewards, successes, lengths = [], [], []
    net.eval()
    for seed in seeds:
        env = FarmEaseEnv()
        obs, info = env.reset(seed=seed)
        generator = torch.Generator().manual_seed(seed)
        done = False
        while not done:
            with torch.no_grad():
                scores = net(torch.as_tensor(obs))
            if sample:
                action = int(torch.multinomial(torch.softmax(scores, -1), 1, generator=generator))
            else:
                action = int(scores.argmax())
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        rewards.append(env.cumulative_reward)
        successes.append(info["success"])
        lengths.append(env.step_count)
    net.train()
    return {
        "mode": "sampled" if sample else "greedy",
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_length": float(np.mean(lengths)),
        "num_episodes": len(seeds),
    }


def save_model(net, folder, name, algo, config, eval_results, train_seconds, frames):
    """Save weights plus a JSON with everything needed to rebuild and compare the model."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), folder / f"{name}.pt")
    info = {
        "algo": algo,
        "name": name,
        "hidden_sizes": config["hidden"],
        "obs_size": OBS_SIZE,
        "num_actions": NUM_ACTIONS,
        "hyperparameters": config,
        "frames": frames,
        "train_seconds": round(train_seconds, 1),
        "eval": eval_results,
    }
    with open(folder / f"{name}.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


class Timer:
    def __init__(self):
        self.start = time.time()

    def seconds(self):
        return time.time() - self.start
