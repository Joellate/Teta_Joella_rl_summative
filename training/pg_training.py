"""Policy-gradient methods on FarmEaseEnv with TorchRL: REINFORCE, PPO and A2C.

    uv run training/pg_training.py --algo all          # 10 runs of each
    uv run training/pg_training.py --algo ppo --run 4  # one run
    uv run training/pg_training.py --quick             # one tiny run per algorithm
"""

import argparse

import torch
from tensordict.nn import TensorDictModule
from torch.distributions import Categorical
from torchrl.collectors import Collector
from torchrl.modules import ProbabilisticActor, ValueOperator
from torchrl.objectives import A2CLoss, ClipPPOLoss, ReinforceLoss
from torchrl.objectives.value import GAE

from training.common import (
    LOGS_DIR,
    MODELS_DIR,
    NUM_ACTIONS,
    QUICK_FRAMES,
    TOTAL_FRAMES,
    CsvLogger,
    Timer,
    build_mlp,
    evaluate,
    finished_episodes,
    make_env,
    save_model,
    seed_everything,
)

# ---------------------------------------------------------------------------
# Hyperparameter runs. Run 1 of each is the baseline; the others change one
# or two settings so we can see what each one does.
# ---------------------------------------------------------------------------

REINFORCE_BASE = {
    "lr": 1e-3,
    "gamma": 0.99,
    "entropy_coef": 0.01,
    "baseline": True,
    "episodes_per_update": 4,
    "hidden": [128, 128],
}
REINFORCE_RUNS = [
    {**REINFORCE_BASE, "note": "baseline (with value baseline)"},
    {**REINFORCE_BASE, "baseline": False, "note": "no baseline"},
    {**REINFORCE_BASE, "lr": 3e-4, "note": "lower learning rate"},
    {**REINFORCE_BASE, "lr": 3e-3, "note": "higher learning rate"},
    {**REINFORCE_BASE, "gamma": 0.95, "note": "shorter horizon (gamma 0.95)"},
    {**REINFORCE_BASE, "entropy_coef": 0.0, "note": "no entropy bonus"},
    {**REINFORCE_BASE, "entropy_coef": 0.05, "note": "strong entropy bonus"},
    {**REINFORCE_BASE, "episodes_per_update": 1, "note": "update after every episode"},
    {**REINFORCE_BASE, "episodes_per_update": 10, "note": "10 episodes per update"},
    {**REINFORCE_BASE, "hidden": [64], "note": "small network"},
]

PPO_BASE = {
    "lr": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_epsilon": 0.2,
    "entropy_coef": 0.01,
    "frames_per_batch": 2048,
    "epochs": 4,
    "minibatch_size": 256,
    "hidden": [128, 128],
}
PPO_RUNS = [
    {**PPO_BASE, "note": "baseline"},
    {**PPO_BASE, "lr": 1e-3, "note": "higher learning rate"},
    {**PPO_BASE, "gamma": 0.95, "note": "shorter horizon (gamma 0.95)"},
    {**PPO_BASE, "gae_lambda": 0.8, "note": "lower GAE lambda"},
    {**PPO_BASE, "clip_epsilon": 0.1, "note": "tighter clip"},
    {**PPO_BASE, "clip_epsilon": 0.3, "note": "looser clip"},
    {**PPO_BASE, "entropy_coef": 0.05, "note": "strong entropy bonus"},
    {**PPO_BASE, "frames_per_batch": 512, "minibatch_size": 128, "note": "small rollouts"},
    {**PPO_BASE, "epochs": 10, "note": "10 epochs per batch"},
    {**PPO_BASE, "minibatch_size": 64, "note": "small minibatches"},
]

A2C_BASE = {
    "lr": 7e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "frames_per_batch": 32,
    "hidden": [128, 128],
}
A2C_RUNS = [
    {**A2C_BASE, "note": "baseline"},
    {**A2C_BASE, "lr": 2e-4, "note": "lower learning rate"},
    {**A2C_BASE, "lr": 2e-3, "note": "higher learning rate"},
    {**A2C_BASE, "gamma": 0.95, "note": "shorter horizon (gamma 0.95)"},
    {**A2C_BASE, "gae_lambda": 1.0, "note": "GAE lambda 1 (Monte Carlo-like)"},
    {**A2C_BASE, "entropy_coef": 0.0, "note": "no entropy bonus"},
    {**A2C_BASE, "entropy_coef": 0.05, "note": "strong entropy bonus"},
    {**A2C_BASE, "value_coef": 1.0, "note": "value loss weight 1.0"},
    {**A2C_BASE, "value_coef": 0.25, "note": "value loss weight 0.25"},
    {**A2C_BASE, "frames_per_batch": 128, "note": "longer rollouts (128 steps)"},
]

ALL_RUNS = {"reinforce": REINFORCE_RUNS, "ppo": PPO_RUNS, "a2c": A2C_RUNS}
MAX_GRAD_NORM = 1.0


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def make_actor_critic(env, hidden):
    """Policy network (observation -> action logits) and value network (-> V(s))."""
    actor_net = build_mlp(hidden, NUM_ACTIONS)
    actor = ProbabilisticActor(
        TensorDictModule(actor_net, in_keys=["observation"], out_keys=["logits"]),
        in_keys=["logits"],
        spec=env.action_spec,
        distribution_class=Categorical,
        return_log_prob=True,
    )
    critic = ValueOperator(build_mlp(hidden, 1), in_keys=["observation"])
    return actor_net, actor, critic


def gradient_step(loss, loss_module, optimizer):
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(loss_module.parameters(), MAX_GRAD_NORM)
    optimizer.step()


def total_loss(losses):
    """Add up every loss term. With entropy_coef = 0 TorchRL leaves out loss_entropy."""
    return sum(value for key, value in losses.items() if key.startswith("loss_"))


def policy_entropy(losses, actor, data):
    """Entropy for the logs (the loss only reports it when the bonus is on)."""
    if "entropy" in losses.keys():
        return losses["entropy"].item()
    with torch.no_grad():
        return actor.get_dist(data).entropy().mean().item()


def discounted_returns(rewards, dones, gamma):
    """G_t = r_t + gamma * G_{t+1}, restarting at the end of every episode."""
    returns = torch.zeros_like(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        if dones[t]:
            running = 0.0
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def print_progress(algo, logger, frames, batch_frames, every=10_000):
    """Print roughly every `every` frames (batches rarely land exactly on it)."""
    if frames % every < batch_frames:
        print(f"  [{algo} {logger.name}] frames {frames:7d} | last-20 reward {logger.recent_mean():7.2f}")


# ---------------------------------------------------------------------------
# REINFORCE
# ---------------------------------------------------------------------------


def train_reinforce(config, logger, total_frames):
    env = make_env()
    actor_net, actor, critic = make_actor_critic(env, config["hidden"])

    # trajs_per_batch makes the collector hand us whole episodes, which
    # Monte Carlo returns need. "cat" puts them one after another in time.
    collector = Collector(
        env,
        actor,
        frames_per_batch=180,
        total_frames=total_frames,
        trajs_per_batch=config["episodes_per_update"],
        traj_format="cat",
        auto_register_policy_transforms=False,
    )
    loss_module = ReinforceLoss(actor, critic)
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=config["lr"])

    frames = 0
    for data in collector:
        frames += data.numel()
        rewards = data["next", "reward"].reshape(-1)
        dones = data["next", "done"].reshape(-1)
        returns = discounted_returns(rewards, dones, config["gamma"])

        if config["baseline"]:
            # Subtract the learned value V(s) so the update only pushes on
            # actions that did better than expected (lower variance).
            with torch.no_grad():
                values = critic(data.clone())["state_value"].reshape(-1)
            advantage = returns - values
        else:
            advantage = returns
        # Scale (but do not centre) so learning rate means the same across runs
        advantage = advantage / (advantage.std() + 1e-8)
        data["advantage"] = advantage.unsqueeze(-1)
        data["value_target"] = returns.unsqueeze(-1)

        losses = loss_module(data)
        entropy = actor.get_dist(data).entropy().mean()
        loss = losses["loss_actor"] - config["entropy_coef"] * entropy
        if config["baseline"]:
            loss = loss + losses["loss_value"]
        gradient_step(loss, loss_module, optimizer)

        logger.log(frames, finished_episodes(data), entropy=entropy.item(), value_loss=losses["loss_value"].item())
        print_progress("reinforce", logger, frames, data.numel())

    collector.shutdown()
    return actor_net


# ---------------------------------------------------------------------------
# PPO and A2C (both use GAE advantages from a learned critic)
# ---------------------------------------------------------------------------


def train_ppo(config, logger, total_frames):
    env = make_env()
    actor_net, actor, critic = make_actor_critic(env, config["hidden"])
    collector = Collector(
        env,
        actor,
        frames_per_batch=config["frames_per_batch"],
        total_frames=total_frames,
        auto_register_policy_transforms=False,
    )
    advantage_module = GAE(
        gamma=config["gamma"], lmbda=config["gae_lambda"], value_network=critic, average_gae=True
    )
    loss_module = ClipPPOLoss(
        actor,
        critic,
        clip_epsilon=config["clip_epsilon"],
        entropy_coeff=config["entropy_coef"],
        critic_coeff=0.5,
    )
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=config["lr"])

    frames = 0
    for data in collector:
        frames += data.numel()
        with torch.no_grad():
            advantage_module(data)
        flat = data.reshape(-1)

        # Several passes over the same batch in shuffled minibatches; the
        # clipping keeps each update close to the policy that collected it.
        for _ in range(config["epochs"]):
            order = torch.randperm(flat.numel())
            for start in range(0, flat.numel(), config["minibatch_size"]):
                batch = flat[order[start : start + config["minibatch_size"]]]
                losses = loss_module(batch)
                gradient_step(total_loss(losses), loss_module, optimizer)

        logger.log(
            frames,
            finished_episodes(data),
            entropy=policy_entropy(losses, actor, batch),
            value_loss=losses["loss_critic"].item(),
        )
        print_progress("ppo", logger, frames, data.numel())

    collector.shutdown()
    return actor_net


def train_a2c(config, logger, total_frames):
    env = make_env()
    actor_net, actor, critic = make_actor_critic(env, config["hidden"])
    collector = Collector(
        env,
        actor,
        frames_per_batch=config["frames_per_batch"],
        total_frames=total_frames,
        auto_register_policy_transforms=False,
    )
    advantage_module = GAE(
        gamma=config["gamma"], lmbda=config["gae_lambda"], value_network=critic, average_gae=True
    )
    loss_module = A2CLoss(
        actor,
        critic,
        entropy_coeff=config["entropy_coef"],
        critic_coeff=config["value_coef"],
    )
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=config["lr"])

    frames = 0
    for data in collector:
        frames += data.numel()
        with torch.no_grad():
            advantage_module(data)
        # A2C: a single gradient step on each fresh short rollout
        losses = loss_module(data)
        gradient_step(total_loss(losses), loss_module, optimizer)

        logger.log(
            frames,
            finished_episodes(data),
            entropy=policy_entropy(losses, actor, data),
            value_loss=losses["loss_critic"].item(),
        )
        print_progress("a2c", logger, frames, data.numel())

    collector.shutdown()
    return actor_net


TRAIN_FUNCTIONS = {"reinforce": train_reinforce, "ppo": train_ppo, "a2c": train_a2c}


def run_one(algo, run_id, config, total_frames, logs_dir, models_dir):
    seed_everything()
    timer = Timer()
    run_name = f"run_{run_id:02d}"
    print(f"{algo.upper()} {run_name}: {config['note']}")

    logger = CsvLogger(logs_dir / algo / f"{run_name}.csv")
    actor_net = TRAIN_FUNCTIONS[algo](config, logger, total_frames)
    logger.close()

    seconds = timer.seconds()
    # A policy-gradient agent acts by sampling from its policy, so that is the
    # main score. The greedy (most likely action) score is kept for comparison.
    results = evaluate(actor_net, sample=True)
    results["greedy"] = evaluate(actor_net, sample=False)
    save_model(actor_net, models_dir, f"{algo}_{run_name}", algo, config, results, seconds, total_frames)
    print(
        f"{algo.upper()} {run_name} done in {seconds:.0f}s | eval reward {results['mean_reward']:.2f}"
        f" ± {results['std_reward']:.2f} | success {results['success_rate']:.0%}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["reinforce", "ppo", "a2c", "all"], default="all")
    parser.add_argument("--run", type=int, help="only train this run number (1-10)")
    parser.add_argument("--quick", action="store_true", help="one tiny run per algorithm")
    args = parser.parse_args()

    algos = ["reinforce", "ppo", "a2c"] if args.algo == "all" else [args.algo]
    for algo in algos:
        if args.quick:
            run_one(algo, 1, ALL_RUNS[algo][0], QUICK_FRAMES, LOGS_DIR / "quick", MODELS_DIR / "quick" / "pg")
            continue
        for i, config in enumerate(ALL_RUNS[algo]):
            if args.run and args.run != i + 1:
                continue
            run_one(algo, i + 1, config, TOTAL_FRAMES, LOGS_DIR, MODELS_DIR / "pg")


if __name__ == "__main__":
    main()
