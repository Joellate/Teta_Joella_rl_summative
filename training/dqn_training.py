"""DQN on FarmEaseEnv with TorchRL.

    uv run training/dqn_training.py            # all 10 runs
    uv run training/dqn_training.py --run 3    # only run 3
    uv run training/dqn_training.py --quick    # one tiny run to check things work
"""

import argparse

import torch
from tensordict.nn import TensorDictSequential
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.modules import EGreedyModule, QValueActor
from torchrl.objectives import DQNLoss, HardUpdate, SoftUpdate, ValueEstimators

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

# Run 1 is the baseline; every other run changes one or two settings from it.
# eps_decay is the fraction of the frame budget over which epsilon goes from
# eps_start to eps_end. For hard updates target_update is "every N gradient
# steps", for soft updates it is tau.
BASE = {
    "lr": 1e-3,
    "gamma": 0.99,
    "buffer_size": 50_000,
    "batch_size": 64,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay": 0.3,
    "target": "hard",
    "target_update": 500,
    "hidden": [128, 128],
}
RUNS = [
    {**BASE, "note": "baseline"},
    {**BASE, "lr": 3e-4, "note": "lower learning rate"},
    {**BASE, "lr": 3e-3, "note": "higher learning rate"},
    {**BASE, "gamma": 0.95, "note": "shorter horizon (gamma 0.95)"},
    {**BASE, "buffer_size": 5_000, "batch_size": 32, "note": "small buffer, small batch"},
    {**BASE, "batch_size": 256, "note": "large batch"},
    {**BASE, "eps_decay": 0.1, "eps_end": 0.01, "note": "fast epsilon decay"},
    {**BASE, "eps_decay": 0.6, "eps_end": 0.1, "note": "slow epsilon decay"},
    {**BASE, "target": "soft", "target_update": 0.005, "note": "soft target update (tau 0.005)"},
    {**BASE, "hidden": [256, 256], "target_update": 1000, "note": "bigger network, slower hard update"},
]

FRAMES_PER_BATCH = 16
UPDATES_PER_BATCH = 4  # one gradient step per 4 environment steps
WARMUP_FRAMES = 1_024  # random actions before learning starts


def train_dqn(config, run_name, total_frames, logs_dir, models_dir):
    seed_everything()
    timer = Timer()
    env = make_env()

    # Q-network: observation -> one Q-value per action
    q_net = build_mlp(config["hidden"], NUM_ACTIONS)
    actor = QValueActor(q_net, in_keys=["observation"], spec=env.action_spec)
    exploration = EGreedyModule(
        env.action_spec,
        eps_init=config["eps_start"],
        eps_end=config["eps_end"],
        annealing_num_steps=int(config["eps_decay"] * total_frames),
    )
    policy = TensorDictSequential(actor, exploration)

    collector = Collector(
        env,
        policy,
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=total_frames,
        init_random_frames=WARMUP_FRAMES,
        auto_register_policy_transforms=False,
    )
    buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(config["buffer_size"]),
        batch_size=config["batch_size"],
    )

    loss_module = DQNLoss(actor, action_space=env.action_spec, delay_value=True, loss_function="smooth_l1")
    loss_module.make_value_estimator(ValueEstimators.TD0, gamma=config["gamma"])
    if config["target"] == "hard":
        target_updater = HardUpdate(loss_module, value_network_update_interval=config["target_update"])
    else:
        target_updater = SoftUpdate(loss_module, tau=config["target_update"])
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=config["lr"])

    logger = CsvLogger(logs_dir / f"{run_name}.csv")
    frames = 0
    last_loss = None
    for data in collector:
        frames += data.numel()
        buffer.extend(data.reshape(-1))
        exploration.step(data.numel())

        if frames >= WARMUP_FRAMES:
            for _ in range(UPDATES_PER_BATCH):
                batch = buffer.sample()
                loss = loss_module(batch)["loss"]
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), 10.0)
                optimizer.step()
                target_updater.step()
            last_loss = loss.item()

        logger.log(frames, finished_episodes(data), loss=last_loss)
        if frames % 10_000 < FRAMES_PER_BATCH:
            print(f"  [{run_name}] frames {frames:7d} | last-20 reward {logger.recent_mean():7.2f} | eps {exploration.eps.item():.2f}")

    collector.shutdown()
    logger.close()
    return q_net, timer.seconds()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="one tiny run to test the pipeline")
    parser.add_argument("--run", type=int, help="only train this run number (1-10)")
    args = parser.parse_args()

    if args.quick:
        jobs = [(1, RUNS[0])]
        frames = QUICK_FRAMES
        logs_dir, models_dir = LOGS_DIR / "quick" / "dqn", MODELS_DIR / "quick" / "dqn"
    else:
        jobs = [(i + 1, cfg) for i, cfg in enumerate(RUNS)]
        if args.run:
            jobs = [jobs[args.run - 1]]
        frames = TOTAL_FRAMES
        logs_dir, models_dir = LOGS_DIR / "dqn", MODELS_DIR / "dqn"

    for run_id, config in jobs:
        run_name = f"run_{run_id:02d}"
        print(f"DQN {run_name}: {config['note']}")
        q_net, seconds = train_dqn(config, run_name, frames, logs_dir, models_dir)
        results = evaluate(q_net)
        save_model(q_net, models_dir, run_name, "dqn", config, results, seconds, frames)
        print(
            f"DQN {run_name} done in {seconds:.0f}s | eval reward {results['mean_reward']:.2f}"
            f" ± {results['std_reward']:.2f} | success {results['success_rate']:.0%}"
        )


if __name__ == "__main__":
    main()
