"""Basic checks for FarmEaseEnv: shapes, seeding, terminal conditions, reward signs."""

import json

import numpy as np

from environment.custom_env import (
    BUYER_POS,
    EAST,
    FUNGAL,
    HEALTHY,
    MAX_STEPS,
    OBS_SIZE,
    SCOUT,
    SELL,
    SOUTH,
    SPRAY,
    UPROOT,
    VIRAL,
    WAIT,
    FarmEaseEnv,
    observation_from_state,
    plot_index,
)


def make_env(seed=0):
    env = FarmEaseEnv()
    obs, info = env.reset(seed=seed)
    return env, obs, info


def test_reset_shapes_and_start_state():
    env, obs, info = make_env()
    assert obs.shape == (OBS_SIZE,) == (136,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert (env.agent_x, env.agent_y) == (0, 0)
    assert env.day == 0
    assert 2 <= env.count_infected() <= 3


def test_step_shapes_and_obs_range():
    env, _, _ = make_env()
    for _ in range(50):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert obs.shape == (OBS_SIZE,)
        assert obs.min() >= 0.0 and obs.max() <= 1.0
        assert isinstance(reward, float)
        if terminated or truncated:
            break


def test_same_seed_same_episode():
    env_a, obs_a, _ = make_env(seed=42)
    env_b, obs_b, _ = make_env(seed=42)
    assert np.array_equal(obs_a, obs_b)
    for _ in range(30):
        a = env_a.step(SCOUT)
        b = env_b.step(SCOUT)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_season_ends_truncated_with_penalty():
    env, _, _ = make_env()
    for step in range(MAX_STEPS):
        _, reward, terminated, truncated, info = env.step(WAIT)
        if terminated or truncated:
            break
    assert step == MAX_STEPS - 1
    assert truncated and not terminated
    assert reward <= -10
    assert not info["success"]


def test_sell_only_on_buyer_after_day_20():
    env, _, _ = make_env()
    # Selling on day 0 at the start plot does nothing
    _, _, terminated, _, _ = env.step(SELL)
    assert not terminated

    # Walk to the buyer plot and wait until day 20
    for _ in range(4):
        env.step(EAST)
        env.step(SOUTH)
    assert (env.agent_x, env.agent_y) == BUYER_POS
    _, _, terminated, _, _ = env.step(SELL)
    assert not terminated  # still too early
    while env.day < 20:
        env.step(WAIT)
    _, reward, terminated, truncated, info = env.step(SELL)
    assert terminated and not truncated
    assert info["success"]
    assert reward > 0


def test_bankrupt_terminates():
    env, _, _ = make_env()
    terminated = False
    for _ in range(80):  # 50,000 RWF / 1,000 per spray
        _, reward, terminated, _, info = env.step(SPRAY)
        if terminated:
            break
    assert terminated
    assert info["end_reason"] == "bankrupt"
    assert reward <= -50


def test_treatment_reward_signs():
    env, _, _ = make_env()
    here = plot_index(0, 0)

    env.status[here] = FUNGAL
    _, r_good_spray, *_ = env.step(SPRAY)
    env.status[here] = HEALTHY
    _, r_bad_spray, *_ = env.step(SPRAY)
    env.status[here] = VIRAL
    _, r_good_uproot, *_ = env.step(UPROOT)
    env.status[here] = HEALTHY
    _, r_bad_uproot, *_ = env.step(UPROOT)
    _, r_scout, *_ = env.step(SCOUT)
    _, r_wait, *_ = env.step(WAIT)  # 6th step: end of day penalty applies too

    assert r_good_spray > 0
    assert r_bad_spray < 0
    assert r_good_uproot > 0
    assert r_bad_uproot < r_bad_spray < 0
    assert r_scout < 0


def test_infected_plots_cost_reward_at_end_of_day():
    env, _, _ = make_env()
    for _ in range(5):
        env.step(WAIT)
    infected = env.count_infected()
    _, reward, *_ = env.step(WAIT)
    assert reward == -0.1 - 0.5 * infected


def test_state_dict_is_json_and_rebuilds_obs():
    env, obs, _ = make_env()
    for _ in range(10):
        obs, *_ = env.step(SCOUT)
    state = env.get_state_dict()
    text = json.dumps(state)  # must not raise
    assert np.array_equal(observation_from_state(json.loads(text)), obs)
    assert len(FarmEaseEnv.action_meanings()) == env.action_space.n == 9


def test_scout_flags_sick_plots_and_mostly_names_the_disease():
    env, _, _ = make_env()
    here = plot_index(0, 0)
    labels = {"fungal": 0, "viral": 0, "healthy": 0}
    for _ in range(500):
        env.status[here] = FUNGAL
        env._scout(here)
        labels[env.get_state_dict()["plots"][here]["known"]] += 1
    assert labels["healthy"] == 0  # a sick plot is never called healthy
    assert 0.7 < labels["fungal"] / 500 < 0.9  # about 80% right disease

    env.status[here] = HEALTHY
    env._scout(here)
    assert env.get_state_dict()["plots"][here]["known"] == "healthy"


def test_move_actions_change_position_and_stop_at_edges():
    env, _, _ = make_env()
    env.step(EAST)
    assert (env.agent_x, env.agent_y) == (1, 0)  # move east: x + 1
    env.step(SOUTH)
    assert (env.agent_x, env.agent_y) == (1, 1)  # move south: y + 1
    for _ in range(10):
        env.step(EAST)
    assert env.agent_x == 4  # clipped at the east edge
