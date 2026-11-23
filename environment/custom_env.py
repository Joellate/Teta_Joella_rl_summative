"""FarmEase field environment.

The agent plays a smallholder farmer (guided by the FarmEase advisor) over one
30-day season on a 5x5 field. Plots can catch fungal/pest or viral disease that
spreads to neighbours. The farmer has to scout (photo diagnosis), treat the right
way, and finally sell the healthy harvest at the buyer plot from day 20.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRID_SIZE = 5
NUM_PLOTS = GRID_SIZE * GRID_SIZE
BUYER_POS = (GRID_SIZE - 1, GRID_SIZE - 1)  # bottom-right corner (x, y)

SEASON_DAYS = 30
ACTIONS_PER_DAY = 6
MAX_STEPS = SEASON_DAYS * ACTIONS_PER_DAY  # 180
SELL_FROM_DAY = 20
KNOWLEDGE_EXPIRY_DAYS = 3  # a photo diagnosis is trusted for 3 days
SCOUT_ACCURACY = 0.8  # disease-type accuracy target of the FarmEase image model

START_BUDGET = 50_000  # RWF
SPRAY_COST = 1_000  # RWF per plot (pesticide for one small plot)
REPLANT_COST = 2_000  # RWF per plot (seedlings + labour)

# Temperature in degrees C and buyer price in RWF/kg, both drift daily.
TEMP_MIN, TEMP_MAX = 15.0, 35.0
PRICE_MIN, PRICE_MAX = 250.0, 550.0
PRICE_START = 400.0
SELL_SCALE = 320.0  # 24 healthy plots at 400 RWF/kg is about +30 reward

CROPS = ["maize", "potato", "bean", "cassava"]

# Hidden (true) status of a plot
HEALTHY, FUNGAL, VIRAL, TREATED = 0, 1, 2, 3
STATUS_NAMES = ["healthy", "fungal", "viral", "treated"]

# What the farmer knows about a plot (this is what the agent observes)
K_UNKNOWN, K_HEALTHY, K_FUNGAL, K_VIRAL, K_TREATED = 0, 1, 2, 3, 4
KNOWLEDGE_NAMES = ["unknown", "healthy", "fungal", "viral", "treated"]
NUM_KNOWLEDGE = len(KNOWLEDGE_NAMES)

# Actions
NORTH, SOUTH, WEST, EAST, SCOUT, SPRAY, UPROOT, WAIT, SELL = range(9)
ACTION_NAMES = [
    "move north",
    "move south",
    "move west",
    "move east",
    "scout (photo diagnosis)",
    "spray plot",
    "uproot and replant",
    "wait / rest",
    "harvest and sell",
]

# Rewards
STEP_PENALTY = -0.1
SCOUT_PENALTY = -0.2
GOOD_TREATMENT = 2.0
WRONG_SPRAY = -2.0
UPROOT_HEALTHY = -3.0
UPROOT_FUNGAL = -1.0  # removes the disease but was the wrong (expensive) treatment
INFECTED_PER_DAY = -0.5
SEASON_OVER_PENALTY = -10.0  # reached day 30 without selling
# Going bankrupt loses the farm. It must cost more than finishing a bad season,
# otherwise an agent learns to spend itself bankrupt on day 1 to skip the
# daily disease penalties (that is what happened with -10).
BANKRUPT_PENALTY = -50.0

# 6 scalars + what the farmer knows about the plot they stand on (5)
# + what they know about every plot (25 x 5) = 136
OBS_SIZE = 6 + NUM_KNOWLEDGE + NUM_PLOTS * NUM_KNOWLEDGE


def plot_index(x, y):
    return y * GRID_SIZE + x


def spread_probability(temperature):
    """Daily chance an infected plot infects one neighbour. Hotter = more spread."""
    p = 0.01 + 0.004 * (temperature - TEMP_MIN)
    return float(np.clip(p, 0.01, 0.20))


def observation_from_state(state):
    """Build the 136-value observation from a state dict (see get_state_dict).

    Kept as a plain function so the mobile app backend can turn its saved JSON
    state into model input without creating an environment.
    """
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    obs[0] = state["agent"]["x"] / (GRID_SIZE - 1)
    obs[1] = state["agent"]["y"] / (GRID_SIZE - 1)
    obs[2] = state["day"] / SEASON_DAYS
    obs[3] = np.clip(state["budget"] / START_BUDGET, 0.0, 1.0)
    obs[4] = (state["temperature"] - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)
    obs[5] = (state["price"] - PRICE_MIN) / (PRICE_MAX - PRICE_MIN)

    # The plot under the farmer's feet gets its own copy: it is what the app
    # screen shows after a photo, and it saves the network from having to work
    # out which of the 25 blocks matches its (x, y).
    here = plot_index(state["agent"]["x"], state["agent"]["y"])
    obs[6 + KNOWLEDGE_NAMES.index(state["plots"][here]["known"])] = 1.0

    start = 6 + NUM_KNOWLEDGE
    for i, plot in enumerate(state["plots"]):
        known = KNOWLEDGE_NAMES.index(plot["known"])
        obs[start + i * NUM_KNOWLEDGE + known] = 1.0
    return obs


class FarmEaseEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, render_mode=None, shaped_reward=False):
        super().__init__()
        self.render_mode = render_mode
        # Training-only option, see _shaping_potential(). Evaluation always
        # uses the plain reward.
        self.shaped_reward = shaped_reward
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self._viewer = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # seeds self.np_random
        rng = self.np_random

        self.agent_x, self.agent_y = 0, 0
        self.step_count = 0
        self.day = 0
        self.budget = float(START_BUDGET)
        self.temperature = float(24.0 + rng.uniform(-4.0, 4.0))
        self.price = PRICE_START
        self.cumulative_reward = 0.0
        self.last_action = None
        self.last_reward = 0.0
        self.end_reason = None

        self.crops = [CROPS[i] for i in rng.integers(0, len(CROPS), size=NUM_PLOTS)]
        self.status = np.full(NUM_PLOTS, HEALTHY, dtype=np.int64)
        self.known = np.full(NUM_PLOTS, K_UNKNOWN, dtype=np.int64)
        self.scouted_day = np.full(NUM_PLOTS, -1, dtype=np.int64)

        buyer = plot_index(*BUYER_POS)
        self.crops[buyer] = "market"

        # 2-3 random starting infections, never on the buyer plot or start plot
        candidates = [i for i in range(NUM_PLOTS) if i not in (buyer, 0)]
        num_infected = int(rng.integers(2, 4))
        for i in rng.choice(candidates, size=num_infected, replace=False):
            self.status[i] = FUNGAL if rng.random() < 0.5 else VIRAL

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action):
        action = int(action)
        potential_before = self._shaping_potential()
        reward = STEP_PENALTY
        terminated = False
        truncated = False
        here = plot_index(self.agent_x, self.agent_y)
        on_buyer = (self.agent_x, self.agent_y) == BUYER_POS

        if action == NORTH:
            self.agent_y = max(0, self.agent_y - 1)
        elif action == SOUTH:
            self.agent_y = min(GRID_SIZE - 1, self.agent_y + 1)
        elif action == WEST:
            self.agent_x = max(0, self.agent_x - 1)
        elif action == EAST:
            self.agent_x = min(GRID_SIZE - 1, self.agent_x + 1)
        elif action == SCOUT:
            reward += SCOUT_PENALTY
            if not on_buyer:
                self._scout(here)
        elif action == SPRAY and not on_buyer:
            reward += self._spray(here)
        elif action == UPROOT and not on_buyer:
            reward += self._uproot(here)
        elif action == SELL and on_buyer and self.day >= SELL_FROM_DAY:
            reward += self._sell()
            terminated = True
            self.end_reason = "sold"
        # WAIT, or an action that does nothing here, only costs the step penalty

        if self.budget < 0 and not terminated:
            reward += BANKRUPT_PENALTY
            terminated = True
            self.end_reason = "bankrupt"

        self.step_count += 1
        if not terminated and self.step_count % ACTIONS_PER_DAY == 0:
            reward += self._end_of_day()
            if self.day >= SEASON_DAYS:
                reward += SEASON_OVER_PENALTY
                truncated = True
                self.end_reason = "season over without selling"

        self.last_action = action
        self.last_reward = float(reward)
        self.cumulative_reward += float(reward)  # always the plain reward
        info = self._get_info()
        info["plain_return"] = np.float32(self.cumulative_reward)  # logged in training when shaping is on

        if self.shaped_reward:
            potential_after = 0.0 if (terminated or truncated) else self._shaping_potential()
            reward += potential_after - potential_before

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        if self._viewer is None:
            # Imported here so training never needs the viewer.
            # The viewer writes this first state before it opens the browser.
            from environment.rendering import FarmViewer

            self._viewer = FarmViewer(self.get_state_dict())
        else:
            self._viewer.update(self.get_state_dict())

    def set_viewer_info(self, **fields):
        """Extra HUD fields for the 3D viewer, e.g. episode="Episode 2/3"."""
        if self._viewer is not None:
            self._viewer.set_info(**fields)

    def wait_for_viewer(self):
        """Block until the 3D page is open (only used with render_mode="human")."""
        if self._viewer is not None:
            self._viewer.wait_for_page()

    def keep_viewer_open(self):
        """After the last step: keep the 3D page live until Ctrl+C."""
        if self._viewer is not None:
            self._viewer.keep_open()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _scout(self, i):
        """Photo diagnosis of plot i.

        Sick vs healthy is always read correctly, but 20% of the time the model
        names the wrong disease (fungal <-> viral), so a treatment can still be
        the wrong one.
        """
        status = self.status[i]
        if status == FUNGAL and self.np_random.random() >= SCOUT_ACCURACY:
            self.known[i] = K_VIRAL
        elif status == VIRAL and self.np_random.random() >= SCOUT_ACCURACY:
            self.known[i] = K_FUNGAL
        else:
            self.known[i] = status + 1  # hidden status -> knowledge code
        self.scouted_day[i] = self.day

    def _spray(self, i):
        self.budget -= SPRAY_COST
        self._mark_known(i, K_TREATED)
        if self.status[i] == FUNGAL:
            self.status[i] = TREATED
            return GOOD_TREATMENT
        # Spraying a healthy, treated or viral plot wastes money and exposes the farmer
        return WRONG_SPRAY

    def _uproot(self, i):
        self.budget -= REPLANT_COST
        self._mark_known(i, K_TREATED)
        old = self.status[i]
        self.status[i] = TREATED  # fresh clean seedlings
        if old == VIRAL:
            return GOOD_TREATMENT
        if old == FUNGAL:
            return UPROOT_FUNGAL
        return UPROOT_HEALTHY

    def _sell(self):
        healthy = self.count_healthy()
        self.budget += healthy * self.price * 10  # ~10 kg sold per healthy plot
        return healthy * self.price / SELL_SCALE

    def _mark_known(self, i, knowledge):
        self.known[i] = knowledge
        self.scouted_day[i] = self.day

    # ------------------------------------------------------------------
    # Daily dynamics
    # ------------------------------------------------------------------

    def _end_of_day(self):
        infected = self.count_infected()
        reward = INFECTED_PER_DAY * infected
        self._spread_disease()

        # Weather and market drift a little each day
        rng = self.np_random
        self.temperature = float(np.clip(self.temperature + rng.normal(0, 1.0), TEMP_MIN, TEMP_MAX))
        self.price = float(np.clip(self.price + rng.normal(0, 15.0), PRICE_MIN, PRICE_MAX))
        self.day += 1

        # Old photo diagnoses go stale and the farmer has to look again.
        # A "treated" label never expires: the farmer remembers what they treated.
        stale = (self.scouted_day >= 0) & (self.day - self.scouted_day >= KNOWLEDGE_EXPIRY_DAYS)
        stale &= self.known != K_TREATED
        self.known[stale] = K_UNKNOWN
        self.scouted_day[stale] = -1
        return reward

    def _spread_disease(self):
        p = spread_probability(self.temperature)
        buyer = plot_index(*BUYER_POS)
        new_status = self.status.copy()
        for i in range(NUM_PLOTS):
            if self.status[i] not in (FUNGAL, VIRAL):
                continue
            x, y = i % GRID_SIZE, i // GRID_SIZE
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                    continue
                j = plot_index(nx, ny)
                # Only healthy crop plots can catch it; treated plots are protected
                if j != buyer and new_status[j] == HEALTHY and self.np_random.random() < p:
                    new_status[j] = self.status[i]
        self.status = new_status

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _shaping_potential(self):
        """Yield loss still to come if nothing changes: -0.5 x infected x days left.

        Potential-based shaping (Ng et al., 1999) adds phi(next) - phi(now) to
        each reward. A treatment then pays off immediately instead of slowly
        over the rest of the season, and the daily penalty is cancelled. Over a
        whole episode the extra rewards add up to the constant -phi(start), so
        the best policy for the plain reward does not change.
        """
        return INFECTED_PER_DAY * self.count_infected() * (SEASON_DAYS - self.day)

    def count_infected(self):
        return int(np.sum((self.status == FUNGAL) | (self.status == VIRAL)))

    def count_healthy(self):
        """Crop plots that can be sold (healthy or successfully treated)."""
        buyer = plot_index(*BUYER_POS)
        sellable = (self.status == HEALTHY) | (self.status == TREATED)
        sellable[buyer] = False
        return int(np.sum(sellable))

    @staticmethod
    def action_meanings():
        return list(ACTION_NAMES)

    def get_state_dict(self):
        """Full state as plain JSON-friendly types (what the mobile app would store)."""
        plots = []
        for i in range(NUM_PLOTS):
            plots.append(
                {
                    "x": i % GRID_SIZE,
                    "y": i // GRID_SIZE,
                    "crop": self.crops[i],
                    "status": STATUS_NAMES[self.status[i]],
                    "known": KNOWLEDGE_NAMES[self.known[i]],
                    "scouted_day": int(self.scouted_day[i]),
                }
            )
        return {
            "grid_size": GRID_SIZE,
            "agent": {"x": int(self.agent_x), "y": int(self.agent_y)},
            "buyer": {"x": BUYER_POS[0], "y": BUYER_POS[1]},
            "step": int(self.step_count),
            "day": int(self.day),
            "season_days": SEASON_DAYS,
            "sell_from_day": SELL_FROM_DAY,
            "budget": float(self.budget),
            "temperature": float(self.temperature),
            "price": float(self.price),
            "plots": plots,
            "infected": self.count_infected(),
            "healthy": self.count_healthy(),
            "last_action": None if self.last_action is None else ACTION_NAMES[self.last_action],
            "last_reward": float(self.last_reward),
            "cumulative_reward": float(self.cumulative_reward),
            "end_reason": self.end_reason,
            "done": self.end_reason is not None,
        }

    def _get_obs(self):
        return observation_from_state(self.get_state_dict())

    def _get_info(self):
        return {
            "day": self.day,
            "budget": self.budget,
            "infected": self.count_infected(),
            "healthy": self.count_healthy(),
            "end_reason": self.end_reason,
            "success": self.end_reason == "sold",
        }
