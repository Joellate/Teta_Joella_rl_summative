# FarmEase RL: a season advisor for smallholder farmers

FarmEase is my capstone app for smallholder farmers in Bugesera and Musanze, Rwanda.
Farmers often spot crop disease too late, treat it the wrong way, and lose part of the harvest before they sell.
This project trains the app's "advisor" with reinforcement learning: an agent that plays the farmer for one season and learns when to scout, treat and sell.

![3D field viewer](assets/viewer_screenshot.png)

## How to run it

You only need [uv](https://docs.astral.sh/uv/). Python 3.11 is pinned and uv installs it for you.

```bash
git clone https://github.com/Joellate/Teta_Joella_rl_summative.git
cd Teta_Joella_rl_summative
uv sync
uv run main.py
```

`uv run main.py` loads the best trained model (PPO run 09), opens the 3D viewer in your browser and plays 3 seasons. The terminal prints every step. Press **Ctrl+C** to stop.

| What | Command |
|---|---|
| Best model overall, in the 3D viewer | `uv run main.py` |
| Best model of one algorithm | `uv run main.py --algo dqn` (or `reinforce`, `ppo`, `a2c`) |
| 20 unseen seasons, no viewer, summary only | `uv run main.py --eval` |
| Terminal only, no viewer | `uv run main.py --no-render` |
| Check the viewer without a model | `uv run main.py --test-walk` |
| Random agent in the viewer | `uv run scripts/random_demo.py` |
| Tests | `uv run pytest` |
| Quick check of the training code (about a minute) | `uv run training/dqn_training.py --quick` and `uv run training/pg_training.py --quick` |
| Train all 10 DQN runs | `uv run training/dqn_training.py` |
| Train all 30 policy-gradient runs | `uv run training/pg_training.py --algo all` |
| Train one run | `uv run training/pg_training.py --algo ppo --run 9` |
| Make the plots | `uv run scripts/make_plots.py` |
| Behaviour numbers for the best agents | `uv run scripts/behaviour_stats.py` |
| Scripted reference policies | `uv run scripts/baselines.py` |

Other options: `--episodes` (default 3), `--delay` seconds between steps (default 0.4) and `--seed` (default 10000). In the viewer, drag to rotate, press **R** to auto-rotate and **T** to colour the tiles by the true (hidden) status.

The viewer is a small local web server, so open the link that `main.py` prints. Opening `assets/viewer.html` as a file won't work. The page needs internet access once to load Three.js from a CDN.

## The environment

The code is in `environment/custom_env.py` (`FarmEaseEnv`, a Gymnasium env).

**Agent.** The agent is the farmer, walking a 5x5 field. Each plot grows maize, potato, bean or cassava, and the bottom-right plot is the cooperative where the harvest is sold. Every plot is secretly healthy, fungal/pest (late blight, fall armyworm), viral (mosaic, streak) or treated. The farmer only knows what it has scouted, and a diagnosis goes stale after 3 days.

A season is 30 days with 6 actions per day, so at most 180 steps. Every evening each sick plot can infect its healthy neighbours. The chance is `0.01 + 0.004 x (temperature - 15)`, about 5% at 24 °C and 9% at 35 °C. Temperature and the buyer price drift a little every day.

### Actions (`Discrete(9)`)

| # | Action | What it does |
|---|---|---|
| 0 | move north | go up one plot (stays put at the edge) |
| 1 | move south | go down one plot |
| 2 | move west | go left one plot |
| 3 | move east | go right one plot |
| 4 | scout | photo diagnosis of the current plot. Sick plots always show as sick, but the disease type is right only 80% of the time |
| 5 | spray | cures fungal/pest, costs 1,000 RWF |
| 6 | uproot and replant | cures any disease, costs 2,000 RWF |
| 7 | wait | nothing happens |
| 8 | harvest and sell | only works on the cooperative plot from day 20, ends the season |

### Observations (136 floats, all scaled to 0-1)

The agent never sees the hidden status, only what the farmer knows.

| Index | Meaning | Source in the real app | Encoding | Range |
|---|---|---|---|---|
| 0, 1 | farmer x, y | phone GPS matched to the plot map | value / 4 | 0-4 |
| 2 | day of the season | phone clock vs. planting date | day / 30 | 0-30 |
| 3 | budget | mobile-money wallet (or manual entry) | RWF / 50,000 | 0-50,000 RWF |
| 4 | temperature | sector weather feed (e.g. Meteo Rwanda) | (T - 15) / 20 | 15-35 °C |
| 5 | buyer price | FarmEase marketplace / cooperative price list | (P - 250) / 300 | 250-550 RWF/kg |
| 6-10 | what the farmer knows about the current plot | phone photo + FarmEase image model | one-hot: unknown, healthy, fungal, viral, treated | 0 or 1 |
| 11-135 | what the farmer knows about all 25 plots | diagnoses stored per plot in the app | 25 x the same one-hot | 0 or 1 |

Position changes on every move, day, temperature and price change daily, budget changes after each purchase, and plot knowledge changes when the farmer scouts or treats a plot.

### Rewards

| Event | Reward |
|---|---|
| every step (time and labour) | -0.1 |
| scout | -0.2 |
| spray a fungal/pest plot | +2 |
| spray a healthy, treated or viral plot | -2 |
| uproot a viral plot | +2 |
| uproot a fungal plot | -1 (cures it, but it's the wrong, more expensive treatment) |
| uproot a healthy or treated plot | -3 |
| end of each day | -0.5 for every sick plot |
| sell | healthy plots x price / 320 (about +10 to +30) |
| budget below zero | -50 and the season ends |
| day 30 without selling | -10 and the season ends |

Selling on day 20 takes at least 120 steps, so the time cost alone is about -12. That's why every agent's total is negative, and why I mainly judge agents by whether they sell and on which day.

During training only, I add potential-based reward shaping (`phi = -0.5 x sick plots x days left`, Ng, Harada & Russell 1999). Without it, no algorithm learned to treat plots. It doesn't change which policy is best, and all evaluation, logs and plots use the plain reward above.

### Start and end

- **Start:** farmer at the top-left, day 0, 2-3 random sick plots, random crops, temperature 24 ± 4 °C, price 400 RWF/kg, budget 50,000 RWF, every plot "unknown". `reset(seed=...)` seeds everything.
- **End:** the harvest is sold (success), the budget drops below zero, or day 30 arrives without a sale.

## Training

All four algorithms use TorchRL and the same env, training seed (0) and frame budget (307,200 frames each).

- `training/dqn_training.py`: DQN with `DQNLoss`, a replay buffer, epsilon-greedy exploration, and hard or soft target updates.
- `training/pg_training.py`: REINFORCE (`ReinforceLoss`), PPO (`ClipPPOLoss` + GAE) and A2C (`A2CLoss` + GAE).
- `training/common.py`: shared helpers (`GymWrapper` env, network builder, CSV logger, evaluation, saving).

Each algorithm has **10 runs**, listed as dicts at the top of its training file. Run 01 is the baseline and each other run changes one or two settings. One run takes about 2-3 s per 1,000 frames, which is how I picked the budget. All 40 runs took about 2-2.5 hours with 7 running at once.

After training, every model plays **20 unseen seeds (10000-10019)**. DQN acts greedily. The policy-gradient agents sample from their policy.

Outputs:
- `logs/<algo>/run_XX.csv`: one row per episode (frames, reward, length, loss, entropy, value loss)
- `models/dqn/run_XX.pt` and `models/pg/<algo>_run_XX.pt`, each with a `.json` holding its settings and test scores

## Results

Best run per algorithm on the 20 unseen seeds:

| Algorithm | Best run | What changed from the baseline | Mean reward | Sold before day 30 | Mean selling day | Healthy plots at the end (of 24) |
|---|---|---|---|---|---|---|
| **PPO** | run 09 | 10 epochs per batch (instead of 4) | **-32.5 ± 26.8** | 100% | 20.2 | 18.8 |
| A2C | run 07 | entropy bonus 0.05 | -60.7 ± 30.5 | 100% | 21.1 | 17.0 |
| REINFORCE | run 01 | baseline (with value baseline) | -60.9 ± 31.6 | 100% | 20.2 | 14.6 |
| DQN | run 02 | learning rate 3e-4 (instead of 1e-3) | -99.3 ± 51.0 | 65% | 21.3 | 12.8 |

Scripted policies on the same seeds, for scale: random actions -203.0 ± 27.6 (never sells), "wait until day 19, then sell" -69.1 ± 29.3, scouting every plot then treating by label +1.8 ± 10.0, and an oracle that can see the hidden status +24.9 ± 4.5.

What I found:
- PPO is the only method that clearly learned to manage disease. It sells as soon as selling opens and keeps the most plots healthy.
- A2C and REINFORCE mostly learned *when* to sell, so they end up just above the wait-and-sell policy.
- DQN learned the least in this budget, and only 2 of its 10 runs ever sold.
- A2C is fragile: 6 of its 10 runs collapsed to never selling.
- Sampling matters. If PPO always takes its top action instead of sampling, it drops to -62.2 and sells only 55% of the time.

![Reward per algorithm](assets/plots/reward_subplots.png)
![DQN loss and policy entropy](assets/plots/training_stability.png)
![Episodes to converge](assets/plots/convergence_subplots.png)
![Generalization on unseen seeds](assets/plots/generalization.png)

## How the app would use the model

1. The app keeps the field as plain JSON: plot map, diagnoses, wallet, weather and prices. `env.get_state_dict()` produces the same format.
2. `observation_from_state(state)` turns that JSON into the 136-number input.
3. `recommend(state, net)` in `main.py` returns an action name, such as `"scout (photo diagnosis)"` or `"harvest and sell"`.
4. The app shows it as advice ("Scout plot B3", "Sell at the cooperative today"), and the farmer decides.

`scripts/behaviour_stats.py` plays all 20 test seasons through this exact path and checks that the scores match the saved evaluation, so the app path and the trained model agree.

## Folder structure

```
Teta_Joella_rl_summative/
├── main.py, play.py        run the best agent (play.py just calls main.py)
├── environment/            FarmEaseEnv and the bridge to the 3D viewer
├── training/               dqn_training.py, pg_training.py, common.py
├── models/dqn, models/pg   40 trained models + JSON info
├── logs/                   one training CSV per run
├── assets/                 viewer.html, screenshot, plots/
├── scripts/                demo, plots, reference policies, behaviour stats
├── tests/                  environment and viewer tests
├── report/                 report (PDF and Word)
├── pyproject.toml, uv.lock
└── README.md
```
