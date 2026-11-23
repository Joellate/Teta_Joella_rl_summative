"""Turn the training logs and saved model JSONs into report figures and tables.

    uv run scripts/make_plots.py

Writes PNGs to assets/plots/ and the hyperparameter tables to assets/results_tables.md.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, just files
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
MODELS = ROOT / "models"
PLOTS = ROOT / "assets" / "plots"
TABLES = ROOT / "assets" / "results_tables.md"

ALGOS = ["dqn", "reinforce", "ppo", "a2c"]
LABELS = {"dqn": "DQN", "reinforce": "REINFORCE", "ppo": "PPO", "a2c": "A2C"}
# One fixed colour per algorithm, used in every chart (colourblind-checked order)
COLORS = {"dqn": "#2a78d6", "reinforce": "#eb6834", "ppo": "#1baf7a", "a2c": "#eda100"}
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SMOOTH = 50  # episodes in the rolling mean
WAIT_AND_SELL = -69.1  # from scripts/baselines.py on the same 20 seeds

# Columns shown in each results table (besides run, note and the eval columns)
TABLE_COLUMNS = {
    "dqn": ["lr", "gamma", "buffer_size", "batch_size", "eps_start", "eps_end", "eps_decay", "target", "target_update", "hidden"],
    "reinforce": ["lr", "gamma", "entropy_coef", "baseline", "episodes_per_update", "hidden"],
    "ppo": ["lr", "gamma", "gae_lambda", "clip_epsilon", "entropy_coef", "frames_per_batch", "epochs", "minibatch_size"],
    "a2c": ["lr", "gamma", "gae_lambda", "entropy_coef", "value_coef", "frames_per_batch"],
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def model_folder(algo):
    return MODELS / ("dqn" if algo == "dqn" else "pg")


def load_runs(algo):
    """All 10 runs of an algorithm: model JSON plus its training log columns."""
    runs = []
    prefix = "" if algo == "dqn" else f"{algo}_"
    for json_path in sorted(model_folder(algo).glob(f"{prefix}run_*.json")):
        info = json.loads(json_path.read_text())
        run_name = json_path.stem.replace(prefix, "")
        info["run"] = run_name
        info["log"] = read_log(LOGS / algo / f"{run_name}.csv")
        runs.append(info)
    return runs


def read_log(path):
    columns = {"frames": [], "episode_reward": [], "episode_length": [], "loss": [], "entropy": [], "value_loss": []}
    with open(path) as f:
        for row in csv.DictReader(f):
            for key in columns:
                columns[key].append(float(row[key]) if row[key] != "" else np.nan)
    return {key: np.array(values) for key, values in columns.items()}


def best_run(runs):
    return max(runs, key=lambda r: r["eval"]["mean_reward"])


def rolling_mean(values, window=SMOOTH):
    """Mean of the last `window` values at each point (shorter at the start)."""
    out = np.empty(len(values))
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1) : i + 1]
        chunk = chunk[~np.isnan(chunk)]
        out[i] = chunk.mean() if len(chunk) else np.nan
    return out


def episodes_to_converge(rewards):
    """First episode where the smoothed reward has made 90% of its total improvement."""
    smooth = rolling_mean(rewards)
    start, end = smooth[SMOOTH - 1] if len(smooth) >= SMOOTH else smooth[0], smooth[-1]
    if end <= start:
        return len(rewards)  # never improved
    target = start + 0.9 * (end - start)
    return int(np.argmax(smooth >= target)) + 1


# ---------------------------------------------------------------------------
# Chart styling
# ---------------------------------------------------------------------------


def new_figure(title, xlabel, ylabel, size=(9, 5)):
    fig, ax = plt.subplots(figsize=size, dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=22, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    return fig, ax


def label_line_end(ax, x, y, text):
    """Direct label at the right end of a line, in text ink (not the line colour)."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / name, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved assets/plots/{name}")


def spread_labels(ys, min_gap):
    """Nudge end-of-line label positions apart so they do not overlap."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        if placed[cur] - placed[prev] < min_gap:
            placed[cur] = placed[prev] + min_gap
    return placed


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_reward_comparison(best):
    fig, ax = new_figure(
        "Episode reward during training (best run per algorithm)",
        "environment frames",
        f"episode reward ({SMOOTH}-episode rolling mean)",
    )
    ends = []
    for algo, run in best.items():
        log = run["log"]
        smooth = rolling_mean(log["episode_reward"])
        ax.plot(log["frames"], smooth, color=COLORS[algo], linewidth=2, label=f"{LABELS[algo]} ({run['run']})")
        ends.append((algo, log["frames"][-1], smooth[-1]))
    span = np.diff(ax.get_ylim())[0]
    label_y = spread_labels([e[2] for e in ends], span * 0.05)
    for (algo, x, _), y in zip(ends, label_y):
        label_line_end(ax, x, y, LABELS[algo])
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT)
    ax.margins(x=0.12)
    save(fig, "reward_comparison.png")


def plot_dqn_loss(runs, best):
    fig, ax = new_figure("DQN training loss (Huber TD error)", "environment frames", "loss (rolling mean)")
    for run in runs:
        if run is best:
            continue
        log = run["log"]
        ax.plot(log["frames"], rolling_mean(log["loss"]), color=GRID, linewidth=1)
    log = best["log"]
    ax.plot(log["frames"], rolling_mean(log["loss"]), color=COLORS["dqn"], linewidth=2)
    label_line_end(ax, log["frames"][-1], rolling_mean(log["loss"])[-1], f"best ({best['run']})")
    ax.text(0.99, 0.97, "grey: the other 9 DQN runs", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=9)
    ax.margins(x=0.12)
    save(fig, "dqn_loss.png")


def plot_entropy(best):
    fig, ax = new_figure("Policy entropy (best run per policy-gradient method)", "environment frames", "entropy (nats)")
    ax.axhline(np.log(9), color=MUTED, linestyle="--", linewidth=1)
    ax.text(0, np.log(9), "  uniform over 9 actions", va="bottom", color=MUTED, fontsize=9)
    ends = []
    for algo in ["reinforce", "ppo", "a2c"]:
        log = best[algo]["log"]
        smooth = rolling_mean(log["entropy"])
        ax.plot(log["frames"], smooth, color=COLORS[algo], linewidth=2, label=f"{LABELS[algo]} ({best[algo]['run']})")
        ends.append((algo, log["frames"][-1], smooth[-1]))
    label_y = spread_labels([e[2] for e in ends], np.diff(ax.get_ylim())[0] * 0.05)
    for (algo, x, _), y in zip(ends, label_y):
        label_line_end(ax, x, y, LABELS[algo])
    ax.legend(frameon=False, loc="lower left", labelcolor=TEXT)
    ax.margins(x=0.12)
    save(fig, "pg_entropy.png")


def bar_chart(values, errors, title, ylabel, name, value_text, note=None, reference=None):
    fig, ax = new_figure(title, "", ylabel, size=(8, 5))
    x = np.arange(len(ALGOS))
    bars = ax.bar(
        x,
        values,
        width=0.6,
        color=[COLORS[a] for a in ALGOS],
        yerr=errors,
        capsize=4,
        error_kw={"ecolor": MUTED, "elinewidth": 1},
        edgecolor=SURFACE,
        linewidth=2,
    )
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, [LABELS[a] for a in ALGOS], color=TEXT)
    for bar, text in zip(bars, value_text):
        height = bar.get_height()
        offset = 6 if height >= 0 else -6
        ax.annotate(
            text,
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(14, offset),
            textcoords="offset points",
            ha="left",
            va="bottom" if height >= 0 else "top",
            fontsize=9,
            color=TEXT,
        )
    if reference:
        value, label = reference
        ax.axhline(value, color=MUTED, linestyle="--", linewidth=1, label=label)
        ax.legend(frameon=False, loc="lower right", labelcolor=TEXT, fontsize=9)
    if note:
        # Under the title, where it cannot collide with bars
        ax.text(0.0, 1.0, note, transform=ax.transAxes, ha="left", va="bottom", color=MUTED, fontsize=9)
    save(fig, name)


def plot_convergence(best):
    episodes = [episodes_to_converge(best[a]["log"]["episode_reward"]) for a in ALGOS]
    bar_chart(
        episodes,
        None,
        "Episodes to converge (best run per algorithm)",
        "training episodes",
        "episodes_to_converge.png",
        [f"{e:,}" for e in episodes],
        note=f"episode where the {SMOOTH}-episode mean reached 90% of its final improvement",
    )


def plot_generalization(best):
    means = [best[a]["eval"]["mean_reward"] for a in ALGOS]
    stds = [best[a]["eval"]["std_reward"] for a in ALGOS]
    texts = [f"{m:.1f} ± {s:.1f}\n{best[a]['eval']['success_rate']:.0%} sold" for a, m, s in zip(ALGOS, means, stds)]
    bar_chart(
        means,
        stds,
        "Generalization: 20 unseen field layouts",
        "mean episode reward (± std)",
        "generalization.png",
        texts,
        note="seeds 10000-10019, never used in training · DQN greedy, policy-gradient methods sample their policy",
        reference=(WAIT_AND_SELL, f"wait-and-sell baseline ({WAIT_AND_SELL})"),
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def format_value(value):
    if isinstance(value, float) and value < 0.01:
        return f"{value:g}"
    if isinstance(value, list):
        return "x".join(str(v) for v in value)
    return str(value)


def write_tables(all_runs, best):
    lines = ["# Hyperparameter results", ""]
    lines.append(
        "Each run trained for 307,200 frames on the same seed. "
        "Evaluation uses 20 unseen seeds (10000-10019) and the plain (unshaped) reward. "
        "DQN acts greedily; REINFORCE, PPO and A2C sample from their policy (the greedy "
        "argmax score is shown for comparison). "
        "Success = harvest sold before day 30. **Bold** = best run."
    )
    for algo in ALGOS:
        cols = TABLE_COLUMNS[algo]
        lines += ["", f"## {LABELS[algo]}", ""]
        extra = ["Mean eval reward", "Success rate"]
        if algo != "dqn":
            extra.append("Greedy reward")
        lines.append("| Run | Change | " + " | ".join(cols + extra) + " |")
        lines.append("|---" * (len(cols) + 2 + len(extra)) + "|")
        for run in all_runs[algo]:
            hp = run["hyperparameters"]
            ev = run["eval"]
            cells = [run["run"].replace("run_", ""), hp["note"]] + [format_value(hp[c]) for c in cols]
            cells += [f"{ev['mean_reward']:.2f} ± {ev['std_reward']:.2f}", f"{ev['success_rate']:.0%}"]
            if algo != "dqn":
                cells.append(f"{ev['greedy']['mean_reward']:.2f}")
            if run is best[algo]:
                cells = [f"**{c}**" for c in cells]
            lines.append("| " + " | ".join(cells) + " |")
    TABLES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {TABLES.relative_to(ROOT)}")


def main():
    all_runs = {algo: load_runs(algo) for algo in ALGOS}
    missing = [algo for algo, runs in all_runs.items() if not runs]
    if missing:
        raise SystemExit(f"No finished runs for: {', '.join(missing)}. Train first.")
    best = {algo: best_run(runs) for algo, runs in all_runs.items()}
    for algo in ALGOS:
        ev = best[algo]["eval"]
        print(f"best {LABELS[algo]:9s}: {best[algo]['run']} eval {ev['mean_reward']:.2f} success {ev['success_rate']:.0%}")

    plot_reward_comparison(best)
    plot_dqn_loss(all_runs["dqn"], best["dqn"])
    plot_entropy(best)
    plot_convergence(best)
    plot_generalization(best)
    write_tables(all_runs, best)


if __name__ == "__main__":
    main()
