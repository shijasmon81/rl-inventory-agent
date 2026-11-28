"""Compare the trained agent with baselines on unseen seeds; write results/ and plots.

Usage:
    python scripts/evaluate.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from rl_inventory import InventoryConfig
from rl_inventory.evaluate import evaluate, run_episode
from rl_inventory.policies import NaivePolicy, PPOPolicy, tune_ss

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TUNE_SEEDS = range(0, 20)          # used only to tune the (s, S) baseline
TEST_SEEDS = range(1000, 1050)     # never seen in training or tuning


def main():
    RESULTS.mkdir(exist_ok=True)
    cfg = InventoryConfig()

    ss, _ = tune_ss(cfg, TUNE_SEEDS)
    ppo = PPOPolicy(PPO.load(ROOT / "models" / "best_model"))
    policies = [NaivePolicy(), ss, ppo]

    table = {}
    for p in policies:
        table[p.name] = evaluate(p, cfg, TEST_SEEDS)
        m = table[p.name]
        print(f"{p.name:34s} profit {m['profit']['mean']:9.0f} ± {m['profit']['std']:5.0f}   "
              f"fill {m['fill_rate']['mean']:.3f}   avg inv {m['avg_inventory']['mean']:5.1f}   "
              f"orders {m['orders']['mean']:5.1f}   guard {m['guard_interventions']['mean']:5.1f}")

    table["_meta"] = {"ss_params": {"s": ss.s, "S": ss.S}, "test_seeds": len(TEST_SEEDS),
                      "horizon_days": cfg.horizon}
    (RESULTS / "metrics.json").write_text(json.dumps(table, indent=2))

    # --- Bar chart: profit and fill rate ---
    names = [p.name.split(" (")[0] if p.name.startswith("Naive") else p.name for p in policies]
    profit = [table[p.name]["profit"]["mean"] for p in policies]
    profit_sd = [table[p.name]["profit"]["std"] for p in policies]
    fill = [table[p.name]["fill_rate"]["mean"] * 100 for p in policies]
    colors = ["#94a3b8", "#60a5fa", "#a78bfa"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(names, profit, yerr=profit_sd, color=colors, capsize=4)
    axes[0].set_title(f"Profit per {cfg.horizon}-day run (mean ± sd, {len(TEST_SEEDS)} test runs)")
    axes[1].bar(names, fill, color=colors)
    axes[1].set_ylim(min(fill) - 3, 100)
    axes[1].set_title("Fill rate (% of demand served)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=150)

    # --- Trajectory around promotions: agent vs (s, S) ---
    seed = TEST_SEEDS[0]
    traces = {p.name: run_episode(p, cfg, seed, record=True)["trace"] for p in (ss, ppo)}
    days = range(60)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for (name, trace), color in zip(traces.items(), colors[1:]):
        ax.plot(days, [trace[d]["on_hand"] for d in days], label=f"{name}: stock on hand", color=color)
    demand = [traces[ppo.name][d]["demand"] for d in days]
    ax.plot(days, demand, label="Customer demand", color="#334155", lw=1, ls="--")
    for d in days:
        if traces[ppo.name][d]["promo"]:
            ax.axvspan(d - 0.5, d + 0.5, color="#f59e0b", alpha=0.2, lw=0)
    ax.set_xlabel("Day   (orange = scheduled promotion)")
    ax.set_ylabel("Units")
    ax.set_title("First 60 days of a test run")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "trajectory.png", dpi=150)
    print("Wrote results/metrics.json, results/comparison.png, results/trajectory.png")


if __name__ == "__main__":
    main()
