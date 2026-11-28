"""Run policies through the environment and collect business metrics."""
from __future__ import annotations

import numpy as np

from .env import InventoryConfig, InventoryEnv


def run_episode(policy, config: InventoryConfig, seed: int, record: bool = False) -> dict:
    env = InventoryEnv(config)
    obs, _ = env.reset(seed=seed)
    totals = dict(profit=0.0, demand=0, sales=0, lost=0, orders=0, interventions=0, inventory=0.0)
    trace = []
    done = False
    while not done:
        action = policy.act(env, obs)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        totals["profit"] += info["profit"]
        totals["demand"] += info["demand"]
        totals["sales"] += info["sales"]
        totals["lost"] += info["lost"]
        totals["orders"] += int(info["ordered"] > 0)
        totals["interventions"] += int(bool(info["guard_reasons"]))
        totals["inventory"] += info["on_hand"]
        if record:
            trace.append(info)

    result = {
        "profit": totals["profit"],
        "fill_rate": totals["sales"] / max(1, totals["demand"]),
        "lost_sales": totals["lost"],
        "avg_inventory": totals["inventory"] / config.horizon,
        "orders": totals["orders"],
        "guard_interventions": totals["interventions"],
    }
    if record:
        result["trace"] = trace
    return result


def evaluate(policy, config: InventoryConfig, seeds) -> dict:
    """Mean and std of each metric across seeds."""
    runs = [run_episode(policy, config, s) for s in seeds]
    out = {}
    for key in runs[0]:
        values = np.array([r[key] for r in runs], dtype=float)
        out[key] = {"mean": float(values.mean()), "std": float(values.std())}
    return out
