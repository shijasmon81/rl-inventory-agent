"""Baseline policies to compare the RL agent against."""
from __future__ import annotations

import itertools

from .env import InventoryConfig, InventoryEnv


class SSPolicy:
    """Classic (s, S) reorder rule: when inventory position drops to s, order up to S."""

    name = "(s, S) rule"

    def __init__(self, s: int, S: int):
        self.s, self.S = s, S

    def act(self, env: InventoryEnv, obs=None) -> int:
        position = env.inventory_position
        if position <= self.s:
            return env.qty_to_action(self.S - position)
        return 0


class NaivePolicy:
    """Re-order yesterday's demand."""

    name = "Naive (order yesterday's demand)"

    def act(self, env: InventoryEnv, obs=None) -> int:
        last = env.demand_history[-1] if env.demand_history else env.cfg.base_demand
        return env.qty_to_action(int(last))


class PPOPolicy:
    name = "PPO agent"

    def __init__(self, model):
        self.model = model

    def act(self, env: InventoryEnv, obs) -> int:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def tune_ss(config: InventoryConfig, seeds, s_grid=None, S_grid=None) -> tuple[SSPolicy, float]:
    """Grid-search the best (s, S) on the given seeds. Returns (policy, mean profit)."""
    from .evaluate import run_episode

    s_grid = s_grid or range(40, 161, 10)
    S_grid = S_grid or range(80, config.capacity + 1, 10)
    best, best_profit = None, float("-inf")
    for s, S in itertools.product(s_grid, S_grid):
        if S <= s:
            continue
        policy = SSPolicy(s, S)
        profit = sum(run_episode(policy, config, seed)["profit"] for seed in seeds) / len(seeds)
        if profit > best_profit:
            best, best_profit = policy, profit
    return best, best_profit
