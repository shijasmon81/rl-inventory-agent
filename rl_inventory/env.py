"""Single-product inventory simulation as a Gymnasium environment.

Each step is one day:
  1. The agent chooses an order quantity (discrete action).
  2. The safety guard validates it against capacity and budget limits.
  3. The order joins the supplier pipeline and arrives after ``lead_time`` days.
  4. Today's arrivals are received, customer demand is served, unmet demand is lost.
  5. Reward is the day's profit (scaled).

Demand follows a weekly pattern with Poisson noise plus scheduled promotions.
Promotions are known in advance (like a marketing calendar), so a good policy
can pre-order for them - something a classic (s, S) rule cannot do.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .safety import SafetyGuard

WEEKLY_PATTERN = np.array([0.85, 0.9, 0.95, 1.0, 1.1, 1.3, 0.9])


@dataclass
class InventoryConfig:
    horizon: int = 180               # days per episode
    lead_time: int = 3               # days between ordering and receiving
    capacity: int = 250              # warehouse capacity (on hand + on order)
    max_order: int = 80              # largest single order
    order_step: int = 5              # order quantities are multiples of this
    price: float = 10.0              # revenue per unit sold
    unit_cost: float = 6.0           # purchase cost per unit
    fixed_order_cost: float = 20.0   # cost per order placed (shipping, admin)
    holding_cost: float = 0.15       # per unit held overnight
    stockout_penalty: float = 4.0    # goodwill cost per unit of lost demand
    base_demand: float = 20.0        # mean daily demand before patterns
    promo_prob: float = 0.04         # chance any given day is a promotion
    promo_multiplier: float = 2.5    # demand multiplier on promotion days
    daily_budget: float = 400.0      # max spend on a single day's order
    initial_inventory: int = 60
    reward_scale: float = 100.0
    guard_enabled: bool = True

    @property
    def n_actions(self) -> int:
        return self.max_order // self.order_step + 1

    @property
    def promo_lookahead(self) -> int:
        return self.lead_time + 1


class InventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: InventoryConfig | None = None):
        super().__init__()
        self.cfg = config or InventoryConfig()
        self.guard = SafetyGuard(self.cfg) if self.cfg.guard_enabled else None
        self.action_space = spaces.Discrete(self.cfg.n_actions)
        obs_dim = 1 + self.cfg.lead_time + 2 + 1 + self.cfg.promo_lookahead + 1
        self.observation_space = spaces.Box(low=-1.0, high=5.0, shape=(obs_dim,), dtype=np.float32)

    # ---------- helpers ----------
    def action_to_qty(self, action: int) -> int:
        return int(action) * self.cfg.order_step

    def qty_to_action(self, qty: int) -> int:
        qty = max(0, min(self.cfg.max_order, qty))
        return int(round(qty / self.cfg.order_step))

    @property
    def inventory_position(self) -> int:
        """On hand plus everything already ordered but not yet received."""
        return self.on_hand + int(sum(self.pipeline))

    def demand_mean(self, day: int) -> float:
        mean = self.cfg.base_demand * WEEKLY_PATTERN[day % 7]
        if self.promo_days[day]:
            mean *= self.cfg.promo_multiplier
        return mean

    def _obs(self) -> np.ndarray:
        c = self.cfg
        dow = 2 * np.pi * (self.t % 7) / 7
        recent = np.mean(self.demand_history[-7:]) if self.demand_history else c.base_demand
        upcoming = [float(self.promo_days[self.t + i]) for i in range(c.promo_lookahead)]
        obs = [
            self.on_hand / c.capacity,
            *[q / c.max_order for q in self.pipeline],
            np.sin(dow),
            np.cos(dow),
            recent / (2 * max(c.base_demand, 1.0)),
            *upcoming,
            self.t / c.horizon,
        ]
        return np.asarray(obs, dtype=np.float32)

    # ---------- gym API ----------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c = self.cfg
        self.t = 0
        self.on_hand = c.initial_inventory
        self.pipeline = [0] * c.lead_time
        self.demand_history: list[int] = []
        # Promotion calendar, padded so look-ahead never runs off the end
        self.promo_days = self.np_random.random(c.horizon + c.promo_lookahead) < c.promo_prob
        self.promo_days[: c.promo_lookahead] = False
        return self._obs(), {}

    def step(self, action):
        c = self.cfg
        requested = self.action_to_qty(action)
        qty, reasons = (requested, [])
        if self.guard is not None:
            qty, reasons = self.guard.check(self, requested)

        # Place today's order, receive the one placed lead_time days ago
        self.pipeline.append(qty)
        arriving = self.pipeline.pop(0)
        self.on_hand += arriving
        wasted = max(0, self.on_hand - c.capacity)   # only possible with the guard off
        self.on_hand -= wasted

        demand = int(self.np_random.poisson(self.demand_mean(self.t)))
        sales = min(self.on_hand, demand)
        lost = demand - sales
        self.on_hand -= sales
        self.demand_history.append(demand)

        profit = (
            c.price * sales
            - c.unit_cost * (qty + wasted)
            - (c.fixed_order_cost if qty > 0 else 0.0)
            - c.holding_cost * self.on_hand
            - c.stockout_penalty * lost
        )

        info = {
            "day": self.t,
            "demand": demand,
            "sales": sales,
            "lost": lost,
            "on_hand": self.on_hand,
            "ordered": qty,
            "requested": requested,
            "guard_reasons": reasons,
            "wasted": wasted,
            "promo": bool(self.promo_days[self.t]),
            "profit": profit,
        }
        self.t += 1
        terminated = False
        truncated = self.t >= c.horizon
        return self._obs(), profit / c.reward_scale, terminated, truncated, info
