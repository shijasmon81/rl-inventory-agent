"""Safety guard: the agent proposes an order, the guard decides what is executed.

Every adjustment is reported with a reason, so each decision the agent makes
can be audited afterwards.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import InventoryConfig, InventoryEnv


class SafetyGuard:
    def __init__(self, config: "InventoryConfig"):
        self.cfg = config

    def _floor_to_step(self, qty: float) -> int:
        step = self.cfg.order_step
        return max(0, int(qty // step) * step)

    def check(self, env: "InventoryEnv", requested: int) -> tuple[int, list[str]]:
        """Return (executed_quantity, reasons) for a requested order."""
        c = self.cfg
        qty = requested
        reasons: list[str] = []

        # 1. Never order more than the warehouse can hold once everything arrives
        room = self._floor_to_step(c.capacity - env.inventory_position)
        if qty > room:
            qty = room
            reasons.append("capacity")

        # 2. Never exceed the daily purchasing budget
        if qty > 0:
            affordable = self._floor_to_step((c.daily_budget - c.fixed_order_cost) / c.unit_cost)
            if qty > affordable:
                qty = affordable
                reasons.append("budget")

        return qty, reasons
