import numpy as np
from gymnasium.utils.env_checker import check_env

from rl_inventory import InventoryConfig, InventoryEnv
from rl_inventory.evaluate import run_episode
from rl_inventory.policies import NaivePolicy, SSPolicy


def test_passes_gymnasium_checks():
    check_env(InventoryEnv(), skip_render_check=True)


def test_episode_length_and_observation_bounds():
    env = InventoryEnv()
    obs, _ = env.reset(seed=0)
    steps, done = 0, False
    while not done:
        assert env.observation_space.contains(obs)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
        steps += 1
    assert steps == env.cfg.horizon


def test_same_seed_is_reproducible():
    a = run_episode(SSPolicy(80, 200), InventoryConfig(), seed=7)
    b = run_episode(SSPolicy(80, 200), InventoryConfig(), seed=7)
    assert a == b


def test_order_arrives_after_lead_time():
    cfg = InventoryConfig(initial_inventory=0, base_demand=0.0, promo_prob=0.0)
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    env.step(env.qty_to_action(40))
    for _ in range(cfg.lead_time - 1):
        _, _, _, _, info = env.step(0)
        assert info["on_hand"] == 0
    _, _, _, _, info = env.step(0)
    assert info["on_hand"] == 40


def test_guard_caps_orders_at_capacity():
    cfg = InventoryConfig(initial_inventory=230, base_demand=0.0, promo_prob=0.0)
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.n - 1)   # ask for max_order = 80
    assert info["requested"] == 80
    assert info["ordered"] == 20                          # only 20 units of room left
    assert "capacity" in info["guard_reasons"]


def test_guard_caps_orders_at_budget():
    cfg = InventoryConfig(initial_inventory=0, daily_budget=200.0)
    env = InventoryEnv(cfg)
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.n - 1)
    # (200 - 20 fixed) / 6 per unit = 30 units
    assert info["ordered"] == 30
    assert "budget" in info["guard_reasons"]


def test_inventory_never_exceeds_capacity_with_guard():
    env = InventoryEnv()
    env.reset(seed=1)
    for _ in range(env.cfg.horizon):
        _, _, _, _, info = env.step(env.action_space.n - 1)  # always order the max
        assert env.inventory_position <= env.cfg.capacity
        assert info["wasted"] == 0


def test_baselines_produce_sane_metrics():
    for policy in (SSPolicy(80, 200), NaivePolicy()):
        r = run_episode(policy, InventoryConfig(), seed=3)
        assert 0.0 <= r["fill_rate"] <= 1.0
        assert np.isfinite(r["profit"])
