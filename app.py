"""Interactive dashboard: watch the agent and the (s, S) rule run the same simulated year.

Usage:
    streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from stable_baselines3 import PPO

from rl_inventory import InventoryConfig
from rl_inventory.evaluate import run_episode
from rl_inventory.policies import PPOPolicy, SSPolicy, tune_ss

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="RL Inventory Agent", layout="wide")
st.title("RL Inventory Agent")
st.caption("A PPO agent proposes daily orders; a safety guard validates each one against capacity and budget.")


@st.cache_resource
def load():
    cfg = InventoryConfig()
    ss, _ = tune_ss(cfg, range(20))
    return cfg, ss, PPOPolicy(PPO.load(ROOT / "models" / "best_model"))


cfg, ss, ppo = load()
seed = st.sidebar.number_input("Scenario seed", min_value=0, value=1000, step=1)
st.sidebar.markdown(f"**(s, S) rule:** s = {ss.s}, S = {ss.S}")

results = {p.name: run_episode(p, cfg, int(seed), record=True) for p in (ss, ppo)}

cols = st.columns(len(results))
for col, (name, r) in zip(cols, results.items()):
    col.subheader(name)
    a, b, c = col.columns(3)
    a.metric("Profit", f"{r['profit']:,.0f}")
    b.metric("Fill rate", f"{r['fill_rate']:.1%}")
    c.metric("Guard interventions", r["guard_interventions"])

stock = pd.DataFrame({name: [t["on_hand"] for t in r["trace"]] for name, r in results.items()})
stock["Demand"] = [t["demand"] for t in results[ppo.name]["trace"]]
st.subheader("Stock on hand vs demand")
st.line_chart(stock)

st.subheader("Agent decision log")
log = pd.DataFrame(results[ppo.name]["trace"])[
    ["day", "promo", "demand", "on_hand", "requested", "ordered", "guard_reasons"]
]
only_changes = st.checkbox("Show only orders the guard adjusted")
if only_changes:
    log = log[log["requested"] != log["ordered"]]
st.dataframe(log, width="stretch", hide_index=True)
