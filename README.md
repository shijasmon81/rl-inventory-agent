# RL Inventory Agent

A reinforcement learning agent that decides how much stock to reorder each day. It learns from a simulated warehouse with weekly demand patterns, scheduled promotions and supplier delays. Every order the agent proposes goes through a **safety guard** before it is executed, so the agent can act on its own while staying inside business limits.

On 50 unseen test scenarios, the PPO agent earns **4.0% more profit** than a tuned (s, S) reorder rule, serves **more demand (98.8% vs 97.3%)** and holds **10% less stock**. It beats the rule in 42 of the 50 scenarios.

![Comparison](results/comparison.png)

## The problem

Each day the business decides how many units to order. Orders arrive after a 3-day lead time.

- **Order too little:** customers leave unserved (lost sales plus a goodwill penalty).
- **Order too much:** money sits in the warehouse (holding cost), and every order has a fixed shipping cost.
- **Demand moves:** it varies by day of the week and jumps 2.5× on promotion days. Promotions are on the marketing calendar, so they are known 4 days ahead.

The classic answer is the **(s, S) rule**: when stock on hand plus stock on order drops to `s`, order up to `S`. It works well, but it can't plan for known events like promotions. The RL agent can.

## How it works

```
 observation ──► PPO agent ──► proposed order ──► Safety guard ──► executed order ──► warehouse simulation
 (stock, pipeline,                                 • capacity limit                     (arrivals, demand,
  weekday, recent                                  • daily budget                        sales, profit)
  demand, promo calendar)                          • logs every adjustment
```

| Part | File |
|---|---|
| Warehouse simulation (Gymnasium env) | `rl_inventory/env.py` |
| Safety guard: validates every order, records why it changed one | `rl_inventory/safety.py` |
| Baselines: naive, and (s, S) tuned by grid search | `rl_inventory/policies.py` |
| PPO training (Stable-Baselines3) | `scripts/train.py` |
| Evaluation on unseen seeds, charts | `scripts/evaluate.py` |
| Interactive dashboard with decision log | `app.py` |

**Reward:** daily profit = sales revenue − purchase cost − fixed order cost − holding cost − stockout penalty.

**Fair comparison:** the (s, S) rule is tuned on separate seeds (0–19). All policies are scored on seeds 1000–1049, which neither training nor tuning ever saw. Baselines go through the same safety guard.

## Results

| Policy | Profit / 180 days | Fill rate | Avg stock held | Orders placed | Guard adjustments |
|---|---:|---:|---:|---:|---:|
| Naive (reorder yesterday's demand) | 9,625 | 98.3% | 40.0 | 180.0 | 0.7 |
| (s, S) rule, tuned (s = 90, S = 150) | 11,849 | 97.3% | 38.2 | 61.9 | 53.9 |
| **PPO agent** | **12,318** | **98.8%** | **34.5** | 64.9 | 39.1 |

Mean over 50 test scenarios. Per-scenario profit difference, PPO minus (s, S): +469 on average, and PPO wins 42 of the 50.

**Why it wins:** the agent reads the promotion calendar and builds stock before promotion days, while the (s, S) rule only reacts after stock has already run down.

![Trajectory](results/trajectory.png)

**About the guard numbers:** both the agent and the (s, S) rule often ask for orders bigger than the daily budget allows, and the guard trims them. The decision log in the dashboard shows each adjustment and its reason (`capacity` or `budget`).

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                # 8 tests: env checks, lead time, guard limits
python scripts/train.py               # ~1 min on a laptop CPU; writes models/best_model.zip
python scripts/evaluate.py            # writes results/metrics.json and charts
streamlit run app.py                  # dashboard: compare policies, inspect the decision log
```

A trained model is included in `models/best_model.zip`, so `evaluate.py` and the dashboard work without retraining.

## Limitations and next steps

- Single product, single warehouse. Next: multiple SKUs that share capacity and budget.
- Demand is synthetic. Next: train on real sales history and compare against a forecasting-based policy.
- The guard enforces hard limits. Next: add a human-approval step for orders above a threshold, plus anomaly alerts.

## Tech

Python · Gymnasium · Stable-Baselines3 (PPO) · PyTorch · NumPy · Matplotlib · Streamlit · pytest
