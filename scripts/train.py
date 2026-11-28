"""Train a PPO agent on the inventory environment.

Usage:
    python scripts/train.py --timesteps 500000
"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from rl_inventory import InventoryConfig, InventoryEnv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = InventoryConfig()
    train_env = make_vec_env(lambda: InventoryEnv(cfg), n_envs=8, seed=args.seed)
    eval_env = Monitor(InventoryEnv(cfg))

    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=720,          # 4 episodes per env per update
        batch_size=360,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=args.seed,
        verbose=0,
    )
    model.learn(
        total_timesteps=args.timesteps,
        callback=EvalCallback(
            eval_env,
            best_model_save_path=str(ROOT / "models"),
            eval_freq=10_000,
            n_eval_episodes=10,
            deterministic=True,
        ),
        progress_bar=False,
    )
    model.save(ROOT / "models" / "ppo_final")
    print("Saved models/best_model.zip and models/ppo_final.zip")


if __name__ == "__main__":
    main()
