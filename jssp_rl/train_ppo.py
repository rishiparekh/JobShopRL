# train_ppo.py
"""
PPO training for JSSP.
Evaluation logic is in evaluation.py
"""

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import os
from .env import make_env


class MakespanCallback(BaseCallback):
    """Callback to track makespan during training."""
    
    def __init__(self, eval_freq: int = 10000, n_eval_episodes: int = 10, 
                 n_jobs: int = 6, n_machines: int = 6, seed: int = 999, verbose: int = 1):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.seed = seed
        self.makespans = []
        self.timesteps = []
    
    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            makespans = []
            for i in range(self.n_eval_episodes):
                env = make_env(self.n_jobs, self.n_machines, seed=self.seed + i)
                obs, _ = env.reset()
                done = False
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                makespans.append(info["makespan"])
            
            mean_makespan = np.mean(makespans)
            self.makespans.append(mean_makespan)
            self.timesteps.append(self.num_timesteps)
            
            if self.verbose:
                print(f"Timestep {self.num_timesteps}: Mean makespan = {mean_makespan:.1f}")
        
        return True


def train(
    n_jobs: int = 6,
    n_machines: int = 6,
    total_timesteps: int = 500_000,
    n_envs: int = 8,
    seed: int = 42,
    eval_freq: int = 10000,
    save_path: str = None,
    save_dir: str = './models',
    verbose: int = 1):
    """
    Train PPO on JSSP.
    
    Args:
        n_jobs: Number of jobs
        n_machines: Number of machines
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        seed: Random seed
        eval_freq: Evaluation frequency
        save_path: Where to save model (default: ppo_jssp_{n_jobs}x{n_machines}.zip)
        verbose: Verbosity level
    
    Returns:
        Trained model
    """
    os.makedirs(save_dir, exist_ok=True)

    if save_path is None:
        save_path = f"{save_dir}/ppo_jssp_{n_jobs}x{n_machines}.zip"
    
    # Create vectorized environment
    def make_train_env(rank):
        def _init():
            return make_env(n_jobs, n_machines, seed=seed + rank)
        return _init
    
    if n_envs > 1:
        env = SubprocVecEnv([make_train_env(i) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_train_env(0)])
    
    # Create model
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=1.0,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=verbose,
        seed=seed,
        policy_kwargs={
            "net_arch": {
                "pi": [256, 256],  # Actor network
                "vf": [256, 256],  # Critic network
        }
    }

    )
    
    # Training callback
    callback = MakespanCallback(
        eval_freq=eval_freq,
        n_eval_episodes=10,
        n_jobs=n_jobs,
        n_machines=n_machines,
        seed=seed + 1000,
        verbose=verbose
    )
    
    # Train
    if verbose:
        print(f"\nTraining PPO on {n_jobs}x{n_machines} JSSP")
        print(f"Total timesteps: {total_timesteps:,}")
        print(f"Parallel envs: {n_envs}")
        print("-" * 40)
    
    model.learn(total_timesteps=total_timesteps, callback=callback)
    
    # Save
    model.save(save_path)
    if verbose:
        print(f"\nModel saved to {save_path}")
    
    env.close()
    return model


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train PPO for JSSP")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--machines", type=int, default=6)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate after training")
    
    args = parser.parse_args()
    
    # Train
    model = train(
        n_jobs=args.jobs,
        n_machines=args.machines,
        total_timesteps=args.timesteps,
        n_envs=args.envs,
        seed=args.seed,
        eval_freq=args.eval_freq,
        save_path=args.output
    )
    
    # Evaluate
    if args.evaluate:
        from evaluation import compare_with_baselines
        compare_with_baselines(model, args.jobs, args.machines, n_episodes=100)