# dispatching_rules.py
"""
Dispatching rules for JSSP.
Evaluation logic is in evaluation.py
"""

import numpy as np
from .env import JSSPEnv
from typing import Dict, Callable


def run_episode(env: JSSPEnv, rule_fn, verbose: bool = False):
    """
    Run one episode using a dispatching rule.
    
    Args:
        env: JSSPEnv instance (already reset or will be reset)
        rule_fn: Function(env, valid_actions) -> action
        verbose: Print steps if True
        
    Returns:
        (makespan, total_reward)
    """
    obs, info = env.reset()
    total_reward = 0
    step = 0
    
    while True:
        valid_actions = np.where(env.state.get_valid_actions())[0]
        action = rule_fn(env, valid_actions)
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        
        if verbose:
            print(f"Step {step}: Job {action}, Reward={reward:.0f}, Makespan={info['makespan']}")
        
        if terminated:
            break
    
    return info["makespan"], total_reward


# ============================================================
# Dispatching Rules
# ============================================================

def random_rule(env: JSSPEnv, valid_actions: np.ndarray) -> int:
    """Random selection among valid actions."""
    return np.random.choice(valid_actions)


def spt_rule(env: JSSPEnv, valid_actions: np.ndarray) -> int:
    """Shortest Processing Time: pick job with shortest next operation."""
    best_action, best_time = None, float('inf')
    
    for job_id in valid_actions:
        op_idx = env.state.job_op_idx[job_id]
        processing_time = env.instance[job_id, op_idx, 1]
        
        if processing_time < best_time:
            best_time = processing_time
            best_action = job_id
    
    return best_action


def lpt_rule(env: JSSPEnv, valid_actions: np.ndarray) -> int:
    """Longest Processing Time: pick job with longest next operation."""
    best_action, best_time = None, -1
    
    for job_id in valid_actions:
        op_idx = env.state.job_op_idx[job_id]
        processing_time = env.instance[job_id, op_idx, 1]
        
        if processing_time > best_time:
            best_time = processing_time
            best_action = job_id
    
    return best_action


def srpt_rule(env: JSSPEnv, valid_actions: np.ndarray) -> int:
    """Shortest Remaining Processing Time: pick job with least total remaining work."""
    best_action, best_remaining = None, float('inf')
    
    for job_id in valid_actions:
        op_idx = env.state.job_op_idx[job_id]
        remaining = sum(env.instance[job_id, op_idx:, 1])
        
        if remaining < best_remaining:
            best_remaining = remaining
            best_action = job_id
    
    return best_action


def lrpt_rule(env: JSSPEnv, valid_actions: np.ndarray) -> int:
    """Longest Remaining Processing Time: pick job with most total remaining work."""
    best_action, best_remaining = None, -1
    
    for job_id in valid_actions:
        op_idx = env.state.job_op_idx[job_id]
        remaining = sum(env.instance[job_id, op_idx:, 1])
        
        if remaining > best_remaining:
            best_remaining = remaining
            best_action = job_id
    
    return best_action


def fifo_rule(env: JSSPEnv, valid_actions: np.ndarray) -> int:
    """First In First Out: pick job with earliest ready time."""
    best_action, earliest = None, float('inf')
    
    for job_id in valid_actions:
        ready_time = env.state.job_ready_time[job_id]
        
        if ready_time < earliest:
            earliest = ready_time
            best_action = job_id
    
    return best_action


# ============================================================
# Dispatching Rules Registry
# ============================================================

DISPATCHING_RULES: Dict[str, Callable] = {
    "Random": random_rule,
    "SPT": spt_rule,
    "LPT": lpt_rule,
    "SRPT": srpt_rule,
    "LRPT": lrpt_rule,
    "FIFO": fifo_rule,
}
# ============================================================
# Test
# ============================================================

if __name__ == "__main__":
    from evaluation import evaluate_rules
    
    print("Testing dispatching rules on random instances...")
    evaluate_rules(n_jobs=6, n_machines=6, n_episodes=50, seed=42)