"""
Unified evaluation module for JSSP.
Works with both random instances and benchmark instances.
Returns schedules for visualization.
"""

import numpy as np
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass, field

from .env import JSSPEnv, make_env
from .jssp_state import JobState
from .dispatching_rules import (
    run_episode, DISPATCHING_RULES
)


# ============================================================
# Data Classes
# ============================================================

@dataclass
class ScheduleResult:
    """Result from evaluating a single method on a single instance."""
    method: str
    makespan: int
    schedule: List[Tuple[int, int, int, int, int]]  # [(job, op, machine, start, end), ...]
    instance_name: str = ""
    optimum: Optional[int] = None
    
    @property
    def gap(self) -> Optional[float]:
        """Gap to optimum as percentage."""
        if self.optimum and self.optimum > 0:
            return (self.makespan - self.optimum) / self.optimum * 100
        return None


@dataclass 
class AggregateStats:
    """Aggregated statistics across multiple instances."""
    method: str
    makespans: List[int] = field(default_factory=list)
    schedules: List[List] = field(default_factory=list)
    instance_names: List[str] = field(default_factory=list)
    optima: List[Optional[int]] = field(default_factory=list)
    
    @property
    def mean(self) -> float:
        return float(np.mean(self.makespans)) if self.makespans else 0.0
    
    @property
    def std(self) -> float:
        return float(np.std(self.makespans)) if self.makespans else 0.0
    
    @property
    def min(self) -> int:
        return int(np.min(self.makespans)) if self.makespans else 0
    
    @property
    def max(self) -> int:
        return int(np.max(self.makespans)) if self.makespans else 0
    
    @property
    def gaps(self) -> List[float]:
        return [
            (m - o) / o * 100 
            for m, o in zip(self.makespans, self.optima) 
            if o is not None and o > 0
        ]
    
    @property
    def mean_gap(self) -> Optional[float]:
        g = self.gaps
        return float(np.mean(g)) if g else None
    
    @property
    def max_gap(self) -> Optional[float]:
        g = self.gaps
        return float(np.max(g)) if g else None
    
    def add(self, result: ScheduleResult):
        """Add a single result to aggregates."""
        self.makespans.append(result.makespan)
        self.schedules.append(result.schedule)
        self.instance_names.append(result.instance_name)
        self.optima.append(result.optimum)

# ============================================================
# Core Evaluation Functions
# ============================================================

def run_dispatching_rule(
    instance: np.ndarray,
    rule_fn: Callable
) -> Tuple[int, List]:
    """
    Run a dispatching rule on an instance.
    
    Returns:
        (makespan, schedule) where schedule is list of (job, op, machine, start, end)
    """
    n_jobs, n_machines = instance.shape[:2]
    env = JSSPEnv(n_jobs=n_jobs, n_machines=n_machines, instance=instance)
    makespan, _ = run_episode(env, rule_fn)
    schedule = env.state.get_schedule()
    return makespan, schedule


def run_model(
    instance: np.ndarray,
    model,
    deterministic: bool = True
) -> Tuple[int, List]:
    """
    Run a trained model on an instance.
    
    Returns:
        (makespan, schedule) where schedule is list of (job, op, machine, start, end)
    """
    n_jobs, n_machines = instance.shape[:2]
    env = make_env(n_jobs=n_jobs, n_machines=n_machines, instance=instance)
    
    obs, _ = env.reset()
    done = False
    
    while not done:
        # Get action masks from wrapped environment
        action_masks = env.action_masks()
        
        # Pass masks to predict
        action, _ = model.predict(
            obs, 
            deterministic=deterministic,
            action_masks=action_masks
        )
        
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    
    # Get schedule from unwrapped env
    schedule = env.unwrapped.state.get_schedule()
    return info["makespan"], schedule


def evaluate_instance(
    instance: np.ndarray,
    model=None,
    rules: Optional[Dict[str, Callable]] = None,
    instance_name: str = "",
    optimum: Optional[int] = None
) -> List[ScheduleResult]:
    """
    Evaluate all methods on a single instance.
    
    Args:
        instance: JSSP instance array (n_jobs, n_machines, 2)
        model: Trained RL model (optional)
        rules: Dict of {name: rule_fn}. None = all rules.
        instance_name: Name for reporting
        optimum: Known optimal makespan (optional)
    
    Returns:
        List of ScheduleResult for each method
    """
    if rules is None:
        rules = DISPATCHING_RULES
    
    results = []
    
    # Evaluate dispatching rules
    for rule_name, rule_fn in rules.items():
        makespan, schedule = run_dispatching_rule(instance, rule_fn)
        results.append(ScheduleResult(
            method=rule_name,
            makespan=makespan,
            schedule=schedule,
            instance_name=instance_name,
            optimum=optimum
        ))
    
    # Evaluate model if provided
    if model is not None:
        makespan, schedule = run_model(instance, model)
        results.append(ScheduleResult(
            method="PPO",
            makespan=makespan,
            schedule=schedule,
            instance_name=instance_name,
            optimum=optimum
        ))
    
    return results


def evaluate_random_instances(
    n_jobs: int,
    n_machines: int,
    n_episodes: int = 100,
    seed: int = 42,
    model=None,
    rules: Optional[Dict[str, Callable]] = None
) -> Dict[str, AggregateStats]:
    """
    Evaluate methods on randomly generated instances.
    
    Returns:
        Dict mapping method name to AggregateStats (includes schedules)
    """
    if rules is None:
        rules = DISPATCHING_RULES
    
    # Initialize containers
    method_names = list(rules.keys())
    if model is not None:
        method_names.append("PPO")
    
    stats = {name: AggregateStats(method=name) for name in method_names}
    
    for episode in range(n_episodes):
        instance_seed = seed + episode
        
        # Generate instance once for this episode
        env = JSSPEnv(n_jobs=n_jobs, n_machines=n_machines, seed=instance_seed)
        instance = env.instance.copy()
        instance_name = f"random_{instance_seed}"
        
        # Evaluate all methods on same instance
        results = evaluate_instance(
            instance=instance,
            model=model,
            rules=rules,
            instance_name=instance_name,
            optimum=None
        )
        
        for result in results:
            stats[result.method].add(result)
    
    return stats


def evaluate_benchmark_instances(
    instances: List,  # List of BenchmarkInstance
    model=None,
    rules: Optional[Dict[str, Callable]] = None
) -> Tuple[Dict[str, AggregateStats], List[List[ScheduleResult]]]:
    """
    Evaluate methods on benchmark instances.
    
    Returns:
        (stats_dict, all_results) where:
        - stats_dict maps method name to AggregateStats
        - all_results[i] is list of ScheduleResult for instances[i]
    """
    if rules is None:
        rules = DISPATCHING_RULES
    
    method_names = list(rules.keys())
    if model is not None:
        method_names.append("PPO")
    
    stats = {name: AggregateStats(method=name) for name in method_names}
    all_results = []
    
    for bench in instances:
        results = evaluate_instance(
            instance=bench.instance,
            model=model,
            rules=rules,
            instance_name=bench.name,
            optimum=bench.optimum
        )
        all_results.append(results)
        
        for result in results:
            stats[result.method].add(result)
    
    return stats, all_results


# ============================================================
# Reporting Functions  
# ============================================================

def print_random_summary(
    stats: Dict[str, AggregateStats],
    n_jobs: int,
    n_machines: int,
    n_episodes: int,
    highlight: str = "PPO"
) -> None:
    """Print summary for random instance evaluation."""
    print(f"\n{'='*60}")
    print(f"Random Instances ({n_jobs}x{n_machines}, {n_episodes} episodes)")
    print(f"{'='*60}")
    print(f"{'Method':<10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print(f"{'-'*60}")
    
    sorted_methods = sorted(stats.keys(), key=lambda x: stats[x].mean)
    
    for method in sorted_methods:
        s = stats[method]
        marker = f" <-- {highlight}" if method == highlight else ""
        print(f"{method:<10} {s.mean:>10.1f} {s.std:>10.1f} {s.min:>10} {s.max:>10}{marker}")
    
    print(f"{'='*60}")
    
    # Print improvements if PPO exists
    if highlight in stats and "Random" in stats:
        target_mean = stats[highlight].mean
        random_mean = stats["Random"].mean
        
        rule_methods = [m for m in stats.keys() if m != highlight]
        best_rule = min(rule_methods, key=lambda x: stats[x].mean)
        best_mean = stats[best_rule].mean
        
        print(f"\n{highlight} vs Random: {(random_mean - target_mean) / random_mean * 100:+.1f}%")
        print(f"{highlight} vs {best_rule}: {(best_mean - target_mean) / best_mean * 100:+.1f}%")


def print_benchmark_summary(
    stats: Dict[str, AggregateStats],
    all_results: List[List[ScheduleResult]],
    n_jobs: int,
    n_machines: int,
    highlight: str = "PPO"
) -> None:
    """Print summary for benchmark instance evaluation."""
    if not all_results:
        print("No benchmark results to display.")
        return
    
    methods = [r.method for r in all_results[0]]
    
    # Per-instance table
    print(f"\n{'='*80}")
    print(f"Benchmark Instances ({n_jobs}x{n_machines})")
    print(f"{'='*80}")
    
    header = f"{'Instance':<12} {'Opt':>6}"
    for m in methods:
        header += f" {m:>8}"
    if highlight in methods:
        header += f" {highlight+' Gap':>10}"
    print(header)
    print("-" * len(header))
    
    for results in all_results:
        name = results[0].instance_name
        opt = results[0].optimum
        opt_str = str(opt) if opt else "?"
        
        row = f"{name:<12} {opt_str:>6}"
        
        ppo_result = None
        for r in results:
            row += f" {r.makespan:>8}"
            if r.method == highlight:
                ppo_result = r
        
        if ppo_result and ppo_result.gap is not None:
            row += f" {ppo_result.gap:>9.1f}%"
        
        print(row)
    
    # Summary statistics
    print(f"\n{'-'*80}")
    print("Summary:")
    print(f"{'-'*80}")
    
    sorted_methods = sorted(stats.keys(), key=lambda x: stats[x].mean)
    
    for method in sorted_methods:
        s = stats[method]
        row = f"{method:<10}: Mean = {s.mean:>7.1f}"
        if s.mean_gap is not None:
            row += f", Mean Gap = {s.mean_gap:>5.1f}%, Max Gap = {s.max_gap:>5.1f}%"
        if method == highlight:
            row += f" <-- {highlight}"
        print(row)
    
    print(f"{'='*80}")


# ============================================================
# Convenience Functions (backward compatible)
# ============================================================

def evaluate(model, n_jobs: int, n_machines: int, n_episodes: int = 100, seed: int = 42) -> List[int]:
    """Evaluate model only. Returns list of makespans."""
    stats = evaluate_random_instances(n_jobs, n_machines, n_episodes, seed, model, rules={})
    return stats["PPO"].makespans if "PPO" in stats else []


def compare_with_baselines(model, n_jobs: int, n_machines: int, n_episodes: int = 100, seed: int = 42) -> Dict[str, List[int]]:
    """Compare model with dispatching rules. Returns {method: [makespans]}."""
    stats = evaluate_random_instances(n_jobs, n_machines, n_episodes, seed, model)
    print_random_summary(stats, n_jobs, n_machines, n_episodes)
    return {name: s.makespans for name, s in stats.items()}


def evaluate_rules(n_jobs: int = 6, n_machines: int = 6, n_episodes: int = 100, seed: int = 42) -> Dict[str, List[int]]:
    """Evaluate dispatching rules only. Returns {rule: [makespans]}."""
    stats = evaluate_random_instances(n_jobs, n_machines, n_episodes, seed, model=None)
    print_random_summary(stats, n_jobs, n_machines, n_episodes, highlight=None)
    return {name: s.makespans for name, s in stats.items()}


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate JSSP methods")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--machines", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--benchmark", type=str, default=None, help="Path to instances.json")
    parser.add_argument("--base-path", type=str, default="")
    
    args = parser.parse_args()
    
    # Load model
    model = None
    if args.model:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.model)
        print(f"Loaded model: {args.model}")
    
    if args.benchmark:
        from .benchmark import get_instances_by_size
        instances = get_instances_by_size(args.benchmark, args.jobs, args.machines, args.base_path)
        
        if instances:
            stats, all_results = evaluate_benchmark_instances(instances, model)
            print_benchmark_summary(stats, all_results, args.jobs, args.machines)
        else:
            print(f"No instances found for {args.jobs}x{args.machines}")
    else:
        stats = evaluate_random_instances(
            args.jobs, args.machines, args.episodes, args.seed, model
        )
        print_random_summary(stats, args.jobs, args.machines, args.episodes)
