"""
Complete workflow for JSSP:
1. Train a model
2. Evaluate on random instances
3. Evaluate on benchmark instances
4. Save schedules for visualization

Usage examples:
    # Train and evaluate on 6x6
    python run_jssp.py --jobs 6 --machines 6 --train --eval-random --eval-benchmark

    # Just evaluate existing model on benchmarks
    python run_jssp.py --jobs 6 --machines 6 --model ppo_jssp_6x6.zip --eval-benchmark

    # Train 10x10 model
    python run_jssp.py --jobs 10 --machines 10 --train --timesteps 1000000
"""

import argparse
import json
from pathlib import Path
from jssp_rl import *
import numpy as np  

def convert_to_native(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(v) for v in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

def train_model(n_jobs: int, n_machines: int, timesteps: int, n_envs: int, seed: int):
    """Train a PPO model."""
    # from train_ppo import train
    
    print(f"\n{'='*60}")
    print(f"TRAINING: {n_jobs}x{n_machines} JSSP")
    print(f"Timesteps: {timesteps:,}, Envs: {n_envs}")
    print(f"{'='*60}\n")
    
    model = train(
        n_jobs=n_jobs,
        n_machines=n_machines,
        total_timesteps=timesteps,
        n_envs=n_envs,
        seed=seed
    )
    return model


def load_model(model_path: str):
    """Load a trained model."""
    from sb3_contrib import MaskablePPO
    print(f"Loading model: {model_path}")
    return MaskablePPO.load(model_path)


def eval_random(model, n_jobs: int, n_machines: int, n_episodes: int, seed: int, output_dir: str = None):
    """Evaluate on random instances and save results."""
    # from evaluation import evaluate_random_instances, print_random_summary
    
    print(f"\n{'='*60}")
    print(f"EVALUATING ON RANDOM INSTANCES")
    print(f"{'='*60}")
    
    stats = evaluate_random_instances(
        n_jobs=n_jobs,
        n_machines=n_machines,
        n_episodes=n_episodes,
        seed=seed,
        model=model
    )
    
    print_random_summary(stats, n_jobs, n_machines, n_episodes)
    
    # Save results
    if output_dir:
        results = {
            "type": "random",
            "n_jobs": n_jobs,
            "n_machines": n_machines,
            "n_episodes": n_episodes,
            "methods": {}
        }
        
        for method, s in stats.items():
            results["methods"][method] = {
                "mean": s.mean,
                "std": s.std,
                "min": s.min,
                "max": s.max,
                "makespans": s.makespans
            }
        
        out_path = Path(output_dir) / f"random_{n_jobs}x{n_machines}_results.json"
        with open(out_path, "w") as f:
            json.dump(convert_to_native(results), f, indent=2)
        print(f"\nResults saved to: {out_path}")
    
    return stats


def eval_benchmark(
    model, 
    n_jobs: int, 
    n_machines: int, 
    catalog_path: str, 
    base_path: str,
    output_dir: str = None,
    save_schedules: bool = True
):
    """Evaluate on benchmark instances and save results with schedules."""
    # from benchmark import get_instances_by_size
    # from evaluation import evaluate_benchmark_instances, print_benchmark_summary
    
    instances = get_instances_by_size(catalog_path, n_jobs, n_machines, base_path)
    
    if not instances:
        print(f"No benchmark instances found for {n_jobs}x{n_machines}")
        return None, None
    
    print(f"\n{'='*60}")
    print(f"EVALUATING ON BENCHMARK INSTANCES")
    print(f"Found {len(instances)} instances of size {n_jobs}x{n_machines}")
    print(f"{'='*60}")
    
    stats, all_results = evaluate_benchmark_instances(instances, model)
    print_benchmark_summary(stats, all_results, n_jobs, n_machines)
    
    # Save results with schedules
    if output_dir:
        results = {
            "type": "benchmark",
            "n_jobs": n_jobs,
            "n_machines": n_machines,
            "instances": []
        }
        
        for bench, instance_results in zip(instances, all_results):
            inst_data = {
                "name": bench.name,
                "optimum": bench.optimum,
                "results": {}
            }
            
            for r in instance_results:
                inst_data["results"][r.method] = {
                    "makespan": r.makespan,
                    "gap": r.gap
                }
                if save_schedules:
                    # Schedule: list of (job, op, machine, start, end)
                    inst_data["results"][r.method]["schedule"] = [
                        {"job": s[0], "op": s[1], "machine": s[2], "start": s[3], "end": s[4]}
                        for s in r.schedule
                    ]
            
            results["instances"].append(inst_data)
        
        # Add summary stats
        results["summary"] = {}
        for method, s in stats.items():
            results["summary"][method] = {
                "mean": s.mean,
                "mean_gap": s.mean_gap,
                "max_gap": s.max_gap
            }
        
        out_path = Path(output_dir) / f"benchmark_{n_jobs}x{n_machines}_results.json"
        with open(out_path, "w") as f:
            json.dump(convert_to_native(results), f, indent=2)
        print(f"\nResults saved to: {out_path}")
    
    return stats, all_results


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate JSSP models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train 6x6 model and evaluate on everything
  python demo.py --jobs 6 --machines 6 --train --eval-random --eval-benchmark

  # Evaluate existing model on benchmarks only  
  python demo.py --jobs 6 --machines 6 --model ppo_jssp_6x6.zip --eval-benchmark

  # Train 10x10 with more timesteps
  python demo.py --jobs 10 --machines 10 --train --timesteps 1000000

  # Evaluate dispatching rules only (no model)
  python demo.py --jobs 6 --machines 6 --eval-random --eval-benchmark
        """
    )
    
    # Problem size
    parser.add_argument("--jobs", type=int, required=True, help="Number of jobs")
    parser.add_argument("--machines", type=int, required=True, help="Number of machines")
    
    # Training
    parser.add_argument("--train", action="store_true", help="Train a new model")
    parser.add_argument("--timesteps", type=int, default=500_000, help="Training timesteps")
    parser.add_argument("--envs", type=int, default=8, help="Parallel training environments")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Model
    parser.add_argument("--model", type=str, default=None, help="Path to existing model")
    
    # Evaluation
    parser.add_argument("--eval-random", action="store_true", help="Evaluate on random instances")
    parser.add_argument("--eval-benchmark", action="store_true", help="Evaluate on benchmark instances")
    parser.add_argument("--episodes", type=int, default=100, help="Number of random episodes")
    
    # Benchmark
    parser.add_argument("--catalog", type=str, default="instances.json", help="Benchmark catalog path")
    parser.add_argument("--base-path", type=str, default="", help="Base path for instance files")
    
    # Output
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for output files")
    parser.add_argument("--no-schedules", action="store_true", help="Don't save schedules in results")
    
    args = parser.parse_args()
    
    # Create output directory
    if args.output_dir:
        Path(args.output_dir).mkdir(exist_ok=True)
    
    # Get or train model
    model = None
    
    if args.train:
        model = train_model(
            n_jobs=args.jobs,
            n_machines=args.machines,
            timesteps=args.timesteps,
            n_envs=args.envs,
            seed=args.seed
        )
    elif args.model:
        model = load_model(args.model)
    
    # Evaluate on random instances
    if args.eval_random:
        eval_random(
            model=model,
            n_jobs=args.jobs,
            n_machines=args.machines,
            n_episodes=args.episodes,
            seed=args.seed + 5000,
            output_dir=args.output_dir
        )
    
    # Evaluate on benchmark instances
    if args.eval_benchmark:
        eval_benchmark(
            model=model,
            n_jobs=args.jobs,
            n_machines=args.machines,
            catalog_path=args.catalog,
            base_path=args.base_path,
            output_dir=args.output_dir,
            save_schedules=not args.no_schedules
        )
    
    # If nothing requested, show help
    if not (args.train or args.eval_random or args.eval_benchmark):
        parser.print_help()


if __name__ == "__main__":
    main()