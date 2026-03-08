# plot_schedule.py
"""
Plot Gantt charts from saved results or live evaluation.

Usage:
    # Plot from saved results file
    python plot_schedule.py --results results/benchmark_6x6_results.json --instance ft06

    # Plot specific methods
    python plot_schedule.py --results results/benchmark_6x6_results.json --instance ft06 --methods PPO FIFO

    # Direct evaluation (no saved results)
    python plot_schedule.py --jobs 6 --machines 6 --model ppo_jssp_6x6.zip --benchmark instances.json --instance ft06
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple, Optional, Dict


def plot_gantt(
    schedule: List[Dict],
    n_jobs: int,
    n_machines: int,
    makespan: int,
    title: str = "Schedule",
    optimum: Optional[int] = None,
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
):
    """
    Plot a Gantt chart from a schedule.
    
    Args:
        schedule: List of {"job", "op", "machine", "start", "end"}
        n_jobs: Number of jobs
        n_machines: Number of machines
        makespan: Total makespan
        title: Chart title
        optimum: Known optimal (optional)
        figsize: Figure size
        save_path: Path to save figure (optional)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color map for machines
    cmap = plt.cm.get_cmap('tab10', n_machines)
    colors = [cmap(i) for i in range(n_machines)]
    
    # Plot each operation
    for op in schedule:
        job = op["job"]
        machine = op["machine"]
        start = op["start"]
        end = op["end"]
        duration = end - start
        
        # Draw bar
        ax.barh(
            y=job,
            width=duration,
            left=start,
            height=0.6,
            color=colors[machine],
            edgecolor='black',
            linewidth=0.5
        )
        
        # Add label if bar is wide enough
        if duration > makespan * 0.03:
            ax.text(
                start + duration / 2, job,
                f"M{machine}",
                ha='center', va='center',
                fontsize=8, color='white', fontweight='bold'
            )
    
    # Configure axes
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Job', fontsize=12)
    ax.set_yticks(range(n_jobs))
    ax.set_yticklabels([f'Job {i}' for i in range(n_jobs)])
    ax.set_xlim(0, makespan * 1.02)
    ax.set_ylim(-0.5, n_jobs - 0.5)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    # Title with makespan info
    title_text = f"{title}\nMakespan: {makespan}"
    if optimum:
        gap = (makespan - optimum) / optimum * 100
        title_text += f" | Optimum: {optimum} | Gap: {gap:.1f}%"
    ax.set_title(title_text, fontsize=14, fontweight='bold')
    
    # Legend for machines
    legend_patches = [mpatches.Patch(color=colors[i], label=f'M{i}') for i in range(n_machines)]
    ax.legend(handles=legend_patches, loc='upper right', ncol=min(n_machines, 5), fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def plot_from_results(
    results_path: str,
    instance_name: str,
    methods: Optional[List[str]] = None,
    save_dir: Optional[str] = None
):
    """Load results file and plot schedules for an instance."""
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    n_jobs = results["n_jobs"]
    n_machines = results["n_machines"]
    
    # Find instance
    instance_data = None
    for inst in results["instances"]:
        if inst["name"] == instance_name:
            instance_data = inst
            break
    
    if instance_data is None:
        print(f"Instance '{instance_name}' not found in results.")
        print(f"Available: {[i['name'] for i in results['instances']]}")
        return
    
    optimum = instance_data.get("optimum")
    
    # Determine which methods to plot
    available_methods = list(instance_data["results"].keys())
    if methods is None:
        methods = available_methods
    else:
        methods = [m for m in methods if m in available_methods]
    
    print(f"\nPlotting {instance_name} ({n_jobs}x{n_machines})")
    print(f"Methods: {methods}")
    print(f"Optimum: {optimum or '?'}")
    
    for method in methods:
        result = instance_data["results"][method]
        
        if "schedule" not in result:
            print(f"No schedule saved for {method}")
            continue
        
        makespan = result["makespan"]
        schedule = result["schedule"]
        
        save_path = None
        if save_dir:
            save_path = f"{save_dir}/{instance_name}_{method.lower()}.png"
        
        plot_gantt(
            schedule=schedule,
            n_jobs=n_jobs,
            n_machines=n_machines,
            makespan=makespan,
            title=f"{instance_name} - {method}",
            optimum=optimum,
            save_path=save_path
        )


def plot_from_evaluation(
    n_jobs: int,
    n_machines: int,
    instance_name: str,
    model_path: Optional[str] = None,
    catalog_path: str = "instances.json",
    base_path: str = "",
    methods: Optional[List[str]] = None,
    save_dir: Optional[str] = None
):
    """Evaluate and plot directly (without loading saved results)."""
    from jssp_rl.benchmark import get_instance_by_name
    from jssp_rl.evaluation import evaluate_instance, DISPATCHING_RULES
    
    # Load model if provided
    model = None
    if model_path:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(model_path)
    
    # Load instance
    bench = get_instance_by_name(catalog_path, instance_name, base_path)
    if bench is None:
        print(f"Instance '{instance_name}' not found")
        return
    
    # Determine rules to evaluate
    if methods is None:
        rules = DISPATCHING_RULES
    else:
        rules = {k: v for k, v in DISPATCHING_RULES.items() if k in methods}
    
    # Evaluate
    results = evaluate_instance(
        instance=bench.instance,
        model=model if (methods is None or "PPO" in methods) else None,
        rules=rules,
        instance_name=bench.name,
        optimum=bench.optimum
    )
    
    print(f"\nPlotting {bench.name} ({n_jobs}x{n_machines})")
    print(f"Optimum: {bench.optimum or '?'}")
    
    for r in results:
        save_path = None
        if save_dir:
            save_path = f"{save_dir}/{bench.name}_{r.method.lower()}.png"
        
        # Convert schedule to dict format
        schedule = [
            {"job": s[0], "op": s[1], "machine": s[2], "start": s[3], "end": s[4]}
            for s in r.schedule
        ]
        
        plot_gantt(
            schedule=schedule,
            n_jobs=n_jobs,
            n_machines=n_machines,
            makespan=r.makespan,
            title=f"{bench.name} - {r.method}",
            optimum=bench.optimum,
            save_path=save_path
        )


def main():
    parser = argparse.ArgumentParser(description="Plot JSSP schedules")
    
    # Source options (mutually exclusive)
    parser.add_argument("--results", type=str, help="Path to saved results JSON")
    
    # Or direct evaluation
    parser.add_argument("--jobs", type=int, help="Number of jobs (for direct eval)")
    parser.add_argument("--machines", type=int, help="Number of machines (for direct eval)")
    parser.add_argument("--model", type=str, help="Path to model (for direct eval)")
    parser.add_argument("--catalog", type=str, default="instances.json")
    parser.add_argument("--base-path", type=str, default="")
    
    # Common options
    parser.add_argument("--instance", type=str, required=True, help="Instance name to plot")
    parser.add_argument("--methods", nargs="+", help="Methods to plot (default: all)")
    parser.add_argument("--save-dir", type=str, help="Directory to save plots")
    
    args = parser.parse_args()
    
    if args.results:
        # Plot from saved results
        plot_from_results(
            results_path=args.results,
            instance_name=args.instance,
            methods=args.methods,
            save_dir=args.save_dir
        )
    elif args.jobs and args.machines:
        # Direct evaluation
        plot_from_evaluation(
            n_jobs=args.jobs,
            n_machines=args.machines,
            instance_name=args.instance,
            model_path=args.model,
            catalog_path=args.catalog,
            base_path=args.base_path,
            methods=args.methods,
            save_dir=args.save_dir
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()