# benchmark.py
"""
Benchmark instance loading utilities for JSSP.
Evaluation logic is in evaluation.py
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class BenchmarkInstance:
    """Represents a single benchmark instance."""
    name: str
    n_jobs: int
    n_machines: int
    optimum: Optional[int]
    instance: np.ndarray  # Shape: (n_jobs, n_machines, 2)
    
    def __repr__(self):
        opt_str = str(self.optimum) if self.optimum else "?"
        return f"BenchmarkInstance({self.name}, {self.n_jobs}x{self.n_machines}, opt={opt_str})"


def load_instance_from_file(instance_path: str) -> np.ndarray:
    """
    Load a JSSP instance from standard format file.
    
    Standard format:
        Line 1: n_jobs n_machines
        Lines 2+: machine_0 time_0 machine_1 time_1 ... (for each job)
    
    Returns:
        np.ndarray of shape (n_jobs, n_machines, 2)
        where instance[job, op] = [machine_id, processing_time]
    """
    with open(instance_path, "r") as f:
        lines = f.readlines()
    
    # Skip comment lines (start with #)
    data_lines = [l for l in lines if l.strip() and not l.strip().startswith('#')]
    
    # Parse first line
    first_line = data_lines[0].split()
    n_jobs = int(first_line[0])
    n_machines = int(first_line[1])
    
    # Initialize instance matrix
    instance = np.zeros((n_jobs, n_machines, 2), dtype=np.int32)
    
    # Parse job lines
    for job_idx, line in enumerate(data_lines[1:n_jobs + 1]):
        values = list(map(int, line.split()))
        
        for op_idx in range(n_machines):
            machine_id = values[op_idx * 2]
            processing_time = values[op_idx * 2 + 1]
            instance[job_idx, op_idx] = [machine_id, processing_time]
    
    return instance


def load_benchmark_catalog(catalog_path: str) -> List[Dict]:
    """
    Load the instances.json catalog file.
    
    Returns:
        List of instance metadata dictionaries
    """
    with open(catalog_path, "r") as f:
        catalog = json.load(f)
    
    # Handle if catalog is a dict wrapper
    if isinstance(catalog, dict):
        catalog = catalog.get("instances", list(catalog.values())[0] if catalog else [])
    
    return catalog


def get_instances_by_size(
    catalog_path: str,
    n_jobs: int,
    n_machines: int,
    base_path: str = ""
) -> List[BenchmarkInstance]:
    """
    Load all benchmark instances matching the specified size.
    
    Args:
        catalog_path: Path to instances.json
        n_jobs: Number of jobs to filter by
        n_machines: Number of machines to filter by
        base_path: Base directory for instance files
        
    Returns:
        List of BenchmarkInstance objects
    """
    catalog = load_benchmark_catalog(catalog_path)
    instances = []
    
    for entry in catalog:
        entry_jobs = int(entry["jobs"])
        entry_machines = int(entry["machines"])
        
        if entry_jobs == n_jobs and entry_machines == n_machines:
            instance_path = Path(base_path) / entry["path"] if base_path else Path(entry["path"])
            
            if not instance_path.exists():
                print(f"Warning: Instance file not found: {instance_path}")
                continue
            
            instance_matrix = load_instance_from_file(str(instance_path))
            
            # Parse optimum
            optimum = entry.get("optimum")
            if optimum is None or optimum == "unknown" or optimum == "":
                optimum = None
            else:
                optimum = int(optimum)
            
            instances.append(BenchmarkInstance(
                name=entry["name"],
                n_jobs=entry_jobs,
                n_machines=entry_machines,
                optimum=optimum,
                instance=instance_matrix
            ))
    
    return instances


def get_instance_by_name(
    catalog_path: str,
    name: str,
    base_path: str = ""
) -> Optional[BenchmarkInstance]:
    """Load a single benchmark instance by name."""
    catalog = load_benchmark_catalog(catalog_path)
    
    for entry in catalog:
        if entry["name"] == name:
            instance_path = Path(base_path) / entry["path"] if base_path else Path(entry["path"])
            
            if not instance_path.exists():
                print(f"Warning: Instance file not found: {instance_path}")
                return None
            
            instance_matrix = load_instance_from_file(str(instance_path))
            
            optimum = entry.get("optimum")
            if optimum is None or optimum == "unknown" or optimum == "":
                optimum = None
            else:
                optimum = int(optimum)
            
            return BenchmarkInstance(
                name=entry["name"],
                n_jobs=int(entry["jobs"]),
                n_machines=int(entry["machines"]),
                optimum=optimum,
                instance=instance_matrix
            )
    
    return None


def list_available_sizes(catalog_path: str) -> List[tuple]:
    """Return list of (n_jobs, n_machines, count) for available instance sizes."""
    catalog = load_benchmark_catalog(catalog_path)
    
    sizes = {}
    for entry in catalog:
        key = (int(entry["jobs"]), int(entry["machines"]))
        sizes[key] = sizes.get(key, 0) + 1
    
    return [(j, m, c) for (j, m), c in sorted(sizes.items())]


# ============================================================
# Main - List available instances
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="JSSP Benchmark utilities")
    parser.add_argument("--catalog", type=str, default="instances.json")
    parser.add_argument("--list-sizes", action="store_true", help="List available instance sizes")
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--machines", type=int, default=None)
    parser.add_argument("--base-path", type=str, default="")
    
    args = parser.parse_args()
    
    if args.list_sizes:
        sizes = list_available_sizes(args.catalog)
        print(f"\nAvailable instance sizes in {args.catalog}:")
        print(f"{'Jobs':>6} {'Machines':>10} {'Count':>8}")
        print("-" * 26)
        for j, m, c in sizes:
            print(f"{j:>6} {m:>10} {c:>8}")
    
    elif args.jobs and args.machines:
        instances = get_instances_by_size(args.catalog, args.jobs, args.machines, args.base_path)
        print(f"\nInstances of size {args.jobs}x{args.machines}:")
        for inst in instances:
            print(f"  {inst}")
    
    else:
        print("Use --list-sizes to see available sizes")
        print("Use --jobs N --machines M to list instances of that size")