"""
Job Shop Scheduling with Reinforcement Learning Package
"""

# Core components
from .jssp_state import JobState
from .utils import generate_instance, print_instance
from .env import JSSPEnv, make_env


# Dispatching rules
from .dispatching_rules import (
    run_episode,
    random_rule,
    spt_rule,
    lpt_rule,
    srpt_rule,
    lrpt_rule,
    fifo_rule,
    DISPATCHING_RULES,
)


# Benchmark utilities
from .benchmark import (
    BenchmarkInstance,
    load_instance_from_file,
    load_benchmark_catalog,
    get_instances_by_size,
    get_instance_by_name,
    list_available_sizes,
)

# Evaluation
from .evaluation import (
    # Data classes
    ScheduleResult,
    AggregateStats,
    # Core functions
    run_dispatching_rule,
    run_model,
    evaluate_instance,
    evaluate_random_instances,
    evaluate_benchmark_instances,
    # Reporting
    print_random_summary,
    print_benchmark_summary,
    # Backward compatible
    evaluate,
    compare_with_baselines,
    evaluate_rules,
)

# Training
from .train_ppo import train, MakespanCallback


__all__ = [
    # Core
    'JobState',
    'JSSPEnv',
    'make_env',
    'generate_instance',
    'print_instance',
    
    # Dispatching rules
    'run_episode',
    'random_rule',
    'spt_rule',
    'lpt_rule',
    'srpt_rule',
    'lrpt_rule',
    'fifo_rule',
    'DISPATCHING_RULES',
    
    # Benchmark
    'BenchmarkInstance',
    'load_instance_from_file',
    'load_benchmark_catalog',
    'get_instances_by_size',
    'get_instance_by_name',
    'list_available_sizes',
    
    # Evaluation
    'ScheduleResult',
    'AggregateStats',
    'run_dispatching_rule',
    'run_model',
    'evaluate_instance',
    'evaluate_random_instances',
    'evaluate_benchmark_instances',
    'print_random_summary',
    'print_benchmark_summary',
    'evaluate',
    'compare_with_baselines',
    'evaluate_rules',
    
    # Training
    'train',
    'MakespanCallback',
]