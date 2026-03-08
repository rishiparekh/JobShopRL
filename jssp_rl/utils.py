
import numpy as np

def generate_instance(n_machines:int=10, n_jobs:int=10, processing_range:tuple=(1,40), seed:int=None) -> list:
    
    if seed:
        base_seed = seed
    else:
        base_seed = np.random.default_rng().integers(0, 10000)
    assignments = []
    for j_id in range(n_jobs):
        rng = np.random.default_rng( base_seed + j_id )
        machines_arr = np.arange(n_machines)
        rng.shuffle(machines_arr)
        processing_times = rng.integers( processing_range[0], processing_range[1] + 1, size=len(machines_arr))
        assignments.append( np.column_stack((machines_arr, processing_times)) )
    return np.array(assignments)

def print_instance(instance: np.ndarray) -> None:
    """Pretty print a JSSP instance"""
    n_jobs, n_machines, _ = instance.shape
    print(f"JSSP Instance: {n_jobs} jobs × {n_machines} machines\n")
    
    for job_id, job in enumerate(instance):
        ops = " -> ".join([f"M{int(m)}({int(p)})" for m, p in job])
        print(f"Job {job_id}: {ops}")

