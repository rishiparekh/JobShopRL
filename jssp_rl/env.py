import gymnasium as gym
from gymnasium import spaces
from .utils import generate_instance
from .jssp_state import JobState
import numpy as np


def make_env(n_jobs: int, n_machines: int, seed: int = None, instance: np.ndarray = None):
    """
    Create a JSSPEnv wrapped with ActionMasker for MaskablePPO.
    
    Args:
        n_jobs: Number of jobs
        n_machines: Number of machines
        seed: Random seed for instance generation (ignored if instance provided)
        instance: Pre-defined instance array (optional)
    
    Returns:
        ActionMasker wrapped environment
    """
    from sb3_contrib.common.wrappers import ActionMasker
    
    def mask_fn(env):
        return env.state.get_valid_actions()
    
    env = JSSPEnv(n_jobs=n_jobs, n_machines=n_machines, seed=seed, instance=instance)
    return ActionMasker(env, mask_fn)

class JSSPEnv(gym.Env):
    """
    Gymnasium environment for Job Shop Scheduling Problem.
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(self, 
                 n_jobs: int = 6,
                 n_machines: int = 6,
                 processing_range: tuple = (1, 40),
                 seed: int = None,
                 instance: np.ndarray = None):
        """
        Args:
            n_jobs: Number of jobs
            n_machines: Number of machines
            processing_range: (min, max) for processing times
            seed: Random seed for instance generation
            instance: Pre-defined instance (if None, generates random)
        """
        super().__init__()
        
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.processing_range = processing_range
        self.seed = seed
        
        # Generate or use provided instance
        if instance is not None:
            self.instance = instance
            self.n_jobs, self.n_machines, _ = instance.shape
        else:
            self.instance = generate_instance(
                n_jobs=n_jobs,
                n_machines=n_machines,
                processing_range=processing_range,
                seed=seed
            )
        
        # Create state tracker
        self.state = JobState(self.instance)
        
        # ===== Define Action Space =====
        # Action = select a job ID
        self.action_space = spaces.Discrete(self.n_jobs)
        
        # Compute observation size based on features
        self.obs_size = self._calculate_obs_size()
        
        # Observation is a dictionary with:
        # - "observation": the actual features

       
        self.observation_space = spaces.Box(
            low=0.0,           # Our features are normalized 0-1
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32
        )
                
        # For reward calculation
        self.previous_time = 0
        
    def _calculate_obs_size(self) -> int:
        """
        Calculate observation vector size.
        
        Per job (5 features):
            - next_op_idx (normalized)
            - remaining_ops (normalized)
            - remaining_time (normalized)
            - next_op_duration (normalized)
            - job_ready_time (normalized)
            
        Per machine (2 features):
            - machine_ready_time (normalized)
            - remaining_work (normalized)
            
        Global (2 features):
            - progress (fraction complete)
            - makespan_lower_bound (normalized)
        """
        return self.n_jobs * 5 + self.n_machines * 2 + 2
    
    def _get_observation(self) -> dict:
        """
        Build observation dictionary with features and action mask.
        """
        # Normalization factor (rough upper bound on times)
        max_time = self.n_jobs * self.n_machines * self.processing_range[1]
        
        obs = []
        
        # ===== Job Features =====
        for job_id in range(self.n_jobs):
            op_idx = self.state.job_op_idx[job_id]
            
            # Next operation index (normalized)
            obs.append(op_idx / self.n_machines)
            
            # Remaining operations (normalized)
            remaining_ops = self.n_machines - op_idx
            obs.append(remaining_ops / self.n_machines)
            
            # Remaining processing time for this job
            if op_idx < self.n_machines:
                remaining_time = np.sum(self.instance[job_id, op_idx:, 1])
            else:
                remaining_time = 0
            obs.append(remaining_time / max_time)
            
            # Next operation duration (0 if job complete)
            if op_idx < self.n_machines:
                next_duration = self.instance[job_id, op_idx, 1]
            else:
                next_duration = 0
            obs.append(next_duration / self.processing_range[1])
            
            # Job ready time (normalized)
            obs.append(self.state.job_ready_time[job_id] / max_time)
        
        # ===== Machine Features =====
        for machine_id in range(self.n_machines):
            # Machine ready time (normalized)
            obs.append(self.state.machine_ready_time[machine_id] / max_time)
            
            # Remaining work on this machine
            remaining_work = 0
            for job_id in range(self.n_jobs):
                for op_idx in range(self.state.job_op_idx[job_id], self.n_machines):
                    if self.instance[job_id, op_idx, 0] == machine_id:
                        remaining_work += self.instance[job_id, op_idx, 1]
            obs.append(remaining_work / max_time)
        
        # ===== Global Features =====
        # Progress: fraction of operations scheduled
        total_ops = self.n_jobs * self.n_machines
        scheduled_ops = np.sum(self.state.job_op_idx)
        obs.append(scheduled_ops / total_ops)
        
        # Simple lower bound: max of machine ready times
        lower_bound = np.max(self.state.machine_ready_time)
        obs.append(lower_bound / max_time)
        
        # Build observation dictionary
        observation = np.array(obs, dtype=np.float32)

        return observation
    
    def reset(self, seed=None, options=None):
        """
        Reset environment to initial state.
        
        Args:
            seed: Random seed (for Gymnasium compatibility)
            options: Additional options (optional)
                - "instance": provide a specific instance to use
                
        Returns:
            observation, info
        """
        super().reset(seed=seed)
        
        # Generate new instance or use provided one
        if options is not None and "instance" in options:
            self.instance = options["instance"]
            self.n_jobs, self.n_machines, _ = self.instance.shape
            self.state = JobState(self.instance)
        elif self.seed is None:
            # Generate new random instance each episode
            self.instance = generate_instance(
                n_jobs=self.n_jobs,
                n_machines=self.n_machines,
                processing_range=self.processing_range,
                seed=None  # Random
            )
            self.state = JobState(self.instance)
        
        # Reset state
        self.state.reset()
        self.previous_time = 0
        
        observation = self._get_observation()
        info = {"makespan": 0}
        
        return observation, info
    
    def step(self, action: int):
        """
        Execute one action.
        
        Args:
            action: Job ID to schedule next operation for
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Check if action is valid
        valid_actions = self.state.get_valid_actions()
        
        if not valid_actions[action]:
            # Invalid action — heavy penalty and episode ends
            # (Shouldn't happen if using action mask properly)
            return (
                self._get_observation(),
                -1000.0,  # Large penalty
                True,     # Terminated
                False,    # Not truncated
                {"makespan": self.state.get_makespan(), "invalid_action": True}
            )
        
        # Get time before action (for reward calculation)
        time_before = self.state.get_makespan()
        
        # Execute action
        start_time, end_time, machine_id = self.state.schedule_job(action)
        
        # Get time after action
        time_after = self.state.get_makespan()
        
        # Calculate reward (negative time increment)
        reward = -(time_after - time_before)
        
        # Check if done
        terminated = self.state.is_done()
        truncated = False
        
        # Build observation
        observation = self._get_observation()
        
        # Info dictionary
        info = {
            "makespan": self.state.get_makespan(),
            "scheduled": (action, start_time, end_time, machine_id)
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Simple text rendering of current state."""
        print(f"\n{'='*50}")
        print(f"JSSP State: {np.sum(self.state.job_op_idx)}/{self.n_jobs * self.n_machines} operations scheduled")
        print(f"Current makespan: {self.state.get_makespan()}")
        print(f"\nJob progress: {self.state.job_op_idx}")
        print(f"Job ready times: {self.state.job_ready_time}")
        print(f"Machine ready times: {self.state.machine_ready_time}")
        print(f"Valid actions: {np.where(self.state.get_valid_actions())[0]}")
        print(f"{'='*50}")
