import numpy as np

class JobState:
    """
    Tracks the current state of a JSSP scheduling process.
    
    This as a "simulator" that tracks:
    - Where each job is in its operation sequence
    - When each job will be ready for its next operation
    - When each machine will be free
    """
    
    def __init__(self, instance: np.ndarray):
        """
        Initialize state from a JSSP instance.
        
        Args:
            instance: np.ndarray of shape (n_jobs, n_machines, 2)
                      where instance[j, op, 0] = machine_id
                            instance[j, op, 1] = processing_time
        """
        self.instance = instance
        self.n_jobs, self.n_machines, _ = instance.shape
        
        # These will be initialized in reset()
        self.job_op_idx = None         # Which operation each job is up to
        self.job_ready_time = None     # When each job can start its next op
        self.machine_ready_time = None # When each machine becomes free
        
        # For tracking schedule (useful for visualization later)
        self.schedule = []  # List of (job_id, op_idx, machine, start, end)
        
        # Initialize
        self.reset()
        
    def reset(self):
        """Reset to initial state (nothing scheduled)"""
        
        # All jobs start at operation index 0 (their first operation)
        self.job_op_idx = np.zeros(self.n_jobs, dtype=np.int32)
        
        # All jobs are ready at time 0
        self.job_ready_time = np.zeros(self.n_jobs, dtype=np.int32)
        
        # All machines are free at time 0
        self.machine_ready_time = np.zeros(self.n_machines, dtype=np.int32)
        
        # Clear schedule history
        self.schedule = []
        
        return self  
    
    def get_valid_actions(self) -> np.ndarray:
        """
        Return boolean mask of valid actions.
        
        Action j is valid if job j still has unscheduled operations,
        i.e., job_op_idx[j] < n_machines.
        
        Returns:
            np.ndarray of shape (n_jobs,) with True for valid actions
        """
        return self.job_op_idx < self.n_machines
    
    def is_done(self) -> bool:
        """
        Check if all operations are scheduled.
        """
        return not np.any(self.get_valid_actions())
    
    def schedule_job(self, job_id: int) -> tuple:
        """
        Schedule the next operation of the given job.
        
        Args:
            job_id: Which job to schedule next operation for
            
        Returns:
            (start_time, end_time, machine_id) of the scheduled operation
        """
        # Get current operation index for this job
        op_idx = self.job_op_idx[job_id]
        
        # Get operation details from instance
        # instance[job_id, op_idx] = [machine_id, processing_time]
        machine_id = self.instance[job_id, op_idx, 0]
        duration = self.instance[job_id, op_idx, 1]
        
        # Calculate start time:

        start_time = max(
            self.job_ready_time[job_id],
            self.machine_ready_time[machine_id]
        )
        
        # Calculate end time
        end_time = start_time + duration
        
        # Update state:
        self.job_op_idx[job_id] += 1
        
        # Job is now busy until this operation ends
        self.job_ready_time[job_id] = end_time
        
        # Machine is now busy until this operation ends
        self.machine_ready_time[machine_id] = end_time
        
        # Record in schedule (for visualization)
        self.schedule.append((job_id, op_idx, machine_id, start_time, end_time))
        
        return start_time, end_time, machine_id
    
    def get_makespan(self) -> int:
        """
        Return current makespan (max of all completion times)
        """
        return int(np.max(self.machine_ready_time))
    
    def get_current_time(self) -> int:
        """
        Return the current time (minimum of when something can happen next).
        Useful for dense reward calculation.
        """
        if self.is_done():
            return self.get_makespan()
        
        # Current time is the earliest time any valid job can be scheduled
        valid = self.get_valid_actions()

        
        # For each valid job, when can its next operation start?
        earliest_starts = []
        for job_id in np.where(valid)[0]:
            op_idx = self.job_op_idx[job_id]
            machine_id = self.instance[job_id, op_idx, 0]
            start = max(self.job_ready_time[job_id], self.machine_ready_time[machine_id])
            earliest_starts.append(start)
        
        return min(earliest_starts)
    
    def get_schedule(self):
        """
        Return the schedule as a list of tuples.
        
        Returns:
            List of (job_id, op_idx, machine_id, start_time, end_time)
        """
        return self.schedule.copy()
