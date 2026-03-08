# JSSP Reinforcement Learning Solver

A reinforcement learning-based solver for the **Job Shop Scheduling Problem (JSSP)** using Proximal Policy Optimization (PPO). This project allows you to train an RL agent, evaluate it against classical dispatching rules (FIFO, SPT, etc.), and visualize schedules as Gantt charts.

---

## Table of Contents

- [What Is This Project?](#what-is-this-project)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Project](#running-the-project)
  - [Step 1 — Train a Model](#step-1--train-a-model)
  - [Step 2 — Evaluate a Model](#step-2--evaluate-a-model)
  - [Step 3 — Plot Gantt Charts](#step-3--plot-gantt-charts)
- [Common Workflows](#common-workflows)
- [All Arguments Reference](#all-arguments-reference)
  - [demo.py Arguments](#demopy-arguments)
  - [plot.py Arguments](#plotpy-arguments)
- [Output Files](#output-files)

---

## What Is This Project?

The **Job Shop Scheduling Problem (JSSP)** is a classic combinatorial optimization challenge: given a set of jobs (each with a fixed sequence of operations) and a set of machines, find a schedule that minimizes the total completion time (called the **makespan**).

This project trains a PPO agent (via `stable-baselines3` and `sb3-contrib`) to solve JSSP instances and compares its performance against classical dispatching heuristics like FIFO and SPT. You can also evaluate on standard benchmark instances and visualize the resulting schedules as Gantt charts.

---

## Project Structure

```
demo_repo/
├── demo.py              # Main entrypoint: train & evaluate models
├── plot.py              # Plotting: generate Gantt chart visualizations
├── instances.json       # Catalog of benchmark JSSP instances
├── models/              # Saved trained models (.zip files)
├── results/             # Output JSON files from evaluations
└── jssp_rl/             # Core library
    ├── env.py           # Gymnasium environment for JSSP
    ├── train_ppo.py     # PPO training logic
    ├── evaluation.py    # Evaluation utilities
    ├── benchmark.py     # Benchmark instance loader
    ├── dispatching_rules.py  # Heuristics (FIFO, SPT, etc.)
    ├── jssp_state.py    # Internal state representation
    └── utils.py         # Helper utilities
```

---

## Prerequisites

- **Python 3.9+**
- **pip**

> If you are on Windows using WSL, make sure you are running all commands inside your WSL terminal (not PowerShell or CMD).

---

## Installation

**1. Clone or download the repository and navigate into it:**

```bash
cd demo_repo
```

**2. (Recommended) Create and activate a virtual environment:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install all required dependencies:**

```bash
pip install stable-baselines3 sb3-contrib gymnasium numpy matplotlib
```

> **Note:** If you plan to use GPU acceleration, also install `torch` with the appropriate CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Running the Project

### Step 1 — Train a Model

Use `demo.py` to train a PPO agent on a JSSP instance of your chosen size. The `--jobs` and `--machines` flags are always required.

**Train a 6×6 model (6 jobs, 6 machines):**

```bash
python demo.py --jobs 6 --machines 6 --train
```

The trained model will be saved to `models/ppo_jssp_6x6.zip` by default.

**Train with more timesteps for better performance:**

```bash
python demo.py --jobs 6 --machines 6 --train --timesteps 1000000
```

**Train a larger 10×10 problem:**

```bash
python demo.py --jobs 10 --machines 10 --train --timesteps 1000000
```

> Training time depends on problem size and timesteps. A 6×6 model with 500,000 timesteps typically takes **a few minutes** on a modern CPU.

---

### Step 2 — Evaluate a Model

After training, evaluate your model on random instances or standard benchmarks.

**Evaluate on random instances (100 episodes by default):**

```bash
python demo.py --jobs 6 --machines 6 --model models/ppo_jssp_6x6.zip --eval-random
```

**Evaluate on benchmark instances** (uses `instances.json`):

```bash
python demo.py --jobs 6 --machines 6 --model models/ppo_jssp_6x6.zip --eval-benchmark
```

**Run the full pipeline — train and evaluate everything at once:**

```bash
python demo.py --jobs 6 --machines 6 --train --eval-random --eval-benchmark
```

Results are saved as JSON files in the `results/` folder:
- `results/random_6x6_results.json`
- `results/benchmark_6x6_results.json`

**Evaluate dispatching heuristics only (no model needed):**

```bash
python demo.py --jobs 6 --machines 6 --eval-random --eval-benchmark
```

---

### Step 3 — Plot Gantt Charts

Use `plot.py` to visualize schedules for benchmark instances as Gantt charts.

**Plot from a saved results file** (recommended — no re-evaluation needed):

```bash
python plot.py --results results/benchmark_6x6_results.json --instance ft06
```

**Plot only specific methods** (e.g., PPO vs FIFO):

```bash
python plot.py --results results/benchmark_6x6_results.json --instance ft06 --methods PPO FIFO
```

**Save plots to a directory** instead of just displaying them:

```bash
python plot.py --results results/benchmark_6x6_results.json --instance ft06 --save-dir plots/
```

**Plot directly by running a live evaluation** (no saved results file needed):

```bash
python plot.py --jobs 6 --machines 6 --model models/ppo_jssp_6x6.zip --instance ft06
```

> To see available instance names, check `instances.json` or run a benchmark evaluation first — the output will list all found instances.

---

## Common Workflows

| Goal | Command |
|------|---------|
| Train a 6×6 model | `python demo.py --jobs 6 --machines 6 --train` |
| Full pipeline (train + eval) | `python demo.py --jobs 6 --machines 6 --train --eval-random --eval-benchmark` |
| Evaluate existing model | `python demo.py --jobs 6 --machines 6 --model models/ppo_jssp_6x6.zip --eval-benchmark` |
| Compare heuristics only | `python demo.py --jobs 6 --machines 6 --eval-random --eval-benchmark` |
| Plot a Gantt chart | `python plot.py --results results/benchmark_6x6_results.json --instance ft06` |
| Save plots to disk | `python plot.py --results results/benchmark_6x6_results.json --instance ft06 --save-dir plots/` |

---

## All Arguments Reference

### `demo.py` Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--jobs` *(required)* | — | Number of jobs in the problem |
| `--machines` *(required)* | — | Number of machines in the problem |
| `--train` | off | Train a new PPO model |
| `--timesteps` | 500,000 | Number of training timesteps |
| `--envs` | 8 | Number of parallel training environments |
| `--seed` | 42 | Random seed for reproducibility |
| `--model` | None | Path to an existing model file (`.zip`) |
| `--eval-random` | off | Evaluate on randomly generated instances |
| `--eval-benchmark` | off | Evaluate on benchmark instances |
| `--episodes` | 100 | Number of random episodes for evaluation |
| `--catalog` | `instances.json` | Path to the benchmark catalog file |
| `--base-path` | `""` | Base path prefix for instance files |
| `--output-dir` | `results` | Directory to save output JSON files |
| `--no-schedules` | off | Skip saving schedules in results (smaller files) |

### `plot.py` Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--results` | — | Path to a saved results JSON file |
| `--instance` *(required)* | — | Name of the benchmark instance to plot (e.g. `ft06`) |
| `--methods` | all | Which methods to plot (e.g. `PPO FIFO SPT`) |
| `--save-dir` | None | Directory to save plot images (`.png`) |
| `--jobs` | — | Number of jobs (for direct live evaluation mode) |
| `--machines` | — | Number of machines (for direct live evaluation mode) |
| `--model` | — | Path to model (for direct live evaluation mode) |
| `--catalog` | `instances.json` | Benchmark catalog (for direct live evaluation mode) |
| `--base-path` | `""` | Base path for instance files (live evaluation mode) |

---

## Output Files

| File | Description |
|------|-------------|
| `models/ppo_jssp_NxM.zip` | Saved trained PPO model |
| `results/random_NxM_results.json` | Results from random instance evaluation |
| `results/benchmark_NxM_results.json` | Results from benchmark evaluation, including full schedules |
| `plots/<instance>_<method>.png` | Gantt chart images (if `--save-dir` is used) |
