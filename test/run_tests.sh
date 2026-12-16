#!/bin/bash
#SBATCH --job-name=testing_dtwax   # Job name
#SBATCH --output=logs/%x_%j.out    # Stdout log (%x = job name, %j = job ID)
#SBATCH --error=logs/%x_%j.err     # Stderr log
#SBATCH -N 1                       # Total number of nodes requested
#SBATCH -n 1                       # Total number of mpi tasks requested
#SBATCH -t 00:30:00                # Run time (hh:mm:ss)
#SBATCH -p devel                   # Desired partition

# Submit from the test/ directory: sbatch run_tests.sh [arguments for run_tests.py]

# Stop at the first failing command, unset variable or failing pipeline stage.
set -euo pipefail

# uv creates the environment from pyproject.toml and uv.lock at the top of the
# repository if it does not exist yet, and refuses to run if the lock file is stale.
uv run --locked python run_tests.py "$@"
