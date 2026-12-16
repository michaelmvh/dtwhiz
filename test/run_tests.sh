#!/bin/bash
#SBATCH --job-name=testing_dtwax   # Job name
#SBATCH --output=logs/%x_%j.out    # Stdout log (%x = job name, %j = job ID)
#SBATCH --error=logs/%x_%j.err     # Stderr log
#SBATCH -N 1                       # Total number of nodes requested
#SBATCH -n 1                       # Total number of mpi tasks requested
#SBATCH -t 00:30:00                # Run time (hh:mm:ss)
#SBATCH -p devel                   # Desired partition

# Stop at the first failing command, so a failed activation cannot run the tests with the wrong Python.
set -eo pipefail

# The virtual environment only exists on the cluster, so shellcheck cannot follow it.
# shellcheck source=/dev/null
source ~/py3_env/bin/activate

# Unset variables become errors only from here on: older activate scripts read unset variables.
set -u

python run_tests.py
