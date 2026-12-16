#!/bin/bash
#SBATCH --job-name=contamination
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=contamination_%j.log

set -euo pipefail
cd "$HOME/CS433-project-build-your-own-llm"
export PYTHONUNBUFFERED=1
python3 scripts/audit_contamination.py
