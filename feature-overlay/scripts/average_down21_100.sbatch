#!/bin/bash
#SBATCH --job-name=down21-overlay
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40:1
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/logs/down21-overlay-%j.out

set -euo pipefail
code_root=$(realpath "${SLURM_SUBMIT_DIR:?Submit from the code checkout}")
feature=${1:-138}
exec bash "$code_root/feature-overlay/scripts/average_layer_overlays_100.sbatch" down.2.1 "$feature"
