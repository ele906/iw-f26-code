#!/bin/bash
#SBATCH --job-name=up00-region-score
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/up00_segmentation/score-%j.out
set -euo pipefail
cd /n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=/n/fs/goose/experiments/mid0_sae_selectivity/deps
exec el8403/conda-envs/goose/bin/python -u experiments/up00_segmentation/score.py
