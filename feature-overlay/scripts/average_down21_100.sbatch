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
cd /n/fs/goose
export SAE_PROJECT_ROOT=/n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/down21-overlay.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
sweep="$scratch/feature_$feature"
mapfile -t seeds < <(seq 100 199)

PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps \
    el8403/conda-envs/goose/bin/python -u "$code_root/layers/mid0_stability/generate_sweep.py" \
    --block unet.down_blocks.2.attentions.1 --checkpoint sae-training/runs/face_sae_020/sae \
    --dataset sae-training/runs/face_parts_sae_001/test_extension \
    --feature "$feature" --seeds "${seeds[@]}" --alphas -7 0 1 7 --output "$sweep"

faces=()
archive="figures-average-faces/down.2.1/feature_$feature"
if [[ -f "$archive/settings_100_seeds.json" ]]; then
    faces=(--faces "$archive")
fi
PYTHONPATH="$code_root" /usr/local/anaconda3/2024.02/bin/python -u \
    "$code_root/feature-overlay/scripts/render_post_intervention_overlays.py" "$sweep" \
    --output-root /n/fs/goose "${faces[@]}"
