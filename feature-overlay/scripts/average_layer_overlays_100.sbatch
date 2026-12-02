#!/bin/bash
#SBATCH --job-name=top10-overlays
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40:1
#SBATCH --time=02:00:00
#SBATCH --output=/n/fs/goose/logs/top10-overlays-%A_%a.out

set -euo pipefail
code_root=$(realpath "${SLURM_SUBMIT_DIR:?Submit from the code checkout}")
layer=${1:?Specify mid.0, down.2.1, or up.0.0}
shift
features=("$@")
feature=${features[${SLURM_ARRAY_TASK_ID:-0}]:?Pass one feature ID per array index}
case "$layer" in
    mid.0)
        block=unet.mid_block.attentions.0
        checkpoint=sdxl-unbox/checkpoints/unet.mid_block.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final
        ;;
    down.2.1)
        block=unet.down_blocks.2.attentions.1
        checkpoint=sae-training/runs/face_sae_020/sae
        ;;
    up.0.0)
        block=unet.up_blocks.0.attentions.0
        checkpoint=up000_sae/training/sae
        ;;
    *)
        echo "Unsupported layer: $layer" >&2
        exit 2
        ;;
esac

cd /n/fs/goose
export SAE_PROJECT_ROOT=/n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

destination="feature-overlay/$layer/feature_$feature"
archive_root="feature-overlay/raw-sweeps/$layer"
sweep="$archive_root/feature_$feature"
if [[ -s "$sweep/settings.json" && -s "$sweep/activation_maps.npz" ]]; then
    if [[ -s "$destination/settings.json" && -s "$destination/mean_activation_maps.npz" &&
          -s "$destination/alpha_-7/all_categories.png" && -s "$destination/alpha_0/all_categories.png" &&
          -s "$destination/alpha_1/all_categories.png" && -s "$destination/alpha_+7/all_categories.png" ]]; then
        echo "Raw sweep and overlays already complete for $layer feature $feature"
        exit 0
    fi
    echo "Reusing $sweep"
else
    mkdir -p "$archive_root"
    staging=$(mktemp -d "$archive_root/.feature_${feature}.XXXXXX")
    mapfile -t seeds < <(seq 100 199)
    echo "Generating $layer feature $feature in $staging"

    PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps \
        el8403/conda-envs/goose/bin/python -u "$code_root/layers/mid0_stability/generate_sweep.py" \
        --block "$block" --checkpoint "$checkpoint" \
        --dataset sae-training/runs/face_parts_sae_001/test_extension \
        --feature "$feature" --seeds "${seeds[@]}" --alphas -7 0 1 7 \
        --output "$staging/feature_$feature"

    mv -T --no-clobber "$staging/feature_$feature" "$sweep"
    if [[ -d "$staging/feature_$feature" ]]; then
        echo "Raw sweep already exists at $sweep. Preserved this run at $staging/feature_$feature" >&2
        exit 1
    fi
    rmdir "$staging"
fi
sweep="/n/fs/goose/$sweep"

faces=()
archive="figures-average-faces/$layer/feature_$feature"
if [[ -f "$archive/settings_100_seeds.json" ]]; then
    faces=(--faces "$archive")
fi
PYTHONPATH="$code_root" /usr/local/anaconda3/2024.02/bin/python -u \
    "$code_root/feature-overlay/scripts/render_post_intervention_overlays.py" "$sweep" \
    --output-root /n/fs/goose --layer "$layer" "${faces[@]}"
