#!/bin/bash
#SBATCH --job-name=mid0-avg100
#SBATCH --partition=all
#SBATCH --array=0-6
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40:1
#SBATCH --time=04:00:00
#SBATCH --output=/n/fs/goose/logs/mid0-avg100-%A_%a.out

set -euo pipefail
code_root=$(realpath "${MID0_CODE_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the code checkout or set MID0_CODE_ROOT}}")
cd /n/fs/goose
export SAE_PROJECT_ROOT=/n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Ranks 1–5, 7, and 8 from pdf-export/top10_overlay_mid_0.pdf.
features=(4228 1650 4554 4586 5094 2023 4338)
feature=${features[SLURM_ARRAY_TASK_ID]}
destination="figures/mid.0/feature_$feature"
overlays="feature-overlay/mid.0/feature_$feature"
if [[ -f "$destination/activation_overlay_settings.json" &&
      -f "$overlays/alpha_-7/activation_overlay.png" &&
      -f "$overlays/alpha_0/activation_overlay.png" &&
      -f "$overlays/alpha_1/activation_overlay.png" &&
      -f "$overlays/alpha_+7/activation_overlay.png" ]]; then
    exit 0
fi

checkpoint=sdxl-unbox/checkpoints/unet.mid_block.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final
if [[ ! -f "$destination/activation_maps.npz" || ! -f "$destination/activation_map_sweep_settings.json" ]]; then
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mid0-avg100.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
sweep="$scratch/feature_$feature"
mapfile -t seeds < <(seq 100 199)

PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps \
    el8403/conda-envs/goose/bin/python -u "$code_root/layers/mid0_stability/generate_sweep.py" \
    --block unet.mid_block.attentions.0 --checkpoint "$checkpoint" \
    --dataset sae-training/runs/face_parts_sae_001/test_extension \
    --feature "$feature" --seeds "${seeds[@]}" --alphas -7 0 1 7 \
    --output "$sweep"

PYTHONPATH="$code_root" /usr/local/anaconda3/2024.02/bin/python -u - "$sweep" "$destination" <<'PY'
import json
import shutil
import sys
from pathlib import Path

from average_faces.average_faces import export

sweep, destination = map(Path, sys.argv[1:])
settings_path = sweep / "settings.json"
settings = json.loads(settings_path.read_text())
overlay_cache = json.loads(Path("layers/runs/turbo_layer_depth_001/settings.json").read_text())
if settings["sae_weights_sha256"] != overlay_cache["sae_weight_sha256"][settings["block"]]:
    raise ValueError("Sweep checkpoint differs from the overlay report checkpoint")
if (Path(settings["source_dataset"]) / "images").resolve() != Path(overlay_cache["image_source"]):
    raise ValueError("Sweep portrait source differs from the overlay report portrait source")
if sorted(settings["seeds"]) != list(range(100, 200)):
    raise ValueError("Expected seeds 100 through 199")

destination.mkdir(parents=True, exist_ok=True)
maps = destination / "activation_maps.npz"
temporary_maps = destination / ".activation_maps.npz.tmp"
shutil.copyfile(sweep / maps.name, temporary_maps)
temporary_maps.replace(maps)

portraits = destination / "settings_100_seeds.json"
if not portraits.is_file():
    export(sweep, "mid.0", output_root=Path.cwd())
    portraits.write_text(settings_path.read_text())
temporary = destination / ".activation_map_sweep_settings.json.tmp"
settings["reference_pdf"] = "pdf-export/top10_overlay_mid_0.pdf"
temporary.write_text(json.dumps(settings, indent=2) + "\n")
temporary.replace(destination / "activation_map_sweep_settings.json")
PY
fi

PYTHONPATH="$code_root" /usr/local/anaconda3/2024.02/bin/python -u \
    "$code_root/feature-overlay/scripts/render_mid0_activation_overlays.py" "$destination" \
    --overlay-root /n/fs/goose/feature-overlay/mid.0
