# Pretrained SAE contrastive features

The first script reproduces the original detailed chart. Each feature gets a category mean with within-category standard deviation and a contrast equal to that category's mean minus the mean of the other eleven categories. It writes the chart and the ranked CSV for the second script.

The overlay script defaults to the pretrained ranking CSV in the output directory. It averages the original RGB portraits and the raw SAE activation grids separately across seeds 000–099 in each category. It then renders one figure per ranked feature with three sections in order: average faces, average heatmaps, and overlays. Each section places men above women, with columns ordered Black, White, East Asian, Middle Eastern, Indian, and Hispanic. Heatmaps and overlays share a scale across all categories for that feature.

Run from this folder. Set `WORKSPACE` to the research checkout containing `layers`, `backprop`, `data`, `ReNO`, and `sdxl-unbox`.

```bash
python generate_histograms.py \
  --layer up.0.0 \
  --cache "$WORKSPACE/layers/runs/turbo_layer_depth_001/layer_unet_up_blocks_0_attentions_0.npz" \
  --output results/up.0.0

python generate_average_overlays.py \
  --workspace "$WORKSPACE" \
  --layer up.0.0 \
  --ranking results/up.0.0/top10_mean_sd_contrast.csv \
  --output results/up.0.0
```

Both scripts require NumPy, Matplotlib, and Pillow. Capturing activations also requires a CUDA GPU, PyTorch, Diffusers, the local SDXL Turbo and VAE weights, and the original pretrained SAE checkpoint. For rendering from a matching saved activation archive, pass `--mean-maps path/to/mean_activation_maps.npz`.

Pass `--overlay-dir /path/to/overlay-results` to `generate_histograms.py` to also write `top10_overlay_PRETRAINED_<layer>.pdf` with five features per US Letter page. The directory should contain `rank_01_feature_1088/black_man.png` and the other ranked per-category overlay PNGs.

## Feature 138 intervention grids

`generate_feature_138_alpha_grids.py` renders the down.2.1 feature 138 grids for α = +7, −7, 0, and 1. It averages post-intervention SAE activation cell by cell across the 100 matching seeds (100–199) and overlays each category's mean map on its averaged portrait. The four grids use a shared color scale and show zero activation without tint.

```bash
python generate_feature_138_alpha_grids.py \
  --faces "$WORKSPACE/figures/down.2.1/feature_138" \
  --mean-maps "$WORKSPACE/feature-overlay/down.2.1/feature_138/mean_activation_maps.npz" \
  --output results/down.2.1/feature_138
```

The portrait directory holds `settings_100_seeds.json` and the four `alpha_*` subdirectories with the 12 averaged portraits each. To recompute the means, replace `--mean-maps` with `--sweep /path/to/feature_138`, pointing to a matching replay directory containing `settings.json` and `activation_maps.npz`. The original replay used `layers/mid0_stability/generate_sweep.py` with the down.2.1 block, the `face_sae_020` checkpoint, and the `face_parts_sae_001/test_extension` dataset. Rendering requires NumPy, Matplotlib, and Pillow.
