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
