# Feature activation overlays

## down.2.1 post-intervention activation

Run from the checkout root on the Goose cluster:

```sh
sbatch feature-overlay/scripts/average_down21_100.sbatch 138
```

The job uses the `face_sae_020` checkpoint and the face-parts test extension under `/n/fs/goose`. It runs seeds 100–199 for each of the 12 portrait categories at intervention strengths −7, 0, 1, and +7. The renderer uses the matching mean RGB portraits from `figures-average-faces/down.2.1` when archived, or uses or creates them under `figures/down.2.1`. It averages the raw `post_reencoded_maps` over the same seeds and uses a single jet color scale across all categories and strengths. Zero-valued cells are transparent, so an all-zero grid at one strength can still have a colorbar shared with other strengths.

For an existing sweep with `settings.json`, `activation_maps.npz`, and seed portraits under `images/` (or matching averaged portraits under the output root), render with NumPy, Matplotlib, and Pillow:

```sh
PYTHONPATH=. python feature-overlay/scripts/render_post_intervention_overlays.py \
  /path/to/feature_138 --output-root /path/to/output
```

Pass `--faces /path/to/averaged/feature_138` to use portraits from another directory with a matching `settings_100_seeds.json`. The 12-category grids and individual overlays are saved under `feature-overlay/down.2.1/feature_138/alpha_<value>/` inside the output root. The grid at α = −7 is `alpha_-7/all_categories.png`.

## Top-ten post-intervention overlays across layers

The same post-intervention renderer works for `mid.0`, `down.2.1`, and `up.0.0`. These commands submit the features that were missing from the three top-ten sets in `pdf-export/top10_overlay_*.pdf`:

```sh
sbatch --array=0-2 feature-overlay/scripts/average_layer_overlays_100.sbatch mid.0 1074 2361 509
sbatch --array=0-4 feature-overlay/scripts/average_layer_overlays_100.sbatch down.2.1 3725 1050 3722 2707 3459
sbatch --array=0-4 feature-overlay/scripts/average_layer_overlays_100.sbatch up.0.0 4063 3742 3103 93 2835
```

Each array index selects one feature ID from the argument list. Submit from the checkout root. The launcher selects the SAE checkpoint for the layer, reuses saved raw sweeps and skips features with complete raw data and overlay grids, and writes results under `/n/fs/goose/feature-overlay/<layer>/feature_<id>/alpha_<value>/`. New mean portraits are saved under `/n/fs/goose/figures/<layer>/feature_<id>/`. Job logs go to `/n/fs/goose/logs/top10-overlays-<job>_<index>.out`.

Raw sweeps are kept under `/n/fs/goose/feature-overlay/raw-sweeps/<layer>/feature_<id>/`. Each sweep contains 4,800 individual portraits under `images/`, the per-seed `activation_maps.npz`, metrics, visual-review rows, and settings. Interrupted sweeps remain in a hidden staging directory under the same layer directory. To render again without a GPU, pass the raw sweep directory to `render_post_intervention_overlays.py` with `--layer <layer>` and the desired output root.

## mid.0 signed SAE coefficients

From the root of this checkout on the cluster, submit:

```sh
sbatch feature-overlay/scripts/average_mid0_100.sbatch
```

The Slurm array uses one L40 GPU per feature. It reads the model, SAE checkpoint, portrait dataset, and report metadata from `/n/fs/goose`. Set `MID0_CODE_ROOT` to the checkout path when submitting from a different directory.

Each feature's activation archive is saved at `/n/fs/goose/figures/mid.0/feature_<id>/activation_maps.npz`. The corresponding grids are saved at `/n/fs/goose/feature-overlay/mid.0/feature_<id>/alpha_<value>/activation_overlay.png`. Titles follow the format `mid.0 · Feature 4228 · α = 7`. Each grid uses the existing RGB portraits when available.
