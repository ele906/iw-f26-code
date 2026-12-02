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

## mid.0 signed SAE coefficients

From the root of this checkout on the cluster, submit:

```sh
sbatch feature-overlay/scripts/average_mid0_100.sbatch
```

The Slurm array uses one L40 GPU per feature. It reads the model, SAE checkpoint, portrait dataset, and report metadata from `/n/fs/goose`. Set `MID0_CODE_ROOT` to the checkout path when submitting from a different directory.

Each feature's activation archive is saved at `/n/fs/goose/figures/mid.0/feature_<id>/activation_maps.npz`. The corresponding grids are saved at `/n/fs/goose/feature-overlay/mid.0/feature_<id>/alpha_<value>/activation_overlay.png`. Titles follow the format `mid.0 · Feature 4228 · α = 7`. Each grid uses the existing RGB portraits when available.
