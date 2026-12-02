# mid.0 activation overlays

From the root of this checkout on the cluster, submit:

```sh
sbatch feature-overlay/scripts/average_mid0_100.sbatch
```

The Slurm array uses one L40 GPU per feature. It reads the model, SAE checkpoint, portrait dataset, and report metadata from `/n/fs/goose`. Set `MID0_CODE_ROOT` to the checkout path when submitting from a different directory.

Each feature's activation archive is saved at `/n/fs/goose/figures/mid.0/feature_<id>/activation_maps.npz`. The corresponding grids are saved at `/n/fs/goose/feature-overlay/mid.0/feature_<id>/alpha_<value>/activation_overlay.png`. Titles follow the format `mid.0 · Feature 4228 · α = 7`. Each grid uses the existing RGB portraits when available.
