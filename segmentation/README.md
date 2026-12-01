# up.0.0 segmentation galleries

`score.py` generates the raw-image and segmentation-overlay grids, including [feature 1088, seed 30](https://github.com/ele906/debiasing/blob/origin/experiments/up00_segmentation/report/feature_1088_seed30.jpg). It also writes paired region measurements and checkpoint provenance.

The scripts preserve the original experiment layout. To run them, place them in `experiments/up00_segmentation/` in a checkout of [debiasing](https://github.com/ele906/debiasing/tree/origin/experiments/up00_segmentation) that has the archived sweeps, mid.0 controls, FaceParsing configuration and checkpoints, and the up.0.0 SAE checkpoint. `score.sbatch` shows the CUDA and Python environment used for the original run and assumes the checkout is at `/n/fs/goose`. The scorer writes galleries to `report/` and caches class maps in `class_maps/` alongside the script.
