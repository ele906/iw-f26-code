"""Render seed-matched mean post-intervention activation on the average faces."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

from average_faces.average_faces import ALPHAS, categories, export


def render_grid(folder, layer, feature, alpha, peak):
    fig, axes = plt.subplots(2, 6, figsize=(14, 5.5), layout="constrained")
    fig.suptitle(f"{layer} · Feature {feature} · α = {int(alpha)}")
    for axis, (group, title) in zip(axes.flat, categories(), strict=True):
        with Image.open(folder / f"{group}.png") as picture:
            axis.imshow(picture)
        axis.set_title(title, fontsize=10)
        axis.set_axis_off()
    if peak > 0:
        fig.colorbar(ScalarMappable(norm=Normalize(0, peak), cmap="jet"), ax=axes,
                     label="Mean post-intervention SAE activation", shrink=0.85)
    temporary = folder / ".all_categories.tmp.png"
    try:
        fig.savefig(temporary, dpi=150)
        temporary.replace(folder / "all_categories.png")
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)


def render(sweep, *, output_root, layer="down.2.1", faces=None):
    portrait_dir = faces if faces is not None else output_root / "figures" / layer / sweep.name
    output = output_root / "feature-overlay" / layer / sweep.name
    sweep_settings = (sweep / "settings.json").read_text()
    settings = json.loads(sweep_settings)
    portrait_settings = portrait_dir / "settings_100_seeds.json"
    if not portrait_settings.exists():
        if faces is not None:
            raise FileNotFoundError(portrait_settings)
        if set(settings["alphas"]) != {alpha for alpha, _, _ in ALPHAS}:
            raise ValueError("Portrait export requires multipliers -7, 0, 1, and 7")
        export(sweep, layer, output_root=output_root)
        portrait_settings.write_text(sweep_settings)
    reference = json.loads(portrait_settings.read_text())
    for field in ("feature", "block", "sae_weights_sha256", "seeds", "source_dataset",
                  "alphas", "model", "vae", "steps", "scheduler", "prompt_template"):
        if settings[field] != reference[field]:
            raise ValueError(f"Sweep differs from the portrait run in {field}")

    groups = [group for group, _ in categories()]
    with np.load(sweep / "activation_maps.npz") as archive:
        keys = archive["map_keys"].tolist()
        indexes = {key: i for i, key in enumerate(keys)}
        maps = archive["post_reencoded_maps"]
        alphas = archive["multipliers"].tolist()
        expected = {f"{group}|{seed}" for group in groups for seed in settings["seeds"]}
        if (len(indexes) != len(keys) or set(indexes) != expected
                or len(alphas) != len(set(alphas)) or set(alphas) != set(settings["alphas"])
                or maps.ndim != 4 or maps.shape[:2] != (len(keys), len(alphas))):
            raise ValueError("Activation archive does not match the portrait sweep")
        means = np.stack([maps[[indexes[f"{group}|{seed}"] for seed in settings["seeds"]]]
                          .mean(axis=0, dtype=np.float64) for group in groups], axis=1)
    if not np.isfinite(means).all() or (means < 0).any():
        raise ValueError("Invalid mean activation maps")

    output.mkdir(parents=True, exist_ok=True)
    peak = float(means.max())
    norm = Normalize(0, peak if peak > 0 else 1)
    colors = plt.get_cmap("jet")
    labels = {value: label for value, _, label in ALPHAS}
    for alpha, grids in zip(alphas, means, strict=True):
        label = labels.get(alpha, str(alpha))
        folder = output / f"alpha_{label}"
        folder.mkdir(exist_ok=True)
        for group, grid in zip(groups, grids, strict=True):
            with Image.open(portrait_dir / folder.name / f"{group}.png") as picture:
                portrait = picture.convert("RGB")
            heat = Image.fromarray(colors(norm(grid), bytes=True)[..., :3])
            opacity = Image.fromarray(np.where(grid > 0, 150, 0).astype(np.uint8))
            overlay = Image.composite(heat.resize(portrait.size, Image.Resampling.NEAREST),
                                      portrait, opacity.resize(portrait.size, Image.Resampling.NEAREST))
            overlay.save(folder / f"{group}.png")
        render_grid(folder, layer, settings["feature"], alpha, peak)
    np.savez_compressed(output / "mean_activation_maps.npz",
                        maps=means, alphas=alphas, groups=groups, seeds=settings["seeds"])
    (output / "settings.json").write_text(json.dumps({
        "sweep": settings, "portraits": str(portrait_dir.resolve()),
        "source_array": "post_reencoded_maps", "color_scale": [0, peak],
        "aggregation": "Arithmetic mean of raw activation at each spatial cell over matching seeds",
    }, indent=2) + "\n")
    print(f"Exported {len(alphas)} grids and {len(alphas) * len(groups)} overlays to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="Directory containing settings.json and activation_maps.npz")
    parser.add_argument("--output-root", type=Path, required=True, help="Parent of figures/ and feature-overlay/")
    parser.add_argument("--layer", default="down.2.1")
    parser.add_argument("--faces", type=Path, help="Use an existing directory of averaged portraits")
    args = parser.parse_args()
    render(args.sweep, output_root=args.output_root, layer=args.layer, faces=args.faces)
