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

RACES = ("Black", "White", "East Asian", "Middle Eastern", "Indian", "Hispanic")
GENDERS = (("man", "men"), ("woman", "women"))


def load_sweep(sweep, reference, groups):
    settings = json.loads((sweep / "settings.json").read_text())
    for field in ("feature", "block", "sae_weights_sha256", "seeds", "source_dataset",
                  "alphas", "model", "vae", "steps", "scheduler", "prompt_template"):
        if settings[field] != reference[field]:
            raise ValueError(f"Sweep differs from the portrait run in {field}")

    with np.load(sweep / "activation_maps.npz") as archive:
        keys = archive["map_keys"].tolist()
        indexes = {key: i for i, key in enumerate(keys)}
        maps = archive["post_reencoded_maps"]
        alphas = archive["multipliers"].tolist()
        expected = {f"{group}|{seed}" for group in groups for seed in settings["seeds"]}
        if len(indexes) != len(keys) or set(indexes) != expected or set(alphas) != set(settings["alphas"]):
            raise ValueError("Activation archive does not match the portrait sweep")
        means = np.stack([maps[[indexes[f"{group}|{seed}"] for seed in settings["seeds"]]]
                          .mean(axis=0, dtype=np.float64) for group in groups], axis=1)
    return means, alphas, settings


def render(faces, output, sweep, mean_maps):
    reference = json.loads((faces / "settings_100_seeds.json").read_text())
    groups = [f"{race.lower().replace(' ', '_')}_{gender}"
              for gender, _ in GENDERS for race in RACES]
    if mean_maps is None:
        means, alphas, settings = load_sweep(sweep, reference, groups)
    else:
        settings = reference
        with np.load(mean_maps) as archive:
            means = archive["maps"]
            alphas = archive["alphas"].tolist()
            if archive["groups"].tolist() != groups or archive["seeds"].tolist() != settings["seeds"]:
                raise ValueError("Mean activation archive does not match the portraits")

    if (means.shape[:2] != (len(alphas), len(groups)) or means.ndim != 4
            or sorted(alphas) != [-7, 0, 1, 7]):
        raise ValueError("Expected one spatial activation map per alpha and category")
    if not np.isfinite(means).all() or (means < 0).any() or not means.max() > 0:
        raise ValueError("Invalid mean activation maps")

    output.mkdir(parents=True, exist_ok=True)
    norm = Normalize(0, float(means.max()))
    colors = plt.get_cmap("jet")
    labels = [f"{race} {plural}" for _, plural in GENDERS for race in RACES]
    for alpha, grids in zip(alphas, means):
        label = "+7" if alpha == 7 else str(alpha)
        folder = output / f"alpha_{label}"
        folder.mkdir(exist_ok=True)
        fig, axes = plt.subplots(2, 6, figsize=(14, 5.5), layout="constrained")
        fig.suptitle(f"down.2.1 · Feature 138 · α = {label} · 100 seeds per category")
        for axis, group, title, grid in zip(axes.flat, groups, labels, grids):
            with Image.open(faces / folder.name / f"{group}.png") as picture:
                portrait = picture.convert("RGB")
            heat = Image.fromarray(colors(norm(grid), bytes=True)[..., :3])
            opacity = Image.fromarray(np.where(grid > 0, 150, 0).astype(np.uint8))
            overlay = Image.composite(heat.resize(portrait.size, Image.Resampling.NEAREST),
                                      portrait, opacity.resize(portrait.size, Image.Resampling.NEAREST))
            overlay.save(folder / f"{group}.png")
            axis.imshow(overlay)
            axis.set_title(title, fontsize=10)
            axis.set_axis_off()
        fig.colorbar(ScalarMappable(norm=norm, cmap=colors), ax=axes,
                     label="Mean post-intervention SAE activation", shrink=0.85)
        fig.savefig(folder / "all_categories.png", dpi=150)
        plt.close(fig)
    np.savez_compressed(output / "mean_activation_maps.npz",
                        maps=means, alphas=alphas, groups=groups, seeds=settings["seeds"])
    (output / "settings.json").write_text(json.dumps({
        "sweep": settings, "portraits": str(faces),
        "source_array": "post_reencoded_maps", "color_scale": [0, norm.vmax],
        "aggregation": "Arithmetic mean of raw activation at each spatial cell over matching seeds",
    }, indent=2) + "\n")
    print(f"Exported {len(alphas)} grids and {len(alphas) * len(groups)} overlays to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=Path, required=True, help="Average portrait directory")
    parser.add_argument("--output", type=Path, required=True)
    input_source = parser.add_mutually_exclusive_group(required=True)
    input_source.add_argument("--sweep", type=Path, help="Sweep directory with raw activation maps")
    input_source.add_argument("--mean-maps", type=Path, help="Saved mean activation archive")
    args = parser.parse_args()
    render(args.faces, args.output, args.sweep, args.mean_maps)
