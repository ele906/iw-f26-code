"""Render signed mean SAE coefficients over the 100-seed mean RGB portraits."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from average_faces.average_faces import ALPHAS, categories


OVERLAY_ROOT = Path(__file__).resolve().parents[2] / "feature-overlay" / "mid.0"


def render(feature_dir, overlay_root=OVERLAY_ROOT):
    groups = categories()
    with np.load(feature_dir / "activation_maps.npz", allow_pickle=False) as archive:
        keys = archive["map_keys"].tolist()
        alphas = archive["multipliers"].tolist()
        scaled = archive["scaled_coefficient_maps"]
    expected = {f"{group}|{seed}" for group, _ in groups for seed in range(100, 200)}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected one activation map per category and seed")
    if set(alphas) != {alpha for alpha, _, _ in ALPHAS} or len(alphas) != len(ALPHAS):
        raise ValueError(f"Unexpected multipliers: {alphas}")
    if scaled.ndim != 4 or scaled.shape[:2] != (len(keys), len(alphas)) or not np.isfinite(scaled).all():
        raise ValueError(f"Invalid scaled coefficient maps: {scaled.shape}")

    key_groups = np.array([key.split("|")[0] for key in keys])
    means = np.stack([scaled[key_groups == group].mean(axis=0, dtype=np.float64) for group, _ in groups])
    scale = float(np.max(np.abs(means))) or 1.0
    norm = matplotlib.colors.Normalize(vmin=-scale, vmax=scale, clip=True)
    cmap = plt.get_cmap("RdBu_r")
    feature = feature_dir.name.removeprefix("feature_")
    output = overlay_root / feature_dir.name

    for alpha, _, label in ALPHAS:
        folder = feature_dir / f"alpha_{label}"
        overlay_folder = output / folder.name
        overlay_folder.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 6, figsize=(14, 5.6), layout="constrained")
        fig.suptitle(f"mid.0 · Feature {feature} · α = {alpha}")
        maps = means[:, alphas.index(alpha)]
        for axis, (group, title), values in zip(axes.flat, groups, maps, strict=True):
            with Image.open(folder / f"{group}.png") as source:
                portrait = source.convert("RGBA")
            rgba = cmap(norm(values), bytes=True)
            rgba[..., 3] = np.rint(np.abs(values) / scale * 210).astype(np.uint8)
            layer = Image.fromarray(rgba).resize(portrait.size, Image.Resampling.NEAREST)
            axis.imshow(Image.alpha_composite(portrait, layer))
            axis.set_title(title)
            axis.set_axis_off()
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                     shrink=0.75, label="SAE coefficient")
        temporary = overlay_folder / ".activation_overlay.tmp"
        fig.savefig(temporary, format="png", dpi=150, facecolor="white")
        plt.close(fig)
        temporary.replace(overlay_folder / "activation_overlay.png")

    temporary = feature_dir / ".activation_overlay_settings.json.tmp"
    temporary.write_text(json.dumps({
        "map": "scaled_coefficient_maps",
        "seeds": list(range(100, 200)),
        "alphas": alphas,
        "shared_symmetric_color_limit": scale,
        "overlay_directory": str(output),
    }, indent=2) + "\n")
    temporary.replace(feature_dir / "activation_overlay_settings.json")
    print(f"Saved four activation overlays in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_dir", type=Path)
    parser.add_argument("--overlay-root", type=Path, default=OVERLAY_ROOT)
    args = parser.parse_args()
    render(args.feature_dir, args.overlay_root)
