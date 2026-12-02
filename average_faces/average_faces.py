"""Export mean RGB portraits for each category and intervention strength."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RACES = ("Black", "White", "East Asian", "Middle Eastern", "Indian", "Hispanic")
GENDERS = (("man", "men"), ("woman", "women"))
ALPHAS = ((7, "p7", "+7"), (-7, "m7", "-7"), (0, "p0", "0"), (1, "p1", "1"))


def average(paths):
    total = None
    for path in paths:
        with Image.open(path) as source:
            pixels = np.asarray(source.convert("RGB"))
        if total is None:
            total = pixels.astype(np.float64)
        else:
            if pixels.shape != total.shape:
                raise ValueError(f"Portrait dimensions differ at {path}")
            total += pixels
    return Image.fromarray(np.rint(total / len(paths)).astype(np.uint8))


def categories():
    return [
        (f"{race.lower().replace(' ', '_')}_{gender}", f"{race} {plural}")
        for gender, plural in GENDERS for race in RACES
    ]


def render_grid(folder, layer, feature, label):
    if layer == "donw.2.1":  # Accept the misspelling in previously submitted jobs.
        layer = "down.2.1"
    fig, axes = plt.subplots(2, 6, figsize=(13.5, 5.35), layout="constrained")
    fig.suptitle(f"{layer} · Feature {feature} · α = {int(label)}", fontsize=16)
    for axis, (group, category_title) in zip(axes.flat, categories(), strict=True):
        with Image.open(folder / f"{group}.png") as portrait:
            axis.imshow(portrait)
        axis.set_axis_off()
        axis.set_title(category_title, fontsize=11)
    fig.savefig(folder / "all_categories.png", dpi=150, facecolor="white")
    plt.close(fig)


def export(sweep, layer="down.2.1", *, output_root=ROOT):
    groups = categories()
    sources = {}
    expected_seeds = None
    for _, slug, _ in ALPHAS:
        for group, _ in groups:
            paths = sorted((sweep / "images" / group).glob(f"seed*_alpha_{slug}.png"))
            seeds = [path.name.split("_alpha_")[0] for path in paths]
            if not seeds or (expected_seeds is not None and seeds != expected_seeds):
                raise ValueError(f"Missing or mismatched seeds in {sweep}: {group}, {slug}")
            expected_seeds = seeds
            sources[group, slug] = paths

    feature = sweep.name.removeprefix("feature_")
    for _, slug, label in ALPHAS:
        folder = output_root / "figures" / layer / f"feature_{feature}" / f"alpha_{label}"
        folder.mkdir(parents=True, exist_ok=True)
        for group, _ in groups:
            average(sources[group, slug]).save(folder / f"{group}.png")
        render_grid(folder, layer, feature, label)
    print(f"Feature {feature}: averaged {len(expected_seeds)} seeds per category")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweeps", nargs="+", type=Path)
    parser.add_argument("--layer", default="down.2.1", help="Layer name for figure titles and output paths")
    args = parser.parse_args()
    for sweep in args.sweeps:
        export(sweep, args.layer)
