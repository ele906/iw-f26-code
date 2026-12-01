"""Render 100-seed average faces and pretrained SAE activation overlays."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image

from generate_histograms import GROUPS

SEEDS = list(range(100))
CATEGORIES = [group.replace(" ", "_") for group, _, _ in GROUPS]
BLOCKS = {
    "up.0.0": "unet.up_blocks.0.attentions.0",
    "up.0.1": "unet.up_blocks.0.attentions.1",
    "mid.0": "unet.mid_block.attentions.0",
    "down.2.1": "unet.down_blocks.2.attentions.1",
}


def source_rows(workspace, image_dir):
    with (workspace / "backprop/manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = []
    for category in CATEGORIES:
        race, gender = category.rsplit("_", 1)
        group = sorted(
            (row for row in rows if row["race_prompt"] == race.replace("_", " ")
             and row["gender_prompt"] == gender),
            key=lambda row: int(row["seed"]),
        )
        expected = [f"images/{category}/seed{seed:03d}.png" for seed in SEEDS]
        paths = sorted((image_dir / category).glob("seed*.png"))
        if [row["image"] for row in group] != expected or [
            path.name for path in paths
        ] != [Path(path).name for path in expected] or [
            int(row["seed"]) for row in group
        ] != SEEDS:
            raise ValueError(f"Expected matching manifest and image seeds 000–099 for {category}")
        groups.append(group)
    return groups


def average_portraits(image_dir, groups, output):
    output.mkdir(parents=True, exist_ok=True)
    faces = []
    for category, rows in zip(CATEGORIES, groups):
        total = np.zeros((512, 512, 3), dtype=np.float64)
        for row in rows:
            with Image.open(image_dir.parent / row["image"]) as image:
                total += np.asarray(image.convert("RGB"), dtype=np.float64)
        face = Image.fromarray(np.rint(total / len(rows)).astype(np.uint8))
        face.save(output / f"{category}.png")
        faces.append(face)
    return faces


def capture_means(workspace, image_dir, groups, features, layer):
    import torch
    from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler

    sys.path.insert(0, str(workspace / "sdxl-unbox"))
    from SAE import SparseAutoencoder
    from SDLens import HookedStableDiffusionXLPipeline

    block = BLOCKS[layer]
    settings = json.loads((workspace / "backprop/generation_settings.json").read_text())
    checkpoint = workspace / "sdxl-unbox/checkpoints" / f"{block}_k10_hidden5120_auxk256_bs4096_lr0.0001/final"
    load = dict(torch_dtype=torch.float16, cache_dir=str(workspace / "ReNO/hf_cache"),
                local_files_only=True)
    vae = AutoencoderKL.from_pretrained(settings["vae"], **load)
    pipe = HookedStableDiffusionXLPipeline.from_pretrained(
        settings["model"], vae=vae, variant="fp16", **load)
    pipe.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipe.pipe.scheduler.config, timestep_spacing=settings["timestep_spacing"])
    pipe.pipe.to("cuda")
    pipe.pipe.set_progress_bar_config(disable=True)
    sae = SparseAutoencoder.load_from_disk(str(checkpoint)).float().cuda().eval()
    means = []
    with torch.inference_mode():
        for category, rows in zip(CATEGORIES, groups):
            total = None
            for row in rows:
                seed = int(row["seed"])
                noise = torch.Generator("cuda").manual_seed(seed)
                scheduler = torch.Generator("cuda").manual_seed(seed)
                latents = torch.randn((1, 4, settings["height"] // 8, settings["width"] // 8),
                                      generator=noise, device="cuda", dtype=torch.float16)
                result, cache = pipe.run_with_cache(
                    prompt=row["prompt"], latents=latents, generator=scheduler,
                    num_inference_steps=settings["steps"], guidance_scale=settings["guidance_scale"],
                    height=settings["height"], width=settings["width"],
                    output_type="pil" if seed == 0 else "latent",
                    positions_to_cache=[block], save_input=True)
                if seed == 0:
                    with Image.open(image_dir.parent / row["image"]) as image:
                        original = np.asarray(image.convert("RGB"), dtype=np.float32)
                    replay = np.asarray(result.images[0], dtype=np.float32)
                    error = np.abs(replay - original).mean()
                    if error > 10:
                        raise ValueError(f"{category} baseline replay RGB error was {error:.3f}")
                residual = (cache["output"][block] - cache["input"][block])[0, -1]
                grid = sae.encode(residual.permute(1, 2, 0).float())[..., features].cpu().numpy()
                if not np.isfinite(grid).all():
                    raise ValueError(f"Invalid activation grid for {row['sample_id']}")
                if total is None:
                    total = grid.astype(np.float64)
                else:
                    total += grid
            means.append(total / len(rows))
            print(f"{category}: averaged {len(rows)} heatmaps", flush=True)
    return np.asarray(means, dtype=np.float32)


def load_means(path, features, layer):
    with np.load(path, allow_pickle=False) as archive:
        if "layer" in archive.files and archive["layer"].item() != layer:
            raise ValueError("The activation archive belongs to a different layer")
        if archive["seeds"].tolist() != SEEDS:
            raise ValueError("The activation archive must cover seeds 000–099")
        saved_categories = archive["categories"].tolist()
        saved_features = archive["features"].tolist()
        maps = archive["maps"]
    if maps.ndim != 4 or maps.shape[0] != len(saved_categories) or maps.shape[-1] != len(saved_features):
        raise ValueError("Expected maps indexed by category, height, width, and feature")
    if set(saved_categories) != set(CATEGORIES) or len(saved_categories) != len(CATEGORIES):
        raise ValueError("The activation archive must contain all 12 categories")
    selected = maps[[saved_categories.index(category) for category in CATEGORIES]]
    selected = selected[..., [saved_features.index(feature) for feature in features]]
    if not np.isfinite(selected).all():
        raise ValueError("The archive contains non-finite activations")
    return selected


def jet_rgb(values):
    return np.stack([np.clip(1.5 - np.abs(4 * values - center), 0, 1)
                     for center in (3, 2, 1)], axis=-1)


def render_feature(output, layer, rank, feature, faces, maps):
    folder = output / f"rank_{rank:02d}_feature_{feature}"
    folder.mkdir(parents=True, exist_ok=True)
    scale = max(float(maps.max()), 1e-8)
    norm = colors.Normalize(0, scale, clip=True)
    jet = ListedColormap(jet_rgb(np.linspace(0, 1, 256)), name="JET")
    fig = plt.figure(figsize=(16, 17), layout="constrained")
    sections = fig.subfigures(3, 1)
    for section, title in zip(sections, ("Average face", "Average heatmap", "Overlay")):
        section.suptitle(title, fontsize=15)
        grid_spec = section.add_gridspec(2, 7, width_ratios=[1] * 6 + [0.08])
        axes = np.array([[section.add_subplot(grid_spec[row, col]) for col in range(6)]
                         for row in range(2)])
        scale_axis = section.add_subplot(grid_spec[:, 6])
        for index, (axis, face, grid, (_, label, _)) in enumerate(zip(axes.flat, faces, maps, GROUPS)):
            if title == "Average face":
                axis.imshow(face)
            elif title == "Average heatmap":
                axis.imshow(grid, cmap=jet, norm=norm, interpolation="nearest")
            else:
                heat = Image.fromarray(np.uint8(jet_rgb(norm(grid)) * 255))
                heat = heat.resize(face.size, Image.Resampling.NEAREST)
                alpha = Image.fromarray(np.uint8((grid > 0) * 150))
                alpha = alpha.resize(face.size, Image.Resampling.NEAREST)
                overlay = Image.composite(heat, face, alpha)
                overlay.save(folder / f"{CATEGORIES[index]}.png")
                axis.imshow(overlay)
            if index < 6:
                axis.set_title(label.rsplit(" ", 1)[0], fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[0, 0].set_ylabel("Men")
        axes[1, 0].set_ylabel("Women")
        if title == "Average heatmap":
            section.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=jet), cax=scale_axis,
                             label="Mean SAE activation")
        else:
            scale_axis.set_axis_off()
    fig.suptitle(f"Feature {feature} (Rank {rank})", fontsize=18, fontweight="normal")
    fig.savefig(output / f"rank_{rank:02d}_feature_{feature}.png", dpi=150,
                metadata={"Title": f"pretrained {layer} feature {feature} (rank {rank})"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Workspace with source portraits and model files")
    parser.add_argument("--ranking", type=Path,
                        help="Pretrained ranking CSV from generate_histograms.py (default: top10_mean_sd_contrast.csv in the output directory)")
    parser.add_argument("--layer", choices=BLOCKS, default="up.0.0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mean-maps", type=Path, help="Reuse a matching 100-seed activation archive")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    ranking_path = args.ranking or args.output / "top10_mean_sd_contrast.csv"
    with ranking_path.open(newline="") as stream:
        ranking = list(csv.DictReader(stream))
    features = [int(row["feature"]) for row in ranking]
    if [int(row["rank"]) for row in ranking] != list(range(1, 11)) or len(set(features)) != 10:
        raise ValueError("Expected exactly 10 unique features in rank order")

    image_dir = workspace / "data/datasets/biased/images"
    groups = source_rows(workspace, image_dir)
    faces = average_portraits(image_dir, groups, args.output / "average-faces")
    if args.mean_maps:
        maps = load_means(args.mean_maps, features, args.layer)
    else:
        maps = capture_means(workspace, image_dir, groups, features, args.layer)
        np.savez_compressed(args.output / "mean_activation_maps.npz", maps=maps, features=features,
                            categories=CATEGORIES, seeds=SEEDS, layer=args.layer)
    for index, feature in enumerate(features):
        render_feature(args.output, args.layer, index + 1, feature, faces, maps[..., index])


if __name__ == "__main__":
    main()
