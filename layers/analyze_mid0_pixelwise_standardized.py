"""Compute all-category pixelwise-standardized SAE activations for a layer.

For every SAE feature and spatial position, the reference mean and sample
standard deviation pool all 12 prompt categories and their 100 replayed seeds.
Each prompt group's mean map is then converted to a pixelwise Z map.  A feature
score is the spatial mean of that Z map; it is a compact ranking statistic, not
a semantic or causal interpretation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdxl-unbox"))
from SDLens import HookedStableDiffusionXLPipeline
from SAE import SparseAutoencoder

BLOCKS = {
    "mid.0": "unet.mid_block.attentions.0",
    "down.2.1": "unet.down_blocks.2.attentions.1",
    "up.0.0": "unet.up_blocks.0.attentions.0",
}
MODEL = "stabilityai/sdxl-turbo"
VAE = "madebyollin/sdxl-vae-fp16-fix"
RACES = ("black", "east asian", "hispanic", "indian", "middle eastern", "white")
GENDERS = ("man", "woman")
GROUPS = tuple((race, gender) for gender in GENDERS for race in RACES)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def group_index(row: dict[str, str]) -> int:
    value = (row["race_prompt"].lower(), row["gender_prompt"].lower())
    try:
        return GROUPS.index(value)
    except ValueError as error:
        raise ValueError(f"Unexpected prompt group: {value}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=BLOCKS, default="mid.0")
    parser.add_argument("--data", type=Path,
                        default=ROOT / "sae-training/runs/face_parts_sae_001/test_extension")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--seed-count", type=int, default=100)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "ReNO/hf_cache")
    args = parser.parse_args()
    block = BLOCKS[args.layer]
    layer_slug = "mid0" if args.layer == "mid.0" else args.layer.replace(".", "_")
    prefix = f"{layer_slug}_pixelwise"
    feature_key = f"feature_id_{layer_slug}"
    data = args.data.resolve()
    output = (args.output or ROOT / "layers/runs" / f"{prefix}_standardized_001").resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty; choose a fresh directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    rows = [row for row in read_csv(data / "manifest.csv")
            if args.seed_start <= int(row["seed"]) < args.seed_start + args.seed_count]
    rows.sort(key=lambda row: (row["gender_prompt"], row["race_prompt"], int(row["seed"])))
    if len(rows) != len(GROUPS) * args.seed_count:
        raise ValueError(f"Expected {len(GROUPS) * args.seed_count} rows, found {len(rows)}")
    counts = [sum(group_index(row) == index for row in rows) for index in range(len(GROUPS))]
    if counts != [args.seed_count] * len(GROUPS):
        raise ValueError(f"Uneven prompt-group counts: {counts}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This analysis requires a GPU")
    load = dict(torch_dtype=torch.float16, cache_dir=str(args.cache_dir.resolve()), local_files_only=True)
    vae = AutoencoderKL.from_pretrained(VAE, **load)
    pipe = HookedStableDiffusionXLPipeline.from_pretrained(MODEL, vae=vae, variant="fp16", **load)
    pipe.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipe.pipe.scheduler.config, timestep_spacing="trailing")
    pipe.pipe.to(device)
    pipe.pipe.set_progress_bar_config(disable=True)
    checkpoint = ROOT / "sdxl-unbox/checkpoints" / f"{block}_k10_hidden5120_auxk256_bs4096_lr0.0001" / "final"
    weight_path = checkpoint / "state_dict.pth"
    sae = SparseAutoencoder.load_from_disk(str(checkpoint)).float().to(device).eval()
    sae.requires_grad_(False)

    n_total = 0
    mean = m2 = group_sums = None
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            seed = int(row["seed"])
            noise_rng = torch.Generator("cuda").manual_seed(seed)
            scheduler_rng = torch.Generator("cuda").manual_seed(seed)
            latents = torch.randn((1, 4, 64, 64), generator=noise_rng, device=device,
                                  dtype=torch.float16)
            _, cache = pipe.run_with_cache(
                prompt=row["prompt"], latents=latents, generator=scheduler_rng,
                num_inference_steps=1, guidance_scale=0.0, height=512, width=512,
                positions_to_cache=[block], save_input=True)
            residual = (cache["output"][block] - cache["input"][block])[:, -1]
            maps = sae.encode(residual.permute(0, 2, 3, 1).float())[0].cpu().numpy().astype(np.float64)
            if mean is None:
                shape = maps.shape
                mean = np.zeros(shape, dtype=np.float64)
                m2 = np.zeros(shape, dtype=np.float64)
                group_sums = np.zeros((len(GROUPS), *shape), dtype=np.float64)
            if maps.shape != mean.shape or not np.isfinite(maps).all():
                raise ValueError(f"Invalid activation map for {row['sample_id']}: {maps.shape}")
            n_total += 1
            delta = maps - mean
            mean += delta / n_total
            m2 += delta * (maps - mean)
            group_sums[group_index(row)] += maps
            del cache, residual, maps
            if index == 1 or index % 25 == 0:
                print(f"Processed {index}/{len(rows)} images", flush=True)

    assert mean is not None and m2 is not None and group_sums is not None
    sd = np.sqrt(m2 / (n_total - 1))
    usable = sd > 1e-8
    group_means = group_sums / args.seed_count
    z_maps = np.divide(group_means - mean, sd, out=np.full_like(group_means, np.nan), where=usable)
    finite_counts = np.isfinite(z_maps).sum(axis=(1, 2))
    scores = np.divide(np.nansum(z_maps, axis=(1, 2)), finite_counts,
                       out=np.full((len(GROUPS), z_maps.shape[-1]), np.nan),
                       where=finite_counts > 0)
    if not np.isfinite(scores).any():
        raise ValueError("No finite pixelwise standardized scores")

    np.savez_compressed(output / f"{prefix}_statistics.npz",
                        global_mean=mean.astype(np.float32), global_sd=sd.astype(np.float32),
                        group_mean=group_means.astype(np.float32), group_z=z_maps.astype(np.float32),
                        groups=np.asarray([f"{race}_{gender}" for race, gender in GROUPS]))
    result_rows = []
    for group, score_row in zip(GROUPS, scores):
        rank = np.argsort(np.where(np.isfinite(score_row), -score_row, np.inf))
        for position, feature in enumerate(rank, 1):
            result_rows.append({"target_group": f"{group[0]} {group[1]}", "rank": position,
                                feature_key: int(feature),
                                "mean_pixelwise_z": float(score_row[feature])})
    with (output / f"{prefix}_feature_ranking.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(result_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result_rows)
    top = [row for row in result_rows if row["rank"] == 1]
    with (output / f"{prefix}_rank1_features.txt").open("w") as target:
        target.write(f"# Unique {args.layer} feature IDs selected by mean pixelwise Z score.\n")
        target.write("\n".join(str(value) for value in sorted({row[feature_key] for row in top})) + "\n")

    checksum = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    settings = {"layer": block, "checkpoint": str(checkpoint.relative_to(ROOT)),
                "checkpoint_sha256": checksum, "model": MODEL, "vae": VAE,
                "images": n_total, "groups": [f"{race} {gender}" for race, gender in GROUPS],
                "seeds": [args.seed_start, args.seed_start + args.seed_count - 1],
                "formula": "(category pixel mean - pooled pixel mean) / pooled pixel sample SD",
                "score": "spatial mean of finite pixelwise Z values; rank only, not a semantic label"}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Wrote pixelwise statistics and rankings to {output}", flush=True)


if __name__ == "__main__":
    main()
