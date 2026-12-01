"""Score the up.0.0 pilot with the pinned mid.0 FaceParsing pipeline."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFont

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
MID = ROOT / "experiments/mid0_sae_selectivity"
ARCHIVE = MID / "beard_all_features_20261117_021807_655293"
sys.path.insert(0, str(ARCHIVE / "config/code"))
from infer import helpers, predict

SEEDS = (30, 35, 39)
ALPHAS = (-7, 0, 1, 7)
GROUPS = tuple(f"{race}_{gender}" for race in
               ("black", "white", "east_asian", "middle_eastern", "indian", "hispanic")
               for gender in ("man", "woman"))
TARGETS = {1088: ("beard", "chin"), 4099: ("forehead", "headwear"),
           2261: ("headwear",), 4303: ("hair",), 4063: ("hair",), 3743: ("beard",)}
LABELS = dict(hair=13, beard=14, headwear=17, facewear=18)
COLORS = dict(hair=(35, 180, 245), beard=(205, 65, 215), headwear=(251, 142, 37),
              facewear=(245, 75, 65), forehead=(70, 235, 120), chin=(70, 235, 120), face=(70, 235, 120))
CHECKPOINT_HASH = "871cf2675d9bcb1b74c8e76779461f327efaf826fdcf7d4954cb5daa100080d0"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def mask_region(mask, name):
    if name in LABELS:
        return mask == LABELS[name]
    if name == "face":
        return np.isin(mask, range(1, 12))
    if name == "forehead":
        if not (np.any(mask == 5) and np.any(mask == 6)):
            return None
        ys, xs = np.where(np.isin(mask, (5, 6)))
        y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
        pad = .2 * (xs.max() - xs.min())
        return (mask == 1) & (y < np.median(ys)) & (x >= xs.min() - pad) & (x <= xs.max() + pad)
    ys, xs = np.where(mask == 11)
    if not len(xs):
        return None
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    half_width = max(int(xs.max() - xs.min()), 1)
    return ((mask == 1) & (y > ys.max()) & (np.abs(x - np.median(xs)) <= half_width))


def slug(alpha):
    return f"m{-alpha}" if alpha < 0 else f"p{alpha}"


def gallery_canvas(feature, tile, margin, header):
    width = margin + tile * len(GROUPS)
    sheet = Image.new("RGB", (width, header + 2 * tile * len(ALPHAS)), "white")
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.truetype("DejaVuSans.ttf", 44)
    group_font = ImageFont.truetype("DejaVuSans.ttf", 16)
    alpha_font = ImageFont.truetype("DejaVuSans.ttf", 21)
    title = f"up.0.0 Feature {feature}"
    if feature == 1088:
        title += " (Rank 1)"
    draw.text((width / 2, 34), title, font=title_font, fill="black", anchor="mm")
    for column, group in enumerate(GROUPS):
        race, gender = group.rsplit("_", 1)
        gender = {"man": "men", "woman": "women"}[gender]
        x = margin + (column + 0.5) * tile
        label = f"{race.replace('_', ' ').title()} {gender}"
        draw.text((x, header - 20), label, font=group_font, fill="black", anchor="mm")
    for pair, alpha in enumerate(ALPHAS):
        y = header + (2 * pair + 1) * tile
        draw.text((margin / 2, y), f"α = {alpha}", font=alpha_font, fill="black", anchor="mm")
    return sheet


def main():
    out = RUN / "report"
    out.mkdir(exist_ok=True)
    mask_dir = RUN / "class_maps"
    mask_dir.mkdir(exist_ok=True)
    settings = json.loads((ARCHIVE / "config/experiment_config.json").read_text())
    for path, expected in zip(settings["checkpoint_paths"], settings["checkpoint_hashes"], strict=True):
        if digest(path) != expected:
            raise ValueError(f"Parser checkpoint changed: {path}")
    if digest(ROOT / "up000_sae/training/sae/state_dict.pth") != CHECKPOINT_HASH:
        raise ValueError("Unexpected up.0.0 SAE checkpoint")
    device = torch.device("cuda")
    model = helpers.load_model(Path(settings["parser_repo"]), device)
    archive_mid = ROOT / "layers/runs/mid0_sae_face_001/interventions"
    records = []
    for feature, targets in TARGETS.items():
        metrics = {}
        if feature == 3743:
            shard = RUN / "sweeps" / f"feature_{feature}"
            sweep_settings = json.loads((shard / "settings.json").read_text())
            if (sweep_settings["sae_weights_sha256"] != CHECKPOINT_HASH
                    or sweep_settings["block"] != "unet.up_blocks.0.attentions.0"):
                raise ValueError(f"Unexpected generation checkpoint for feature {feature}")
            with (shard / "metrics.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    group, seed, alpha = row["group"], int(row["seed"]), int(row["alpha"])
                    row["path"] = shard / "images" / group / f"seed{seed:03d}_alpha_{slug(alpha)}.png"
                    metrics[group, seed, alpha] = row
        else:
            existing = ROOT / "up000_sae"
            for mode, seeds in (("full", {30}), ("extension", {35, 39})):
                shard = existing / mode / f"feature_{feature}"
                provenance = json.loads((shard / "provenance.json").read_text())
                if (provenance["checkpoint_sha256"] != CHECKPOINT_HASH
                        or provenance["block"] != "unet.up_blocks.0.attentions.0"):
                    raise ValueError(f"Unexpected archived checkpoint for {feature}: {mode}")
                with (shard / "manifest.csv").open(newline="") as stream:
                    for row in csv.DictReader(stream):
                        seed, alpha = int(row["seed"]), int(row["alpha"])
                        if seed in seeds and alpha in ALPHAS:
                            row["path"] = existing / row["image"]
                            metrics[row["group"], seed, alpha] = row
        expected = {(group, seed, alpha) for group in GROUPS for seed in SEEDS for alpha in ALPHAS}
        if set(metrics) != expected:
            raise ValueError(f"Unexpected conditions for {feature}")
        for seed in SEEDS:
            tile, margin, header = 200, 120, 96
            sheet = gallery_canvas(feature, tile, margin, header)
            for column, group in enumerate(GROUPS):
                x = margin + column * tile
                images = {}
                for alpha in ALPHAS:
                    path = metrics[group, seed, alpha]["path"]
                    with Image.open(path) as source:
                        rgb = source.convert("RGB")
                    key = digest(path)
                    expected_hash = metrics[group, seed, alpha].get("image_sha256")
                    if expected_hash and key != expected_hash:
                        raise ValueError(f"Archived image hash mismatch: {path}")
                    cache = mask_dir / f"{key}.png"
                    if cache.is_file():
                        with Image.open(cache) as source:
                            mask = np.array(source)
                    else:
                        mask, _, _ = predict(model, rgb, device)
                        temp = cache.with_suffix(".tmp.png")
                        Image.fromarray(mask).save(temp)
                        temp.replace(cache)
                    images[alpha] = (rgb, mask, key)
                base_image, base_mask, _ = images[1]
                mid_run = "stability_top10_4243081" if seed == 30 else "stability_extra15_4243220"
                mid_control = archive_mid / mid_run / "feature_4228/images" / group / f"seed{seed:03d}_alpha_p1.png"
                with Image.open(mid_control) as reference:
                    if ImageChops.difference(base_image, reference.convert("RGB")).getbbox() is not None:
                        raise ValueError(f"Control mismatch: {feature}, {group}, seed {seed}")
                for pair, alpha in enumerate(ALPHAS):
                    rgb, mask, key = images[alpha]
                    metric = metrics[group, seed, alpha]
                    applied = float(metric["delta_fro_applied"])
                    if alpha == 1 or float(metric["pre_mean_activation"]) == 0:
                        if applied or ImageChops.difference(rgb, base_image).getbbox() is not None:
                            raise ValueError(f"No-op mismatch: {feature}, {group}, {seed}, {alpha}")
                    y = header + pair * tile * 2
                    pixels = np.array(rgb)
                    for name in targets:
                        selected, original = mask_region(mask, name), mask_region(base_mask, name)
                        if selected is not None:
                            pixels[selected] = (0.5 * pixels[selected] + 0.5 * np.array(COLORS[name])).astype(np.uint8)
                        edited = int(selected.sum()) if selected is not None else None
                        baseline = int(original.sum()) if original is not None else None
                        change = 100 * (edited - baseline) / 512**2 if None not in (edited, baseline) else None
                        beard_face_delta = None
                        if name == "beard":
                            facial = [*range(1, 12), 14]
                            denominator = int(np.isin(mask, facial).sum())
                            baseline_denominator = int(np.isin(base_mask, facial).sum())
                            if denominator and baseline_denominator:
                                beard_face_delta = 100 * (edited / denominator - baseline / baseline_denominator)
                        records.append(dict(feature=feature, region=name, group=group, seed=seed, alpha=alpha,
                                            applied_l2=applied, baseline_pixels=baseline, edited_pixels=edited,
                                            delta_image_pp=change, delta_beard_face_pp=beard_face_delta,
                                            image_sha256=key))
                    sheet.paste(rgb.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
                    sheet.paste(Image.fromarray(pixels).resize((tile, tile), Image.Resampling.LANCZOS),
                                (x, y + tile))
            sheet.save(out / f"feature_{feature}_seed{seed}.jpg", quality=90)
        print(f"Completed feature {feature}", flush=True)
    with (out / "paired_regions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "provenance.json").write_text(json.dumps({
        "layer": "unet.up_blocks.0.attentions.0", "sae_sha256": CHECKPOINT_HASH,
        "parser_checkpoint_hashes": settings["checkpoint_hashes"], "seeds": SEEDS, "alphas": ALPHAS,
        "matched_mid0_alpha1": True,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
