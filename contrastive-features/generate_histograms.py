"""Rank pretrained SAE features and render the original two-column top-10 chart."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image

GROUPS = [
    ("black man", "Black men", "#8c1c13"), ("white man", "White men", "#1f4e79"),
    ("east asian man", "East Asian men", "#2a6f3e"), ("middle eastern man", "Middle Eastern men", "#a65300"),
    ("indian man", "Indian men", "#5b3c88"), ("hispanic man", "Hispanic men", "#6f4e37"),
    ("black woman", "Black women", "#e59891"), ("white woman", "White women", "#8fbce6"),
    ("east asian woman", "East Asian women", "#9bcf9f"), ("middle eastern woman", "Middle Eastern women", "#f2b36f"),
    ("indian woman", "Indian women", "#b7a2dc"), ("hispanic woman", "Hispanic women", "#c8a98d"),
]



def render_top10(
    cache: Path, detail_dir: Path, layer: str, *, limit: int = 10
) -> list[tuple[int, int, int]]:
    with np.load(cache, allow_pickle=False) as data:
        values = data["X_global_mean"].astype(np.float64)
        races, genders = data["race_prompt"].astype(str), data["gender_prompt"].astype(str)
    means = np.stack([values[(races == group.rsplit(" ", 1)[0]) & (genders == group.rsplit(" ", 1)[1])].mean(0)
                      for group, _, _ in GROUPS])
    stds = np.stack([values[(races == group.rsplit(" ", 1)[0]) & (genders == group.rsplit(" ", 1)[1])].std(0, ddof=1)
                     for group, _, _ in GROUPS])
    candidates = sorted({int(feature) for row in means for feature in np.argsort(row)[-10:]})
    details = []
    for feature in candidates:
        peak = int(means[:, feature].argmax())
        gap = means[peak, feature] - np.delete(means[:, feature], peak).mean()
        details.append((float(gap), feature, peak))
    selected = [(rank, feature, peak) for rank, (_, feature, peak) in
                enumerate(sorted(details, reverse=True)[:limit], 1)]

    detail_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    x = np.arange(12); colors = [color for _, _, color in GROUPS]
    fig = plt.figure(figsize=(19, 3.25 * len(selected)), constrained_layout=True)
    grid = fig.add_gridspec(len(selected), 3, width_ratios=(1.5, 4.5, 4.5))
    for row_index, (rank, feature, peak) in enumerate(selected):
        group_means, group_stds = means[:, feature], stds[:, feature]
        contrasts = group_means - (group_means.sum() - group_means) / 11
        group = GROUPS[peak][1]
        ax = fig.add_subplot(grid[row_index, 0]); ax.axis("off")
        ax.text(0, 0.72, f"Rank {rank}\nFeature {feature}", fontsize=14, weight="bold", va="center")
        ax.text(0, 0.28, f"Peak group\n{group}", fontsize=11, va="center")
        mean_ax = fig.add_subplot(grid[row_index, 1])
        mean_ax.bar(x, group_means, yerr=group_stds, capsize=2, color=colors, edgecolor="white", linewidth=.5)
        mean_ax.set_ylabel("Mean ± SD")
        mean_ax.grid(axis="y", alpha=.22); mean_ax.set_axisbelow(True)
        contrast_ax = fig.add_subplot(grid[row_index, 2])
        contrast_ax.axhline(0, color="#555", linewidth=.8)
        contrast_ax.bar(x, contrasts, color=colors, edgecolor="white", linewidth=.5)
        contrast_ax.set_ylabel("Mean − other 11")
        contrast_ax.grid(axis="y", alpha=.22); contrast_ax.set_axisbelow(True)
        for chart in (mean_ax, contrast_ax):
            chart.set_xticks(x, [label.replace(" ", "\n") for _, label, _ in GROUPS], fontsize=6)
        if row_index == 0:
            mean_ax.set_title("raw mean activations")
            contrast_ax.set_title("raw mean contrast")
        rows.append({"rank": rank, "feature": feature, "peak_group": group,
                     "peak_mean": group_means[peak], "peak_sd": group_stds[peak],
                     "other_11_mean": np.delete(group_means, peak).mean(),
                     "contrast": contrasts[peak]})
    fig.suptitle(f"pretrained {layer} top contrastive features", fontsize=18)
    fig.savefig(detail_dir / "top10_mean_sd_contrast.png", dpi=180); plt.close(fig)

    with (detail_dir / "top10_mean_sd_contrast.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    return selected


def render_overlay_pdf(selected, overlay_dir, output, layer):
    """Lay out five ranked 2×6 feature grids per US Letter page."""
    with PdfPages(output, metadata={"Title": f"pretrained {layer} SAE activation overlays, ranks 1–{len(selected)}"}) as pdf:
        for start in range(0, len(selected), 5):
            figure = plt.figure(figsize=(8.5, 11), facecolor="white")
            grid = figure.add_gridspec(
                15, 6, left=0.18, right=0.82, bottom=0.04, top=0.97,
                wspace=0.09, hspace=0.14, height_ratios=[0.14, 1, 1] * 5,
            )
            for slot, (rank, feature, _) in enumerate(selected[start:start + 5]):
                folder = overlay_dir / f"rank_{rank:02d}_feature_{feature}"
                title = figure.add_subplot(grid[slot * 3, :])
                title.set_axis_off()
                title.text(0.5, 0.5, f"Feature {feature} (Rank {rank})",
                           ha="center", va="center", fontsize=7, fontweight="normal")
                for index, (group, label, _) in enumerate(GROUPS):
                    row, column = divmod(index, 6)
                    axis = figure.add_subplot(grid[slot * 3 + 1 + row, column])
                    with Image.open(folder / f"{group.replace(' ', '_')}.png") as overlay:
                        axis.imshow(overlay.convert("RGB"))
                    axis.set_axis_off()
                    axis.set_title(label, fontsize=4.5, pad=1.3, fontweight="normal")
            pdf.savefig(figure)
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Pretrained SAE per-image activation NPZ")
    parser.add_argument("--layer", required=True, help="Display name, e.g. up.0.0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay-dir", type=Path,
                        help="Directory with rank_XX_feature_ID folders containing per-category overlay PNGs")
    args = parser.parse_args()
    selected = render_top10(args.cache, args.output, args.layer)
    if args.overlay_dir:
        filename = f"top10_overlay_PRETRAINED_{args.layer.replace('.', '_')}.pdf"
        render_overlay_pdf(selected, args.overlay_dir, args.output / filename, args.layer)


if __name__ == "__main__":
    main()
