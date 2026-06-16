"""
Evaluate Dice overlap for OASIS 2D registration when segmentation labels exist.

Dice is not an image-intensity metric. It measures anatomical label overlap:

    moving segmentation --warp with predicted displacement--> warped segmentation
    Dice(warped moving segmentation, fixed segmentation)

This script requires segmentation label files paired with each image, for example:

    data/OASIS_OAS1_0001_MR1/slice_norm.nii.gz
    data/OASIS_OAS1_0001_MR1/slice_seg4.nii.gz

If your dataset uses another label filename, pass --seg-name.

Example:

    python experiments/eval_oasis2d_dice.py \
      --data-root data \
      --runs-root outputs \
      --seg-name slice_seg4.nii.gz \
      --num-pairs 30 \
      --out-dir outputs/oasis2d_dice_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

import voxelmorph as vxm
from voxelmorph.py.utils import dice

try:
    from train_oasis2d import find_image_paths, load_images, ncc_loss_like_score, psnr, save_panel
    from eval_oasis2d_multipair import (
        build_model,
        displacement_jacobian_stats,
        load_run_config,
        sample_pair_indices,
    )
except ImportError:
    from experiments.train_oasis2d import (
        find_image_paths,
        load_images,
        ncc_loss_like_score,
        psnr,
        save_panel,
    )
    from experiments.eval_oasis2d_multipair import (
        build_model,
        displacement_jacobian_stats,
        load_run_config,
        sample_pair_indices,
    )


DEFAULT_RUNS = [
    "oasis2d_lam0001",
    "oasis2d_baseline_lam001",
    "oasis2d_lam01",
    "oasis2d_int7_lam001",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Dice overlap for OASIS 2D runs.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dirs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oasis2d_dice_eval"))
    parser.add_argument("--image-name", type=str, default="slice_norm.nii.gz")
    parser.add_argument("--seg-name", type=str, default="slice_seg4.nii.gz")
    parser.add_argument("--checkpoint", type=str, default="final.pt")
    parser.add_argument("--num-pairs", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--include-zero", action="store_true")
    parser.add_argument("--save-panels", type=int, default=3)
    return parser.parse_args()


def find_image_seg_pairs(
    data_root: Path,
    image_name: str,
    seg_name: str,
    max_images: int | None,
) -> list[tuple[Path, Path]]:
    image_paths = find_image_paths(data_root, image_name, max_images=None)
    pairs = [(path, path.with_name(seg_name)) for path in image_paths if path.with_name(seg_name).exists()]
    if max_images is not None:
        pairs = pairs[:max_images]
    return pairs


def load_seg_2d(path: Path, image_size: int | None) -> torch.Tensor:
    seg = nib.load(str(path)).get_fdata(dtype="float32")
    seg = torch.from_numpy(np.asarray(seg)).float().squeeze()
    if seg.ndim != 2:
        raise ValueError(f"Expected 2D segmentation after squeeze, got {tuple(seg.shape)}: {path}")
    seg = seg[None, None]
    if image_size is not None and tuple(seg.shape[-2:]) != (image_size, image_size):
        seg = F.interpolate(seg, size=(image_size, image_size), mode="nearest")
    return seg[0]


def load_segmentations(paths: list[Path], image_size: int | None) -> torch.Tensor:
    return torch.stack([load_seg_2d(path, image_size=image_size) for path in paths], dim=0)


def mean_dice(a: torch.Tensor, b: torch.Tensor, include_zero: bool) -> float:
    a_np = np.rint(a.detach().cpu().squeeze().numpy()).astype(np.int32)
    b_np = np.rint(b.detach().cpu().squeeze().numpy()).astype(np.int32)
    labels = np.union1d(np.unique(a_np), np.unique(b_np))
    if not include_zero:
        labels = labels[labels != 0]
    if labels.size == 0:
        return math.nan
    return float(np.mean(dice(a_np, b_np, labels=labels, include_zero=True)))


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    values = [value for value in values if not math.isnan(value)]
    if not values:
        return math.nan, math.nan
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def summarize(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    by_run: dict[str, list[dict[str, float | int | str]]] = {}
    for row in rows:
        by_run.setdefault(str(row["run"]), []).append(row)
    fields = [
        "dice_before",
        "dice_after",
        "mse_after",
        "ncc_after",
        "folding_rate",
    ]
    summary_rows: list[dict[str, float | int | str]] = []
    for run, group in by_run.items():
        item: dict[str, float | int | str] = {
            "run": run,
            "num_pairs": len(group),
            "lambda_smooth": float(group[0]["lambda_smooth"]),
            "integration_steps": int(group[0]["integration_steps"]),
        }
        for field in fields:
            mean, std = mean_std([float(row[field]) for row in group])
            item[f"{field}_mean"] = mean
            item[f"{field}_std"] = std
        summary_rows.append(item)
    summary_rows.sort(key=lambda row: (int(row["integration_steps"]), float(row["lambda_smooth"]), str(row["run"])))
    return summary_rows


def write_summary_markdown(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    lines = [
        "# OASIS 2D Dice evaluation",
        "",
        "Dice requires segmentation label maps. It measures anatomical label overlap, not image intensity similarity.",
        "",
        "| Run | λ | int | pairs | Dice before | Dice after | NCC after | Folding |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {run} | {lambda_smooth:.3g} | {integration_steps} | {num_pairs} | "
            "{dice_before_mean:.4f} +/- {dice_before_std:.4f} | "
            "{dice_after_mean:.4f} +/- {dice_after_std:.4f} | "
            "{ncc_after_mean:.4f} +/- {ncc_after_std:.4f} | "
            "{folding_rate_mean:.6f} +/- {folding_rate_std:.6f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_seg_panel(
    path: Path,
    fixed_img: torch.Tensor,
    moving_img: torch.Tensor,
    warped_img: torch.Tensor,
    fixed_seg: torch.Tensor,
    moving_seg: torch.Tensor,
    warped_seg: torch.Tensor,
) -> None:
    images = [
        ("Fixed", fixed_img, "gray"),
        ("Moving", moving_img, "gray"),
        ("Warped", warped_img, "gray"),
        ("Fixed seg", fixed_seg, "tab20"),
        ("Moving seg", moving_seg, "tab20"),
        ("Warped seg", warped_seg, "tab20"),
    ]
    plt.figure(figsize=(12, 4))
    for idx, (title, image, cmap) in enumerate(images, start=1):
        ax = plt.subplot(1, len(images), idx)
        arr = image.detach().cpu().squeeze().numpy()
        if "seg" in title.lower():
            arr = np.rint(arr)
            ax.imshow(arr, cmap=cmap, interpolation="nearest")
        else:
            ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def evaluate_run(
    run_name: str,
    run_dir: Path,
    images: torch.Tensor,
    segs: torch.Tensor,
    pairs: list[tuple[int, int]],
    args: argparse.Namespace,
    device: torch.device,
    panels_dir: Path,
) -> list[dict[str, float | int | str]]:
    summary = load_run_config(run_dir)
    model = build_model(summary, device)
    checkpoint_path = run_dir / args.checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    seg_transformer = vxm.nn.modules.SpatialTransformer(interpolation_mode="nearest").to(device)

    rows: list[dict[str, float | int | str]] = []
    with torch.no_grad():
        for pair_id, (moving_idx, fixed_idx) in enumerate(pairs):
            moving = images[moving_idx : moving_idx + 1].to(device)
            fixed = images[fixed_idx : fixed_idx + 1].to(device)
            moving_seg = segs[moving_idx : moving_idx + 1].to(device)
            fixed_seg = segs[fixed_idx : fixed_idx + 1].to(device)

            displacement, warped = model(
                moving,
                fixed,
                return_warped_source=True,
                return_field_type="displacement",
            )
            warped_seg = seg_transformer(moving_seg.float(), displacement)

            mse_after = F.mse_loss(warped, fixed)
            ncc_after = ncc_loss_like_score(warped, fixed)
            jac_min, jac_mean, folding_rate = displacement_jacobian_stats(displacement)
            dice_before = mean_dice(moving_seg, fixed_seg, include_zero=args.include_zero)
            dice_after = mean_dice(warped_seg, fixed_seg, include_zero=args.include_zero)

            rows.append(
                {
                    "run": run_name,
                    "lambda_smooth": float(summary.get("lambda_smooth", math.nan)),
                    "integration_steps": int(summary.get("integration_steps", 0)),
                    "pair_id": pair_id,
                    "moving_idx": moving_idx,
                    "fixed_idx": fixed_idx,
                    "dice_before": dice_before,
                    "dice_after": dice_after,
                    "mse_after": float(mse_after.cpu()),
                    "psnr_after": float(psnr(mse_after).cpu()),
                    "ncc_after": float(ncc_after.cpu()),
                    "jac_min": jac_min,
                    "jac_mean": jac_mean,
                    "folding_rate": folding_rate,
                }
            )

            if pair_id < args.save_panels:
                save_panel(panels_dir / f"{run_name}_pair{pair_id:02d}_image_panel.png", fixed, moving, warped)
                save_seg_panel(
                    panels_dir / f"{run_name}_pair{pair_id:02d}_seg_panel.png",
                    fixed,
                    moving,
                    warped,
                    fixed_seg,
                    moving_seg,
                    warped_seg,
                )
    return rows


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = args.out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    pairs_paths = find_image_seg_pairs(args.data_root, args.image_name, args.seg_name, args.max_images)
    if len(pairs_paths) < 2:
        examples = sorted({path.name for path in args.data_root.rglob("*.nii*")})[:30]
        raise SystemExit(
            f"Need at least two image/segmentation pairs, found {len(pairs_paths)}.\n"
            f"Looked for image_name={args.image_name!r} and seg_name={args.seg_name!r}.\n"
            "If your label filename is different, rerun with --seg-name YOUR_LABEL_FILE.\n"
            f"Example NIfTI-like filenames under data_root: {examples}"
        )

    image_paths = [item[0] for item in pairs_paths]
    seg_paths = [item[1] for item in pairs_paths]
    images = load_images(image_paths, image_size=args.image_size)
    segs = load_segmentations(seg_paths, image_size=args.image_size)
    pairs = sample_pair_indices(len(image_paths), args.num_pairs, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_rows: list[dict[str, float | int | str]] = []
    for run_name in args.run_dirs:
        print(f"Evaluating Dice for {run_name}")
        all_rows.extend(
            evaluate_run(
                run_name=run_name,
                run_dir=args.runs_root / run_name,
                images=images,
                segs=segs,
                pairs=pairs,
                args=args,
                device=device,
                panels_dir=panels_dir,
            )
        )

    summary_rows = summarize(all_rows)
    write_csv(args.out_dir / "dice_pair_metrics.csv", all_rows)
    write_csv(args.out_dir / "dice_summary.csv", summary_rows)
    write_summary_markdown(args.out_dir / "dice_summary.md", summary_rows)
    meta = {
        "data_root": str(args.data_root),
        "image_name": args.image_name,
        "seg_name": args.seg_name,
        "runs_root": str(args.runs_root),
        "run_dirs": args.run_dirs,
        "num_pairs": args.num_pairs,
        "image_size": args.image_size,
        "seed": args.seed,
        "include_zero": args.include_zero,
        "device": str(device),
    }
    (args.out_dir / "eval_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Dice evaluation to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
