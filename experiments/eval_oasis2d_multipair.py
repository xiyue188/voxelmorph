"""
Evaluate trained OASIS 2D VoxelMorph runs on multiple random image pairs.

This script is intended for AutoDL or another machine that still has:

1. the OASIS 2D data folder, and
2. the trained run folders under outputs/, including final.pt and summary.json.

Example:

    python experiments/eval_oasis2d_multipair.py \
      --data-root data \
      --runs-root outputs \
      --num-pairs 30 \
      --out-dir outputs/oasis2d_multipair_eval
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
import torch
import torch.nn.functional as F

import voxelmorph as vxm
from voxelmorph.py.utils import jacobian_determinant

try:
    from train_oasis2d import (
        find_image_paths,
        load_images,
        ncc_loss_like_score,
        psnr,
        save_panel,
        smoothness_l2,
    )
except ImportError:
    from experiments.train_oasis2d import (
        find_image_paths,
        load_images,
        ncc_loss_like_score,
        psnr,
        save_panel,
        smoothness_l2,
    )


DEFAULT_RUNS = [
    "oasis2d_lam0001",
    "oasis2d_baseline_lam001",
    "oasis2d_lam01",
    "oasis2d_int7_lam001",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OASIS 2D runs on multiple pairs.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dirs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oasis2d_multipair_eval"))
    parser.add_argument("--image-name", type=str, default="slice_norm.nii.gz")
    parser.add_argument("--checkpoint", type=str, default="final.pt")
    parser.add_argument("--num-pairs", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--save-panels", type=int, default=3)
    return parser.parse_args()


def sample_pair_indices(num_images: int, num_pairs: int, seed: int) -> list[tuple[int, int]]:
    generator = torch.Generator().manual_seed(seed)
    pairs: list[tuple[int, int]] = []
    for _ in range(num_pairs):
        moving = int(torch.randint(0, num_images, (1,), generator=generator).item())
        fixed = int(torch.randint(0, num_images, (1,), generator=generator).item())
        if fixed == moving and num_images > 1:
            fixed = (fixed + 1) % num_images
        pairs.append((moving, fixed))
    return pairs


def load_run_config(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary.json: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_model(summary: dict, device: torch.device) -> torch.nn.Module:
    return vxm.nn.models.VxmPairwise(
        ndim=2,
        source_channels=1,
        target_channels=1,
        nb_features=(16, 16, 16, 16),
        integration_steps=int(summary.get("integration_steps", 0)),
        device=str(device),
    ).to(device)


def displacement_jacobian_stats(displacement: torch.Tensor) -> tuple[float, float, float]:
    disp_np = displacement.detach().cpu()[0].numpy().transpose(1, 2, 0)
    jac = jacobian_determinant(disp_np)
    folding_rate = float((jac <= 0).mean())
    return float(jac.min()), float(jac.mean()), folding_rate


def evaluate_run(
    run_name: str,
    run_dir: Path,
    images: torch.Tensor,
    pairs: list[tuple[int, int]],
    device: torch.device,
    checkpoint_name: str,
    panels_dir: Path,
    save_panels: int,
) -> list[dict[str, float | int | str]]:
    summary = load_run_config(run_dir)
    model = build_model(summary, device)
    checkpoint_path = run_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    rows: list[dict[str, float | int | str]] = []
    with torch.no_grad():
        for pair_id, (moving_idx, fixed_idx) in enumerate(pairs):
            moving = images[moving_idx : moving_idx + 1].to(device)
            fixed = images[fixed_idx : fixed_idx + 1].to(device)
            displacement, warped = model(
                moving,
                fixed,
                return_warped_source=True,
                return_field_type="displacement",
            )

            mse_before = F.mse_loss(moving, fixed)
            mse_after = F.mse_loss(warped, fixed)
            ncc_before = ncc_loss_like_score(moving, fixed)
            ncc_after = ncc_loss_like_score(warped, fixed)
            jac_min, jac_mean, folding_rate = displacement_jacobian_stats(displacement)
            smoothness = smoothness_l2(displacement)

            rows.append(
                {
                    "run": run_name,
                    "lambda_smooth": float(summary.get("lambda_smooth", math.nan)),
                    "integration_steps": int(summary.get("integration_steps", 0)),
                    "pair_id": pair_id,
                    "moving_idx": moving_idx,
                    "fixed_idx": fixed_idx,
                    "mse_before": float(mse_before.cpu()),
                    "mse_after": float(mse_after.cpu()),
                    "psnr_before": float(psnr(mse_before).cpu()),
                    "psnr_after": float(psnr(mse_after).cpu()),
                    "ncc_before": float(ncc_before.cpu()),
                    "ncc_after": float(ncc_after.cpu()),
                    "smoothness_l2": float(smoothness.cpu()),
                    "jac_min": jac_min,
                    "jac_mean": jac_mean,
                    "folding_rate": folding_rate,
                }
            )

            if pair_id < save_panels:
                save_panel(
                    panels_dir / f"{run_name}_pair{pair_id:02d}_panel.png",
                    fixed,
                    moving,
                    warped,
                )

    return rows


def mean_std(values: list[float]) -> tuple[float, float]:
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
        "mse_before",
        "mse_after",
        "psnr_before",
        "psnr_after",
        "ncc_before",
        "ncc_after",
        "smoothness_l2",
        "jac_min",
        "jac_mean",
        "folding_rate",
    ]
    summary_rows: list[dict[str, float | int | str]] = []
    for run, run_rows in by_run.items():
        item: dict[str, float | int | str] = {
            "run": run,
            "num_pairs": len(run_rows),
            "lambda_smooth": float(run_rows[0]["lambda_smooth"]),
            "integration_steps": int(run_rows[0]["integration_steps"]),
        }
        for field in fields:
            mean, std = mean_std([float(row[field]) for row in run_rows])
            item[f"{field}_mean"] = mean
            item[f"{field}_std"] = std
        summary_rows.append(item)

    summary_rows.sort(
        key=lambda row: (
            int(row["integration_steps"]),
            float(row["lambda_smooth"]),
            str(row["run"]),
        )
    )
    return summary_rows


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(path: Path, summary_rows: list[dict[str, float | int | str]]) -> None:
    lines = [
        "# OASIS 2D multi-pair evaluation",
        "",
        "This table reports mean +/- std over sampled moving/fixed pairs.",
        "",
        "| Run | λ | int | pairs | MSE after | PSNR after | NCC after | Jac min | Folding |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {run} | {lambda_smooth:.3g} | {integration_steps} | {num_pairs} | "
            "{mse_after_mean:.5f} +/- {mse_after_std:.5f} | "
            "{psnr_after_mean:.2f} +/- {psnr_after_std:.2f} | "
            "{ncc_after_mean:.4f} +/- {ncc_after_std:.4f} | "
            "{jac_min_mean:.4f} +/- {jac_min_std:.4f} | "
            "{folding_rate_mean:.6f} +/- {folding_rate_std:.6f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_summary(path: Path, summary_rows: list[dict[str, float | int | str]]) -> None:
    labels = [
        f"λ={float(row['lambda_smooth']):.3g}\nint={int(row['integration_steps'])}"
        for row in summary_rows
    ]
    x = list(range(len(summary_rows)))
    colors = ["#2563eb", "#0f766e", "#d97706", "#be123c"][: len(summary_rows)]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    fig.suptitle("OASIS 2D multi-pair evaluation summary", fontsize=15)
    settings = [
        ("MSE after ↓", "mse_after_mean", "mse_after_std"),
        ("NCC after ↑", "ncc_after_mean", "ncc_after_std"),
        ("Folding rate ↓", "folding_rate_mean", "folding_rate_std"),
    ]
    for ax, (title, mean_key, std_key) in zip(axes, settings):
        means = [float(row[mean_key]) for row in summary_rows]
        stds = [float(row[std_key]) for row in summary_rows]
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, width=0.62)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = args.out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    paths = find_image_paths(args.data_root, args.image_name, max_images=args.max_images)
    if len(paths) < 2:
        raise SystemExit(f"Need at least two images, found {len(paths)} under {args.data_root}")

    print(f"Found {len(paths)} images.")
    images = load_images(paths, image_size=args.image_size)
    print(f"Loaded image tensor: {tuple(images.shape)}")

    pairs = sample_pair_indices(len(paths), args.num_pairs, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    all_rows: list[dict[str, float | int | str]] = []
    for run_name in args.run_dirs:
        run_dir = args.runs_root / run_name
        print(f"Evaluating {run_name} from {run_dir}")
        all_rows.extend(
            evaluate_run(
                run_name=run_name,
                run_dir=run_dir,
                images=images,
                pairs=pairs,
                device=device,
                checkpoint_name=args.checkpoint,
                panels_dir=panels_dir,
                save_panels=args.save_panels,
            )
        )

    summary_rows = summarize(all_rows)
    write_csv(args.out_dir / "pair_metrics.csv", all_rows)
    write_csv(args.out_dir / "summary_by_run.csv", summary_rows)
    write_summary_markdown(args.out_dir / "summary_by_run.md", summary_rows)
    plot_summary(args.out_dir / "summary_by_run.png", summary_rows)

    meta = {
        "data_root": str(args.data_root),
        "runs_root": str(args.runs_root),
        "run_dirs": args.run_dirs,
        "checkpoint": args.checkpoint,
        "num_pairs": args.num_pairs,
        "image_size": args.image_size,
        "seed": args.seed,
        "device": str(device),
        "image_name": args.image_name,
    }
    (args.out_dir / "eval_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved multi-pair evaluation to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
