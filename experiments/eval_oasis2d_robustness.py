"""
Evaluate OASIS 2D registration robustness under simple intensity perturbations.

This is a lightweight "cross-modality-like" simulation, not a real CT-MRI
experiment. It perturbs the moving image intensity before registration and
measures whether a trained model can still align it to the fixed image.

Run on AutoDL from the repository root, after OASIS 2D data and trained outputs
are available:

    python experiments/eval_oasis2d_robustness.py \
      --data-root data \
      --runs-root outputs \
      --run-dirs oasis2d_baseline_lam001 oasis2d_int7_lam001 \
      --num-pairs 20 \
      --out-dir outputs/oasis2d_robustness_eval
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


DEFAULT_RUNS = ["oasis2d_baseline_lam001", "oasis2d_int7_lam001"]
DEFAULT_PERTURBATIONS = ["identity", "noise", "gamma_dark", "gamma_bright", "invert", "blur"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate simple intensity robustness for OASIS 2D runs.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dirs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oasis2d_robustness_eval"))
    parser.add_argument("--image-name", type=str, default="slice_norm.nii.gz")
    parser.add_argument("--checkpoint", type=str, default="final.pt")
    parser.add_argument("--num-pairs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--perturbations", nargs="*", default=DEFAULT_PERTURBATIONS)
    parser.add_argument("--save-panels", type=int, default=2)
    return parser.parse_args()


def perturb_image(image: torch.Tensor, mode: str, seed: int) -> torch.Tensor:
    if mode == "identity":
        return image
    if mode == "noise":
        torch.manual_seed(seed)
        return (image + 0.08 * torch.randn_like(image)).clamp(0.0, 1.0)
    if mode == "gamma_dark":
        return image.clamp(0.0, 1.0).pow(1.7)
    if mode == "gamma_bright":
        return image.clamp(0.0, 1.0).pow(0.6)
    if mode == "invert":
        return 1.0 - image
    if mode == "blur":
        return F.avg_pool2d(image, kernel_size=5, stride=1, padding=2).clamp(0.0, 1.0)
    if mode == "bias":
        h, w = image.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, h, device=image.device, dtype=image.dtype),
            torch.linspace(0, 1, w, device=image.device, dtype=image.dtype),
            indexing="ij",
        )
        bias = 0.75 + 0.5 * (0.65 * xx + 0.35 * yy)
        return (image * bias[None, None]).clamp(0.0, 1.0)
    raise ValueError(f"Unknown perturbation mode: {mode}")


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    grouped: dict[tuple[str, str], list[dict[str, float | int | str]]] = {}
    for row in rows:
        grouped.setdefault((str(row["run"]), str(row["perturbation"])), []).append(row)

    fields = [
        "mse_before",
        "mse_after",
        "psnr_before",
        "psnr_after",
        "ncc_before",
        "ncc_after",
        "jac_min",
        "jac_mean",
        "folding_rate",
    ]
    summary_rows: list[dict[str, float | int | str]] = []
    for (run, perturbation), group in grouped.items():
        item: dict[str, float | int | str] = {
            "run": run,
            "perturbation": perturbation,
            "num_pairs": len(group),
            "lambda_smooth": float(group[0]["lambda_smooth"]),
            "integration_steps": int(group[0]["integration_steps"]),
        }
        for field in fields:
            mean, std = mean_std([float(row[field]) for row in group])
            item[f"{field}_mean"] = mean
            item[f"{field}_std"] = std
        summary_rows.append(item)

    order = {name: idx for idx, name in enumerate(DEFAULT_PERTURBATIONS)}
    summary_rows.sort(key=lambda row: (str(row["run"]), order.get(str(row["perturbation"]), 999)))
    return summary_rows


def write_summary_markdown(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    lines = [
        "# OASIS 2D intensity robustness evaluation",
        "",
        "This is a perturbation simulation, not a real cross-modality benchmark.",
        "",
        "| Run | Perturbation | pairs | MSE after | NCC after | Folding rate |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {run} | {perturbation} | {num_pairs} | "
            "{mse_after_mean:.5f} +/- {mse_after_std:.5f} | "
            "{ncc_after_mean:.4f} +/- {ncc_after_std:.4f} | "
            "{folding_rate_mean:.6f} +/- {folding_rate_std:.6f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_summary(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    runs = list(dict.fromkeys(str(row["run"]) for row in rows))
    perturbations = list(dict.fromkeys(str(row["perturbation"]) for row in rows))
    fig, axes = plt.subplots(len(runs), 2, figsize=(12, max(4, 3.2 * len(runs))), squeeze=False)

    for row_idx, run in enumerate(runs):
        run_rows = [row for row in rows if row["run"] == run]
        x = list(range(len(run_rows)))
        labels = [str(row["perturbation"]) for row in run_rows]

        ax = axes[row_idx, 0]
        vals = [float(row["ncc_after_mean"]) for row in run_rows]
        errs = [float(row["ncc_after_std"]) for row in run_rows]
        ax.bar(x, vals, yerr=errs, capsize=3, color="#0f766e")
        ax.set_title(f"{run}: NCC after")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        ax = axes[row_idx, 1]
        vals = [float(row["folding_rate_mean"]) for row in run_rows]
        errs = [float(row["folding_rate_std"]) for row in run_rows]
        ax.bar(x, vals, yerr=errs, capsize=3, color="#be123c")
        ax.set_title(f"{run}: folding rate")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_run(
    run_name: str,
    run_dir: Path,
    images: torch.Tensor,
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

    rows: list[dict[str, float | int | str]] = []
    with torch.no_grad():
        for pair_id, (moving_idx, fixed_idx) in enumerate(pairs):
            fixed = images[fixed_idx : fixed_idx + 1].to(device)
            moving_clean = images[moving_idx : moving_idx + 1].to(device)
            for perturbation in args.perturbations:
                moving = perturb_image(moving_clean, perturbation, seed=args.seed + pair_id)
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
                rows.append(
                    {
                        "run": run_name,
                        "perturbation": perturbation,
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
                        "jac_min": jac_min,
                        "jac_mean": jac_mean,
                        "folding_rate": folding_rate,
                    }
                )

                if pair_id < args.save_panels:
                    save_panel(
                        panels_dir / f"{run_name}_{perturbation}_pair{pair_id:02d}.png",
                        fixed,
                        moving,
                        warped,
                    )
    return rows


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = args.out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    paths = find_image_paths(args.data_root, args.image_name, max_images=args.max_images)
    if len(paths) < 2:
        raise SystemExit(f"Need at least two images, found {len(paths)} under {args.data_root}")
    images = load_images(paths, image_size=args.image_size)
    pairs = sample_pair_indices(len(paths), args.num_pairs, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_rows: list[dict[str, float | int | str]] = []
    for run_name in args.run_dirs:
        print(f"Evaluating robustness for {run_name}")
        all_rows.extend(
            evaluate_run(
                run_name=run_name,
                run_dir=args.runs_root / run_name,
                images=images,
                pairs=pairs,
                args=args,
                device=device,
                panels_dir=panels_dir,
            )
        )

    summary_rows = summarize(all_rows)
    write_csv(args.out_dir / "perturbation_pair_metrics.csv", all_rows)
    write_csv(args.out_dir / "perturbation_summary.csv", summary_rows)
    write_summary_markdown(args.out_dir / "perturbation_summary.md", summary_rows)
    plot_summary(args.out_dir / "perturbation_summary.png", summary_rows)
    meta = {
        "data_root": str(args.data_root),
        "runs_root": str(args.runs_root),
        "run_dirs": args.run_dirs,
        "num_pairs": args.num_pairs,
        "perturbations": args.perturbations,
        "image_size": args.image_size,
        "seed": args.seed,
        "device": str(device),
        "note": "Intensity perturbation simulation, not a real CT-MRI cross-modality benchmark.",
    }
    (args.out_dir / "eval_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved robustness evaluation to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
