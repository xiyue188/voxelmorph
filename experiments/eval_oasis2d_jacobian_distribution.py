"""
Plot Jacobian determinant histograms for trained OASIS 2D runs.

This complements the folding-rate scalar and Jacobian heatmaps. It helps show
whether a model produces a narrow, regular deformation distribution or extreme
local compression/expansion.

Run on AutoDL from the repository root:

    python experiments/plot_oasis2d_jacobian_hist.py \
      --data-root data \
      --runs-root outputs \
      --num-pairs 30 \
      --out-dir outputs/oasis2d_jacobian_hist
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
import numpy as np
import torch

from voxelmorph.py.utils import jacobian_determinant

try:
    from train_oasis2d import find_image_paths, load_images
    from eval_oasis2d_multipair import build_model, load_run_config, sample_pair_indices
except ImportError:
    from experiments.train_oasis2d import find_image_paths, load_images
    from experiments.eval_oasis2d_multipair import build_model, load_run_config, sample_pair_indices


DEFAULT_RUNS = [
    "oasis2d_lam0001",
    "oasis2d_baseline_lam001",
    "oasis2d_lam01",
    "oasis2d_int7_lam001",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Jacobian determinant histograms.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dirs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oasis2d_jacobian_hist"))
    parser.add_argument("--image-name", type=str, default="slice_norm.nii.gz")
    parser.add_argument("--checkpoint", type=str, default="final.pt")
    parser.add_argument("--num-pairs", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--hist-bins", type=int, default=80)
    return parser.parse_args()


def displacement_to_jacobian(displacement: torch.Tensor) -> np.ndarray:
    disp_np = displacement.detach().cpu()[0].numpy().transpose(1, 2, 0)
    return jacobian_determinant(disp_np)


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_run(
    run_name: str,
    run_dir: Path,
    images: torch.Tensor,
    pairs: list[tuple[int, int]],
    checkpoint: str,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    summary = load_run_config(run_dir)
    model = build_model(summary, device)
    checkpoint_path = run_dir / checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    jacobians: list[np.ndarray] = []
    with torch.no_grad():
        for moving_idx, fixed_idx in pairs:
            moving = images[moving_idx : moving_idx + 1].to(device)
            fixed = images[fixed_idx : fixed_idx + 1].to(device)
            displacement = model(moving, fixed, return_field_type="displacement")
            jacobians.append(displacement_to_jacobian(displacement).ravel())

    all_jac = np.concatenate(jacobians)
    row: dict[str, float | int | str] = {
        "run": run_name,
        "num_pairs": len(pairs),
        "lambda_smooth": float(summary.get("lambda_smooth", math.nan)),
        "integration_steps": int(summary.get("integration_steps", 0)),
        "jac_min": float(np.min(all_jac)),
        "jac_p01": float(np.percentile(all_jac, 1)),
        "jac_p05": float(np.percentile(all_jac, 5)),
        "jac_median": float(np.median(all_jac)),
        "jac_p95": float(np.percentile(all_jac, 95)),
        "jac_p99": float(np.percentile(all_jac, 99)),
        "jac_max": float(np.max(all_jac)),
        "jac_mean": float(np.mean(all_jac)),
        "jac_std": float(np.std(all_jac)),
        "folding_rate": float(np.mean(all_jac <= 0)),
    }
    return all_jac, row


def plot_histograms(path: Path, jac_by_run: dict[str, np.ndarray], bins: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    axes_flat = axes.ravel()
    colors = ["#2563eb", "#0f766e", "#d97706", "#be123c"]
    for ax, (run, jac), color in zip(axes_flat, jac_by_run.items(), colors):
        lo = np.percentile(jac, 0.5)
        hi = np.percentile(jac, 99.5)
        lo = min(lo, -0.2)
        hi = max(hi, 2.2)
        ax.hist(jac, bins=bins, range=(lo, hi), color=color, alpha=0.82)
        ax.axvline(0, color="#dc2626", linestyle="--", linewidth=1.4, label="folding boundary")
        ax.axvline(1, color="#334155", linestyle=":", linewidth=1.4, label="identity volume")
        ax.set_title(run)
        ax.set_xlabel("Jacobian determinant")
        ax.set_ylabel("voxel count")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes_flat[len(jac_by_run) :]:
        ax.axis("off")
    fig.suptitle("Jacobian determinant distribution across sampled OASIS 2D pairs", fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths = find_image_paths(args.data_root, args.image_name, max_images=args.max_images)
    if len(paths) < 2:
        raise SystemExit(f"Need at least two images, found {len(paths)} under {args.data_root}")
    images = load_images(paths, image_size=args.image_size)
    pairs = sample_pair_indices(len(paths), args.num_pairs, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jac_by_run: dict[str, np.ndarray] = {}
    rows: list[dict[str, float | int | str]] = []
    for run_name in args.run_dirs:
        print(f"Collecting Jacobian distribution for {run_name}")
        jac, row = evaluate_run(
            run_name=run_name,
            run_dir=args.runs_root / run_name,
            images=images,
            pairs=pairs,
            checkpoint=args.checkpoint,
            device=device,
        )
        jac_by_run[run_name] = jac
        rows.append(row)

    write_csv(args.out_dir / "jacobian_hist_summary.csv", rows)
    plot_histograms(args.out_dir / "jacobian_histograms.png", jac_by_run, bins=args.hist_bins)
    meta = {
        "data_root": str(args.data_root),
        "runs_root": str(args.runs_root),
        "run_dirs": args.run_dirs,
        "num_pairs": args.num_pairs,
        "image_size": args.image_size,
        "seed": args.seed,
        "device": str(device),
    }
    (args.out_dir / "eval_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Jacobian histograms to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
