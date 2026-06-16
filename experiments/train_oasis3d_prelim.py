"""
Preliminary 3D VoxelMorph training script for small NIfTI volumes.

This is not the main reproduction path. It is a lightweight extension for
testing whether the 2D OASIS pipeline can be moved toward 3D volume-to-volume
registration on a GPU instance.

The script searches for 3D NIfTI files, resizes them to a small cubic volume,
and trains VxmPairwise(ndim=3) with batch size 1 by default.

Example:

    python experiments/train_oasis3d_prelim.py \
      --data-root data/oasis3d \
      --image-glob "*.nii.gz" \
      --image-size 64 \
      --steps 200 \
      --out-dir outputs/oasis3d_prelim_lam001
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
from voxelmorph.py.utils import jacobian_determinant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small 3D VoxelMorph preliminary run.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--image-glob", type=str, default="*.nii.gz")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oasis3d_prelim"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-smooth", type=float, default=0.01)
    parser.add_argument("--integration-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=23)
    return parser.parse_args()


def find_3d_paths(data_root: Path, image_glob: str, max_images: int | None) -> list[Path]:
    paths: list[Path] = []
    for path in sorted(data_root.rglob(image_glob)):
        try:
            shape = tuple(dim for dim in nib.load(str(path)).shape if dim > 1)
        except Exception:
            continue
        if len(shape) == 3:
            paths.append(path)
        if max_images is not None and len(paths) >= max_images:
            break
    return paths


def load_nifti_3d(path: Path, image_size: int) -> torch.Tensor:
    image = nib.load(str(path)).get_fdata(dtype="float32")
    image = torch.from_numpy(np.asarray(image)).float().squeeze()
    if image.ndim != 3:
        raise ValueError(f"Expected 3D volume after squeeze, got {tuple(image.shape)}: {path}")

    image = image - image.min()
    image = image / image.max().clamp_min(1e-8)
    image = image[None, None]
    if tuple(image.shape[-3:]) != (image_size, image_size, image_size):
        image = F.interpolate(
            image,
            size=(image_size, image_size, image_size),
            mode="trilinear",
            align_corners=True,
        )
    return image[0]


def load_images(paths: list[Path], image_size: int) -> torch.Tensor:
    return torch.stack([load_nifti_3d(path, image_size=image_size) for path in paths], dim=0)


def sample_pairs(
    images: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = images.shape[0]
    moving_idx = torch.randint(0, n, (batch_size,), generator=generator)
    fixed_idx = torch.randint(0, n, (batch_size,), generator=generator)
    same = moving_idx == fixed_idx
    if same.any() and n > 1:
        fixed_idx[same] = (fixed_idx[same] + 1) % n
    return images[moving_idx].to(device), images[fixed_idx].to(device)


def smoothness_nd(displacement: torch.Tensor) -> torch.Tensor:
    losses = []
    for axis in range(2, displacement.ndim):
        left = [slice(None)] * displacement.ndim
        right = [slice(None)] * displacement.ndim
        left[axis] = slice(1, None)
        right[axis] = slice(None, -1)
        losses.append((displacement[tuple(left)] - displacement[tuple(right)]).square().mean())
    return sum(losses) / len(losses)


def ncc_score(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_flat = a.flatten(start_dim=1)
    b_flat = b.flatten(start_dim=1)
    a_centered = a_flat - a_flat.mean(dim=1, keepdim=True)
    b_centered = b_flat - b_flat.mean(dim=1, keepdim=True)
    numerator = (a_centered * b_centered).sum(dim=1)
    denominator = torch.sqrt(
        (a_centered.square().sum(dim=1) * b_centered.square().sum(dim=1)).clamp_min(1e-8)
    )
    return (numerator / denominator).mean()


def psnr(mse: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-8))


def jacobian_stats(displacement: torch.Tensor) -> tuple[float, float, float]:
    disp_np = displacement.detach().cpu()[0].numpy().transpose(1, 2, 3, 0)
    jac = jacobian_determinant(disp_np)
    return float(jac.min()), float(jac.mean()), float((jac <= 0).mean())


def save_panel_3d(path: Path, fixed: torch.Tensor, moving: torch.Tensor, warped: torch.Tensor) -> None:
    fixed_np = fixed.detach().cpu().squeeze().numpy()
    moving_np = moving.detach().cpu().squeeze().numpy()
    warped_np = warped.detach().cpu().squeeze().numpy()
    diff_before = np.abs(fixed_np - moving_np)
    diff_after = np.abs(fixed_np - warped_np)

    d, h, w = fixed_np.shape
    slice_specs = [
        ("axial", (slice(d // 2, d // 2 + 1), slice(None), slice(None))),
        ("coronal", (slice(None), slice(h // 2, h // 2 + 1), slice(None))),
        ("sagittal", (slice(None), slice(None), slice(w // 2, w // 2 + 1))),
    ]
    columns = [
        ("Fixed", fixed_np),
        ("Moving", moving_np),
        ("Warped", warped_np),
        ("|F-M|", diff_before),
        ("|F-W|", diff_after),
    ]

    plt.figure(figsize=(12, 7))
    for row_idx, (plane, slicer) in enumerate(slice_specs):
        for col_idx, (title, volume) in enumerate(columns):
            ax = plt.subplot(len(slice_specs), len(columns), row_idx * len(columns) + col_idx + 1)
            image = np.squeeze(volume[slicer])
            ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(f"{plane} {title}", fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_loss(path: Path, rows: list[dict[str, float]]) -> None:
    steps = [row["step"] for row in rows]
    plt.figure(figsize=(6, 4))
    plt.plot(steps, [row["loss"] for row in rows], label="total")
    plt.plot(steps, [row["image_loss"] for row in rows], label="image")
    plt.plot(steps, [row["weighted_smooth_loss"] for row in rows], label="weighted smooth")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_loss_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths = find_3d_paths(args.data_root, args.image_glob, args.max_images)
    if len(paths) < 2:
        raise SystemExit(
            f"Need at least two 3D NIfTI volumes, found {len(paths)}.\n"
            "This preliminary script should be run on a 3D OASIS-like volume dataset, "
            "not on the neurite-oasis 2D slice release."
        )

    print(f"Found {len(paths)} 3D volumes.")
    images = load_images(paths, image_size=args.image_size)
    print(f"Loaded image tensor: {tuple(images.shape)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = torch.Generator().manual_seed(args.seed)
    model = vxm.nn.models.VxmPairwise(
        ndim=3,
        source_channels=1,
        target_channels=1,
        nb_features=(8, 8, 8, 8),
        integration_steps=args.integration_steps,
        device=str(device),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    eval_moving = images[0:1].to(device)
    eval_fixed = images[1:2].to(device)
    rows: list[dict[str, float]] = []
    best_eval_mse = math.inf

    for step in range(1, args.steps + 1):
        model.train()
        moving, fixed = sample_pairs(images, args.batch_size, rng, device)
        optimizer.zero_grad()
        displacement, warped = model(
            moving,
            fixed,
            return_warped_source=True,
            return_field_type="displacement",
        )
        image_loss = F.mse_loss(warped, fixed)
        smooth_loss = smoothness_nd(displacement)
        loss = image_loss + args.lambda_smooth * smooth_loss
        loss.backward()
        optimizer.step()

        rows.append(
            {
                "step": float(step),
                "loss": float(loss.detach().cpu()),
                "image_loss": float(image_loss.detach().cpu()),
                "smooth_loss": float(smooth_loss.detach().cpu()),
                "weighted_smooth_loss": float((args.lambda_smooth * smooth_loss).detach().cpu()),
                "train_ncc": float(ncc_score(warped.detach(), fixed.detach()).cpu()),
            }
        )

        if step == 1 or step % args.save_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                eval_disp, eval_warped = model(
                    eval_moving,
                    eval_fixed,
                    return_warped_source=True,
                    return_field_type="displacement",
                )
                after_mse = F.mse_loss(eval_warped, eval_fixed)
            print(f"step {step:04d} loss={rows[-1]['loss']:.6f} eval_mse={float(after_mse.cpu()):.6f}")
            if float(after_mse.cpu()) < best_eval_mse:
                best_eval_mse = float(after_mse.cpu())
                torch.save(model.state_dict(), args.out_dir / "best.pt")

    model.eval()
    with torch.no_grad():
        eval_disp, eval_warped = model(
            eval_moving,
            eval_fixed,
            return_warped_source=True,
            return_field_type="displacement",
        )
        before_mse = F.mse_loss(eval_moving, eval_fixed)
        after_mse = F.mse_loss(eval_warped, eval_fixed)
        before_ncc = ncc_score(eval_moving, eval_fixed)
        after_ncc = ncc_score(eval_warped, eval_fixed)
        jac_min, jac_mean, folding_rate = jacobian_stats(eval_disp)

    torch.save(model.state_dict(), args.out_dir / "final.pt")
    save_loss_csv(args.out_dir / "loss.csv", rows)
    plot_loss(args.out_dir / "loss_curve.png", rows)
    save_panel_3d(args.out_dir / "panel_3d_slices.png", eval_fixed, eval_moving, eval_warped)

    summary = {
        "note": "Preliminary 3D run. Do not compare directly with the 2D OASIS results.",
        "device": str(device),
        "data_root": str(args.data_root),
        "image_glob": args.image_glob,
        "num_images": len(paths),
        "image_shape": list(images.shape[1:]),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "lambda_smooth": args.lambda_smooth,
        "integration_steps": args.integration_steps,
        "eval_pair": [str(paths[0]), str(paths[1])],
        "mse_before": float(before_mse.cpu()),
        "mse_after": float(after_mse.cpu()),
        "psnr_before": float(psnr(before_mse).cpu()),
        "psnr_after": float(psnr(after_mse).cpu()),
        "ncc_before": float(before_ncc.cpu()),
        "ncc_after": float(after_ncc.cpu()),
        "jac_min": jac_min,
        "jac_mean": jac_mean,
        "folding_rate": folding_rate,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved outputs to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
