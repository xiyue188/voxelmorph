"""
Minimal 2D OASIS training script for the PyTorch VoxelMorph core.

Expected data layout is intentionally flexible. The script searches recursively
under --data-root for files matching --image-name, by default slice_norm.nii.gz
from the neurite-oasis 2D release.

Example:
    python experiments/train_oasis2d.py --data-root data/neurite-oasis.2d.v1.0 --steps 500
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
import torch
import torch.nn.functional as F

import voxelmorph as vxm


OASIS_2D_URL = (
    "https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/"
    "neurite-oasis.2d.v1.0.tar"
)


def find_image_paths(data_root: Path, image_name: str, max_images: int | None) -> list[Path]:
    paths = sorted(data_root.rglob(image_name))
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def load_nifti_2d(path: Path, image_size: int | None) -> torch.Tensor:
    image = nib.load(str(path)).get_fdata(dtype="float32")
    image = torch.from_numpy(image).float().squeeze()
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D image after squeeze, got shape {tuple(image.shape)}: {path}")

    image = image - image.min()
    image = image / image.max().clamp_min(1e-8)
    image = image[None, None]

    if image_size is not None and tuple(image.shape[-2:]) != (image_size, image_size):
        image = F.interpolate(
            image,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=True,
        )

    return image[0]


def load_images(paths: list[Path], image_size: int | None) -> torch.Tensor:
    images = [load_nifti_2d(path, image_size=image_size) for path in paths]
    return torch.stack(images, dim=0)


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

    moving = images[moving_idx].to(device)
    fixed = images[fixed_idx].to(device)
    return moving, fixed


def smoothness_l2(displacement: torch.Tensor) -> torch.Tensor:
    dy = displacement[..., 1:, :] - displacement[..., :-1, :]
    dx = displacement[..., :, 1:] - displacement[..., :, :-1]
    return 0.5 * (dy.square().mean() + dx.square().mean())


def ncc_loss_like_score(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return mean normalized cross correlation, higher is better."""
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


def save_panel(path: Path, fixed: torch.Tensor, moving: torch.Tensor, warped: torch.Tensor) -> None:
    diff_before = (fixed - moving).abs()
    diff_after = (fixed - warped).abs()
    items = [
        ("Fixed", fixed),
        ("Moving", moving),
        ("Warped", warped),
        ("|Fixed-Moving|", diff_before),
        ("|Fixed-Warped|", diff_after),
    ]

    plt.figure(figsize=(12, 3))
    for idx, (title, image) in enumerate(items, start=1):
        plt.subplot(1, len(items), idx)
        plt.imshow(image.detach().cpu().squeeze().numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_flow_quiver(path: Path, displacement: torch.Tensor, step: int = 8) -> None:
    disp = displacement.detach().cpu()[0]
    h, w = disp.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")

    yy = yy[::step, ::step].numpy()
    xx = xx[::step, ::step].numpy()
    v = disp[0, ::step, ::step].numpy()
    u = disp[1, ::step, ::step].numpy()

    plt.figure(figsize=(5, 5))
    plt.quiver(xx, yy, u, -v, angles="xy", scale_units="xy", scale=1.0, width=0.003)
    plt.gca().invert_yaxis()
    plt.title("Predicted displacement field")
    plt.axis("equal")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_loss(path: Path, rows: list[dict[str, float]]) -> None:
    steps = [row["step"] for row in rows]
    total = [row["loss"] for row in rows]
    image = [row["image_loss"] for row in rows]
    weighted_smooth = [row["weighted_smooth_loss"] for row in rows]

    plt.figure(figsize=(6, 4))
    plt.plot(steps, total, label="total")
    plt.plot(steps, image, label="image")
    plt.plot(steps, weighted_smooth, label="weighted smooth")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_loss_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fieldnames = [
        "step",
        "loss",
        "image_loss",
        "smooth_loss",
        "weighted_smooth_loss",
        "train_mse",
        "train_ncc",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small 2D VoxelMorph baseline on OASIS.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--image-name", type=str, default="slice_norm.nii.gz")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/oasis2d_baseline"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-smooth", type=float, default=0.01)
    parser.add_argument("--integration-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths = find_image_paths(args.data_root, args.image_name, max_images=args.max_images)
    if len(paths) < 2:
        raise SystemExit(
            "Could not find at least two OASIS 2D images.\n"
            f"  data_root: {args.data_root}\n"
            f"  image_name: {args.image_name}\n\n"
            "Expected files such as */slice_norm.nii.gz.\n"
            "Download the 2D release on Linux/AutoDL with:\n"
            f"  wget {OASIS_2D_URL}\n"
            "  tar -xf neurite-oasis.2d.v1.0.tar\n"
        )

    print(f"Found {len(paths)} images.")
    print(f"First image: {paths[0]}")
    images = load_images(paths, image_size=args.image_size)
    print(f"Loaded images tensor: {tuple(images.shape)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = torch.Generator().manual_seed(args.seed)

    model = vxm.nn.models.VxmPairwise(
        ndim=2,
        source_channels=1,
        target_channels=1,
        nb_features=(16, 16, 16, 16),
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
        smooth_loss = smoothness_l2(displacement)
        loss = image_loss + args.lambda_smooth * smooth_loss
        loss.backward()
        optimizer.step()

        train_ncc = ncc_loss_like_score(warped.detach(), fixed.detach())
        rows.append(
            {
                "step": float(step),
                "loss": float(loss.detach().cpu()),
                "image_loss": float(image_loss.detach().cpu()),
                "smooth_loss": float(smooth_loss.detach().cpu()),
                "weighted_smooth_loss": float((args.lambda_smooth * smooth_loss).detach().cpu()),
                "train_mse": float(image_loss.detach().cpu()),
                "train_ncc": float(train_ncc.cpu()),
            }
        )

        should_eval = step == 1 or step % args.save_every == 0 or step == args.steps
        if should_eval:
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
                before_ncc = ncc_loss_like_score(eval_moving, eval_fixed)
                after_ncc = ncc_loss_like_score(eval_warped, eval_fixed)

            print(
                f"step {step:04d} "
                f"loss={rows[-1]['loss']:.6f} "
                f"train_mse={rows[-1]['train_mse']:.6f} "
                f"eval_mse {float(before_mse.cpu()):.6f}->{float(after_mse.cpu()):.6f} "
                f"eval_ncc {float(before_ncc.cpu()):.4f}->{float(after_ncc.cpu()):.4f}"
            )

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
        before_ncc = ncc_loss_like_score(eval_moving, eval_fixed)
        after_ncc = ncc_loss_like_score(eval_warped, eval_fixed)

    torch.save(model.state_dict(), args.out_dir / "final.pt")
    save_loss_csv(args.out_dir / "loss.csv", rows)
    plot_loss(args.out_dir / "loss_curve.png", rows)
    save_panel(args.out_dir / "panel.png", eval_fixed, eval_moving, eval_warped)
    save_flow_quiver(args.out_dir / "flow_quiver.png", eval_disp)

    summary = {
        "device": str(device),
        "data_root": str(args.data_root),
        "image_name": args.image_name,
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
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "image_paths.txt").write_text(
        "\n".join(str(path) for path in paths),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"Saved outputs to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
