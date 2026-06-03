"""
Minimal 2D VoxelMorph smoke experiment.

This script trains VxmPairwise on one synthetic moving/fixed pair so the whole
registration loop can be inspected on CPU:

moving, fixed -> VxmPairwise -> displacement -> warped moving -> loss -> update.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import voxelmorph as vxm


def make_blob_image(size: int, shift_yx: tuple[float, float]) -> torch.Tensor:
    """Create a deterministic 2D image with several Gaussian blobs."""
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    sy, sx = shift_yx

    centers = [
        (-0.35 + sy, -0.25 + sx, 0.16, 1.00),
        (0.22 + sy, 0.18 + sx, 0.13, 0.85),
        (-0.02 + sy, 0.48 + sx, 0.10, 0.65),
    ]

    image = torch.zeros(size, size)
    for cy, cx, sigma, weight in centers:
        dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
        image = image + weight * torch.exp(-dist2 / (2 * sigma**2))

    image = image - image.min()
    image = image / image.max().clamp_min(1e-8)
    return image[None, None]


def smoothness_l2(displacement: torch.Tensor) -> torch.Tensor:
    """L2 spatial-gradient regularizer for a channels-first displacement field."""
    dy = displacement[..., 1:, :] - displacement[..., :-1, :]
    dx = displacement[..., :, 1:] - displacement[..., :, :-1]
    return 0.5 * (dy.square().mean() + dx.square().mean())


def save_image(path: Path, image: torch.Tensor, title: str | None = None) -> None:
    array = image.detach().cpu().squeeze().numpy()
    plt.figure(figsize=(4, 4))
    plt.imshow(array, cmap="gray", vmin=0.0, vmax=1.0)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.tight_layout(pad=0.05)
    plt.savefig(path, dpi=180)
    plt.close()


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


def save_flow_quiver(path: Path, displacement: torch.Tensor, step: int = 4) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny 2D VoxelMorph smoke experiment.")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-smooth", type=float, default=0.01)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/smoke_vxm2d"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fixed_one = make_blob_image(args.size, shift_yx=(0.0, 0.0))
    moving_one = make_blob_image(args.size, shift_yx=(0.18, -0.14))
    fixed = fixed_one.repeat(args.batch_size, 1, 1, 1).to(device)
    moving = moving_one.repeat(args.batch_size, 1, 1, 1).to(device)

    model = vxm.nn.models.VxmPairwise(
        ndim=2,
        source_channels=1,
        target_channels=1,
        nb_features=(8, 8, 8),
        integration_steps=0,
        device=str(device),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    rows: list[dict[str, float]] = []
    for step in range(1, args.steps + 1):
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

        rows.append(
            {
                "step": float(step),
                "loss": float(loss.detach().cpu()),
                "image_loss": float(image_loss.detach().cpu()),
                "smooth_loss": float(smooth_loss.detach().cpu()),
                "weighted_smooth_loss": float((args.lambda_smooth * smooth_loss).detach().cpu()),
            }
        )

        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"step {step:04d} "
                f"loss={rows[-1]['loss']:.6f} "
                f"image={rows[-1]['image_loss']:.6f} "
                f"smooth={rows[-1]['smooth_loss']:.6f}"
            )

    model.eval()
    with torch.no_grad():
        displacement, warped = model(
            moving[:1],
            fixed[:1],
            return_warped_source=True,
            return_field_type="displacement",
        )
        before_mse = F.mse_loss(moving[:1], fixed[:1])
        after_mse = F.mse_loss(warped, fixed[:1])

    with (args.out_dir / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "loss",
                "image_loss",
                "smooth_loss",
                "weighted_smooth_loss",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "device": str(device),
        "steps": args.steps,
        "size": args.size,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "lambda_smooth": args.lambda_smooth,
        "mse_before": float(before_mse.cpu()),
        "mse_after": float(after_mse.cpu()),
        "mse_improvement_ratio": float((before_mse / after_mse.clamp_min(1e-8)).cpu()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    torch.save(model.state_dict(), args.out_dir / "model.pt")
    save_image(args.out_dir / "fixed.png", fixed[:1], "Fixed")
    save_image(args.out_dir / "moving.png", moving[:1], "Moving")
    save_image(args.out_dir / "warped.png", warped, "Warped")
    save_panel(args.out_dir / "panel.png", fixed[:1], moving[:1], warped)
    save_flow_quiver(args.out_dir / "flow_quiver.png", displacement)
    plot_loss(args.out_dir / "loss_curve.png", rows)

    print(json.dumps(summary, indent=2))
    print(f"Saved outputs to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
