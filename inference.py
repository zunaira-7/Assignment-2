"""
Generate AFHQ cat images from a checkpoint saved by the notebook Trainer.

Example:
    python inference.py --checkpoint ./model_10k.pt --num_images 2

The checkpoint is expected to contain:
    {"step": training_step, "model": diffusion.state_dict()}
"""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image, make_grid

from diffusion import Diffusion
from unet import Unet


def load_checkpoint(path: Path, device: torch.device):
    """Load the complete checkpoint produced by trainer.py."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(
            "Expected a Trainer checkpoint dictionary containing "
            "'step' and 'model'."
        )

    return checkpoint["model"], checkpoint.get("step", "unknown")


@torch.inference_mode()
def generate(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    denoiser = Unet(
        dim=args.unet_dim,
        dim_mults=tuple(args.unet_dim_mults),
        channels=3,
    )

    diffusion = Diffusion(
        denoiser,
        image_size=args.image_size,
        channels=3,
        timesteps=args.time_steps,
    ).to(device)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path.resolve()}"
        )

    state_dict, training_step = load_checkpoint(checkpoint_path, device)

    # Load the entire Diffusion state dict, including the exact schedule
    # buffers used during training. Strict loading catches mismatches.
    diffusion.load_state_dict(state_dict, strict=True)
    diffusion.eval()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    print(f"Loaded checkpoint: {checkpoint_path.resolve()}")
    print(f"Checkpoint training step: {training_step}")
    print(f"Generating {args.num_images} image(s)...")

    images = diffusion.sample(args.num_images).cpu().clamp(0.0, 1.0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, image_tensor in enumerate(images):
        save_image(
            image_tensor,
            output_dir / f"generated_cat_{index:03d}.png",
        )

    grid = make_grid(images, nrow=args.grid_columns, padding=2)
    grid_path = output_dir / "generated_grid.png"
    save_image(grid, grid_path)

    print(f"Images saved in: {output_dir.resolve()}")
    print(f"Grid: {grid_path.resolve()}")
    print(f"Output tensor shape: {tuple(images.shape)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate AFHQ cat images using a trained DDPM."
    )
    parser.add_argument("--checkpoint", type=str, default="./model_10k.pt")
    parser.add_argument("--num_images", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="./inference_outputs")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--time_steps", type=int, default=50)
    parser.add_argument("--unet_dim", type=int, default=16)
    parser.add_argument(
        "--unet_dim_mults", nargs="+", type=int, default=[1, 2, 4, 8]
    )
    parser.add_argument("--grid_columns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=49)
    args = parser.parse_args()

    if args.num_images < 1:
        parser.error("--num_images must be at least 1")
    if args.image_size < 1 or args.time_steps < 1:
        parser.error("--image_size and --time_steps must be positive")
    return args


if __name__ == "__main__":
    generate(parse_args())
