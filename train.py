"""Train and validate fully connected digit autoencoders for bottlenecks 2, 8, and 16.

Strictly separates data splits: this script only trains on the `train` split (1,257 images)
and selects checkpoints using the `validation` split (270 images). The `test` split (270 images)
is verified for integrity during data loading but is never used for training, tuning, or
checkpoint selection. Final held-out evaluation is performed separately in `evaluate.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import build_autoencoder

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "digits_autoencoder.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

EXPECTED_SPLIT_COUNTS = {
    "train": 1257,
    "validation": 270,
    "test": 270,
}
EXPECTED_TOTAL = 1797
PIXEL_COLUMNS = [f"pixel_{i:02d}" for i in range(64)]
EXPECTED_COLUMNS = ["sample_id", "split", *PIXEL_COLUMNS]

BOTTLENECK_DIMS = (2, 8, 16)
HIDDEN_DIM = 32
EPOCHS = 30
BATCH_SIZE = 64
# Selected from {1e-3, 2e-3, 3e-3, 5e-3} using validation loss only before freezing setup.
LEARNING_RATE = 5e-3
SEED = 42


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible initialization and CPU execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def load_and_verify_dataset(csv_path: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load digits_autoencoder.csv, verify schema/counts/ranges, and normalize pixels to [0, 1]."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place digits_autoencoder.csv in the data/ directory."
        )

    sample_ids: list[int] = []
    splits: list[str] = []
    pixel_rows: list[list[float]] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise ValueError(
                f"Unexpected CSV columns. Expected {EXPECTED_COLUMNS[:5]}...{EXPECTED_COLUMNS[-2:]}, "
                f"got {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader, start=1):
            if any(v is None or v == "" for v in row.values()):
                raise ValueError(f"Missing value detected at CSV row {row_idx}.")
            sample_ids.append(int(row["sample_id"]))
            splits.append(row["split"].strip())
            raw_vals = [float(row[col]) for col in PIXEL_COLUMNS]
            pixel_rows.append(raw_vals)

    ids_arr = np.asarray(sample_ids, dtype=np.int64)
    splits_arr = np.asarray(splits, dtype=object)
    pixels_raw = np.asarray(pixel_rows, dtype=np.float32)

    if len(ids_arr) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} rows, found {len(ids_arr)}.")
    if len(np.unique(ids_arr)) != len(ids_arr):
        raise ValueError("Duplicate sample_id values detected.")
    if not np.isfinite(pixels_raw).all():
        raise ValueError("Non-finite pixel values detected.")
    if not np.all(pixels_raw == np.floor(pixels_raw)):
        raise ValueError("Non-integer pixel values detected before normalization.")

    raw_min = int(pixels_raw.min())
    raw_max = int(pixels_raw.max())
    if raw_min < 0 or raw_max > 16:
        raise ValueError(f"Pixel values out of expected [0, 16] range: min={raw_min}, max={raw_max}.")

    split_counts: dict[str, int] = {}
    partitions: dict[str, dict[str, np.ndarray]] = {}
    pixels_norm = pixels_raw / 16.0

    for split_name, expected_count in EXPECTED_SPLIT_COUNTS.items():
        mask = splits_arr == split_name
        count = int(mask.sum())
        split_counts[split_name] = count
        if count != expected_count:
            raise ValueError(
                f"Split '{split_name}' has {count} images; expected {expected_count}."
            )
        partitions[split_name] = {
            "sample_id": ids_arr[mask],
            "pixels": pixels_norm[mask],
        }

    # Ensure no unexpected split labels exist.
    unexpected_splits = sorted(set(splits_arr.tolist()) - set(EXPECTED_SPLIT_COUNTS.keys()))
    if unexpected_splits:
        raise ValueError(f"Unexpected split labels found: {unexpected_splits}")

    norm_min = float(pixels_norm.min())
    norm_max = float(pixels_norm.max())

    stats = {
        "total_images": len(ids_arr),
        "num_pixels": pixels_raw.shape[1],
        "split_counts": split_counts,
        "raw_pixel_min": raw_min,
        "raw_pixel_max": raw_max,
        "normalized_pixel_min": norm_min,
        "normalized_pixel_max": norm_max,
        "all_integer_raw": True,
        "missing_values": 0,
        "duplicate_sample_ids": 0,
        "sample_id_min": int(ids_arr.min()),
        "sample_id_max": int(ids_arr.max()),
        "train_pixel_mean": float(partitions["train"]["pixels"].mean()),
        "train_pixel_std": float(partitions["train"]["pixels"].std()),
    }
    return partitions, stats


@torch.no_grad()
def evaluate_mse(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute exact mean squared error averaged over all images and pixels in a DataLoader."""
    model.eval()
    total_sq_error = 0.0
    total_elements = 0
    for (batch_x,) in loader:
        batch_x = batch_x.to(device)
        recon = model(batch_x)
        diff = recon - batch_x
        total_sq_error += float((diff * diff).sum().item())
        total_elements += diff.numel()
    return total_sq_error / total_elements


def train_one_model(
    latent_dim: int,
    train_pixels: np.ndarray,
    val_pixels: np.ndarray,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    models_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train one DigitAutoencoder from scratch under identical conditions and save best checkpoint."""
    set_seed(seed)

    model = build_autoencoder(latent_dim=latent_dim, hidden_dim=hidden_dim, input_dim=64).to(device)
    param_counts = model.count_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss(reduction="sum")

    train_dataset = TensorDataset(torch.from_numpy(train_pixels))
    val_dataset = TensorDataset(torch.from_numpy(val_pixels))

    # Dedicated generator seeded identically for every bottleneck dimension so batch order matches.
    shuffle_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_sq_error = 0.0
        running_elements = 0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss_sum = criterion(recon, batch_x)
            loss_mean = loss_sum / batch_x.numel()
            loss_mean.backward()
            optimizer.step()

            running_sq_error += float(loss_sum.item())
            running_elements += batch_x.numel()

        train_mse = running_sq_error / running_elements
        val_mse = evaluate_mse(model, val_loader, device)

        train_losses.append(train_mse)
        val_losses.append(val_mse)

        # Strictly '<' guarantees the earliest epoch is selected on exact ties.
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state_dict is not None, "Checkpoint selection failed to capture a state_dict."

    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / f"autoencoder_{latent_dim}.pth"
    checkpoint = {
        "model_state_dict": best_state_dict,
        "input_dim": 64,
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "activation": "ReLU",
        "output_activation": "Sigmoid",
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "criterion": "MSELoss",
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "shuffle_policy": "shuffle=True with torch.Generator().manual_seed(seed)",
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "parameter_counts": param_counts,
    }
    torch.save(checkpoint, checkpoint_path)

    return {
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
        "parameter_counts": param_counts,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_epoch_train_loss": train_losses[best_epoch - 1],
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "train_losses": train_losses,
        "val_losses": val_losses,
        "checkpoint_path": str(checkpoint_path.relative_to(PROJECT_ROOT)),
    }


def save_training_history(
    results: list[dict[str, Any]],
    dataset_stats: dict[str, Any],
    config: dict[str, Any],
    results_dir: Path,
) -> None:
    """Persist training metadata and per-epoch loss histories as JSON and CSV."""
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "training_history.json"
    payload = {
        "config": config,
        "dataset": dataset_stats,
        "models": results,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = results_dir / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["latent_dim", "epoch", "train_mse", "val_mse", "is_best_epoch"])
        for model_res in results:
            d = model_res["latent_dim"]
            best_ep = model_res["best_epoch"]
            for ep, (tr, va) in enumerate(
                zip(model_res["train_losses"], model_res["val_losses"]), start=1
            ):
                writer.writerow([d, ep, f"{tr:.8f}", f"{va:.8f}", int(ep == best_ep)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train fully connected autoencoders for latent dimensions 2, 8, and 16."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV dataset.")
    parser.add_argument(
        "--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory for saved checkpoints."
    )
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory for logs and curves."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Training epochs per model.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Adam learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM, help="Hidden layer width.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")

    print("Loading and verifying dataset...")
    partitions, dataset_stats = load_and_verify_dataset(args.data)
    print(
        f"  Total: {dataset_stats['total_images']} images x {dataset_stats['num_pixels']} pixels | "
        f"Splits: {dataset_stats['split_counts']} | "
        f"Raw pixel range: [{dataset_stats['raw_pixel_min']}, {dataset_stats['raw_pixel_max']}] | "
        f"Normalized: [{dataset_stats['normalized_pixel_min']:.1f}, {dataset_stats['normalized_pixel_max']:.1f}]"
    )
    print("  NOTE: test split is NOT accessed during training or checkpoint selection.")

    train_pixels = partitions["train"]["pixels"]
    val_pixels = partitions["validation"]["pixels"]

    config = {
        "architecture": f"64 -> {args.hidden_dim} -> d -> {args.hidden_dim} -> 64",
        "hidden_dim": args.hidden_dim,
        "latent_dims": list(BOTTLENECK_DIMS),
        "activation": "ReLU",
        "output_activation": "Sigmoid",
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "loss_function": "MSELoss (exact mean over all images and pixels)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "shuffle_policy": "DataLoader(shuffle=True, generator=torch.Generator().manual_seed(seed))",
        "checkpoint_selection": "Lowest validation MSE (earliest epoch on ties)",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }

    results: list[dict[str, Any]] = []
    for d in BOTTLENECK_DIMS:
        print(f"\nTraining autoencoder with bottleneck d={d}...")
        res = train_one_model(
            latent_dim=d,
            train_pixels=train_pixels,
            val_pixels=val_pixels,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            models_dir=args.models_dir,
            device=device,
        )
        results.append(res)
        print(
            f"  Params: {res['parameter_counts']['total']:,} "
            f"(enc={res['parameter_counts']['encoder']:,}, dec={res['parameter_counts']['decoder']:,}) | "
            f"Best epoch: {res['best_epoch']:2d} | "
            f"Best val MSE: {res['best_val_loss']:.6f} | "
            f"Epoch-{res['best_epoch']} train MSE: {res['best_epoch_train_loss']:.6f} | "
            f"Final epoch train/val MSE: {res['final_train_loss']:.6f} / {res['final_val_loss']:.6f}"
        )

    save_training_history(results, dataset_stats, config, args.results_dir)
    print(f"\nSaved checkpoints to {args.models_dir}/ and training logs to {args.results_dir}/.")


if __name__ == "__main__":
    main()
