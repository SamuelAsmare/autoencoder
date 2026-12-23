"""Evaluate clean-trained digit autoencoders against reproducible Gaussian noise."""

from __future__ import annotations

import argparse
import csv
import json  
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
venv_site_packages = PROJECT_ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if venv_site_packages.is_dir() and str(venv_site_packages) not in sys.path:
    sys.path.append(str(venv_site_packages))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import build_autoencoder
from train import (
    BOTTLENECK_DIMS,
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    load_and_verify_dataset,
)

SEED = 42
NOISE_LEVELS = (0.00, 0.10, 0.20, 0.40)
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "bonus" / "results"

MODEL_COLORS = {
    2: "#D55E00",
    8: "#0072B2",
    16: "#009E73",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def add_gaussian_noise(
    x_clean: torch.Tensor,
    sigma: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise and clamp pixels to the normalized range."""
    noise = torch.randn(x_clean.shape, device=x_clean.device, dtype=x_clean.dtype, generator=generator)
    return torch.clamp(x_clean + noise * sigma, 0.0, 1.0)


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def load_checkpoint_model(
    checkpoint_path: Path,
    latent_dim: int,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_autoencoder(
        latent_dim=latent_dim,
        hidden_dim=int(checkpoint["hidden_dim"]),
        input_dim=int(checkpoint.get("input_dim", 64)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict(model: torch.nn.Module, noisy_pixels: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(noisy_pixels).to(device)
    return model(x).cpu().numpy()


def calculate_metrics(clean: np.ndarray, reconstructed: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    diff = clean - reconstructed
    per_image_mse = np.mean(diff ** 2, axis=1)
    per_image_rmse = np.sqrt(per_image_mse)
    per_image_mae = np.mean(np.abs(diff), axis=1)
    overall_mse = float(np.mean(diff ** 2))
    overall_rmse = float(np.sqrt(overall_mse))
    overall_mae = float(np.mean(np.abs(diff)))
    return overall_mse, overall_rmse, overall_mae, per_image_mse, per_image_rmse, per_image_mae


def generate_noisy_inputs(
    clean_pixels: np.ndarray,
    noise_levels: tuple[float, ...],
    seed: int,
    device: torch.device,
) -> dict[float, np.ndarray]:
    set_seed(seed)
    clean = torch.from_numpy(clean_pixels).to(device)
    generator = torch.Generator(device=device.type).manual_seed(seed)
    noisy: dict[float, np.ndarray] = {}
    for sigma in noise_levels:
        if sigma == 0.0:
            noisy[sigma] = clean_pixels.copy()
        else:
            noisy[sigma] = add_gaussian_noise(clean, sigma, generator).cpu().numpy()
    return noisy


def plot_noisy_reconstructions(
    clean_pixels: np.ndarray,
    test_ids: np.ndarray,
    noisy_inputs: dict[float, np.ndarray],
    reconstructions: dict[int, dict[float, np.ndarray]],
    out_path: Path,
) -> None:
    sample_indices = [int(np.where(test_ids == sid)[0][0]) for sid in np.sort(test_ids)[:6]]
    sigmas = (0.10, 0.20, 0.40)
    fig, axes = plt.subplots(len(sample_indices), 7, figsize=(15.5, 11.5), constrained_layout=True)

    column_titles = ["Clean"]
    for sigma in sigmas:
        column_titles.extend([f"Noisy σ={sigma:.2f}", f"Recon. σ={sigma:.2f}"])

    for row, sample_idx in enumerate(sample_indices):
        images = [clean_pixels[sample_idx].reshape(8, 8)]
        for sigma in sigmas:
            images.append(noisy_inputs[sigma][sample_idx].reshape(8, 8))
            images.append(reconstructions[16][sigma][sample_idx].reshape(8, 8))

        for col, image in enumerate(images):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(column_titles[col], fontsize=9.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"Test ID {int(test_ids[sample_idx])}", fontsize=9)

    fig.suptitle("Noisy Inputs and d=16 Reconstructions Against Original Clean Images", fontsize=13, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_robustness_curves(metrics: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.2), constrained_layout=True)
    for latent_dim in BOTTLENECK_DIMS:
        rows = [r for r in metrics if r["latent_dim"] == latent_dim]
        rows.sort(key=lambda r: r["noise_sigma"])
        ax.plot(
            [r["noise_sigma"] for r in rows],
            [r["test_mse"] for r in rows],
            marker="o",
            linewidth=2.2,
            color=MODEL_COLORS[latent_dim],
            label=f"d = {latent_dim}",
        )
    ax.set_xlabel("Gaussian noise standard deviation σ")
    ax.set_ylabel("Test MSE against original clean images")
    ax.set_title("Gaussian Noise Robustness of Clean-Trained Autoencoders")
    ax.set_xticks(NOISE_LEVELS)
    ax.legend(title="Latent dimension")
    ax.grid(True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_heatmaps(
    clean_pixels: np.ndarray,
    test_ids: np.ndarray,
    reconstructions: dict[int, dict[float, np.ndarray]],
    out_path: Path,
) -> None:
    selected_ids = [int(x) for x in np.sort(test_ids)[:3]]
    sigmas = (0.10, 0.20, 0.40)
    fig, axes = plt.subplots(3, 9, figsize=(16.5, 6.2), constrained_layout=True)
    im = None

    for row, latent_dim in enumerate(BOTTLENECK_DIMS):
        for sample_col, sample_id in enumerate(selected_ids):
            sample_idx = int(np.where(test_ids == sample_id)[0][0])
            clean = clean_pixels[sample_idx].reshape(8, 8)
            for sigma_idx, sigma in enumerate(sigmas):
                col = sample_col * 3 + sigma_idx
                ax = axes[row, col]
                recon = reconstructions[latent_dim][sigma][sample_idx].reshape(8, 8)
                im = ax.imshow(np.abs(clean - recon), cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"ID {sample_id}\nσ={sigma:.2f}", fontsize=8.5)
                if col == 0:
                    ax.set_ylabel(f"d = {latent_dim}", fontsize=10, fontweight="bold")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.65, pad=0.012)
        cbar.set_label("Absolute error |clean − reconstruction|")
    fig.suptitle("Absolute Reconstruction Error Heatmaps", fontsize=13, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(metrics: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=False, constrained_layout=True)
    sigmas = list(NOISE_LEVELS)
    x = np.arange(len(sigmas))
    width = 0.23

    for ax, metric_key, metric_label in (
        (axes[0], "test_mse", "MSE"),
        (axes[1], "test_rmse", "RMSE"),
        (axes[2], "test_mae", "MAE"),
    ):
        for i, latent_dim in enumerate(BOTTLENECK_DIMS):
            values = []
            for sigma in sigmas:
                row = next(r for r in metrics if r["latent_dim"] == latent_dim and r["noise_sigma"] == sigma)
                values.append(row[metric_key])
            ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=f"d = {latent_dim}",
                color=MODEL_COLORS[latent_dim],
                edgecolor="#222222",
                linewidth=0.6,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{sigma:.2f}" for sigma in sigmas])
        ax.set_xlabel("Noise σ")
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.legend(fontsize=8)

    fig.suptitle("Reconstruction Error Metrics Across Models and Noise Levels", fontsize=13, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_experiment(data_path: Path, models_dir: Path, results_dir: Path, seed: int = SEED) -> dict[str, Any]:
    set_seed(seed)
    setup_plot_style()
    device = torch.device("cpu")
    results_dir.mkdir(parents=True, exist_ok=True)

    partitions, dataset_stats = load_and_verify_dataset(data_path)
    test_pixels = partitions["test"]["pixels"]
    test_ids = partitions["test"]["sample_id"]
    noisy_inputs = generate_noisy_inputs(test_pixels, NOISE_LEVELS, seed, device)

    metrics: list[dict[str, Any]] = []
    reconstructions: dict[int, dict[float, np.ndarray]] = {}
    per_image_rows: list[dict[str, Any]] = []
    model_configs: dict[str, Any] = {}
    checkpoint_paths: dict[str, str] = {}

    print(f"Evaluating {len(test_pixels)} held-out test images with noise levels {list(NOISE_LEVELS)}:")
    for latent_dim in BOTTLENECK_DIMS:
        checkpoint_path = models_dir / f"autoencoder_{latent_dim}.pth"
        model, checkpoint = load_checkpoint_model(checkpoint_path, latent_dim, device)
        model_configs[str(latent_dim)] = {
            "latent_dim": latent_dim,
            "hidden_dim": int(checkpoint["hidden_dim"]),
            "input_dim": int(checkpoint.get("input_dim", 64)),
            "parameter_counts": checkpoint["parameter_counts"],
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_val_loss": float(checkpoint["best_val_loss"]),
        }
        checkpoint_paths[str(latent_dim)] = str(checkpoint_path.relative_to(PROJECT_ROOT))
        reconstructions[latent_dim] = {}

        for sigma in NOISE_LEVELS:
            reconstructed = predict(model, noisy_inputs[sigma], device)
            reconstructions[latent_dim][sigma] = reconstructed
            mse, rmse, mae, image_mse, image_rmse, image_mae = calculate_metrics(test_pixels, reconstructed)
            row = {
                "model_type": f"autoencoder_{latent_dim}",
                "latent_dim": latent_dim,
                "noise_sigma": sigma,
                "test_mse": mse,
                "test_rmse": rmse,
                "test_mae": mae,
            }
            metrics.append(row)

            for i, sample_id in enumerate(test_ids):
                per_image_rows.append(
                    {
                        "sample_id": int(sample_id),
                        "model_type": f"autoencoder_{latent_dim}",
                        "latent_dim": latent_dim,
                        "noise_sigma": sigma,
                        "mse": float(image_mse[i]),
                        "rmse": float(image_rmse[i]),
                        "mae": float(image_mae[i]),
                    }
                )

            print(
                f"d={latent_dim:2d} sigma={sigma:.2f} "
                f"MSE={mse:.8f} RMSE={rmse:.8f} MAE={mae:.8f}"
            )

    fieldnames = ["model_type", "latent_dim", "noise_sigma", "test_mse", "test_rmse", "test_mae"]
    with (results_dir / "noise_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in metrics)

    per_image_fields = ["sample_id", "model_type", "latent_dim", "noise_sigma", "mse", "rmse", "mae"]
    with (results_dir / "per_image_noise_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=per_image_fields)
        writer.writeheader()
        writer.writerows(per_image_rows)

    summary = {
        "experiment_name": "Robustness Evaluation Against Gaussian Noise",
        "dataset": {
            "path": str(data_path.relative_to(PROJECT_ROOT)),
            "total_images": dataset_stats["total_images"],
            "num_pixels": dataset_stats["num_pixels"],
            "image_shape": [8, 8],
            "split_counts": dataset_stats["split_counts"],
            "evaluated_split": "test",
            "evaluated_image_count": int(len(test_pixels)),
            "normalized_range": [0.0, 1.0],
        },
        "model_configs": model_configs,
        "noise_levels": list(NOISE_LEVELS),
        "random_seed": seed,
        "evaluation": {
            "target": "original clean test images",
            "metrics": ["MSE", "RMSE", "MAE"],
            "rows": metrics,
        },
        "checkpoint_paths": checkpoint_paths,
        "artifacts": {
            "noisy_reconstructions": "noisy_reconstructions.png",
            "noise_robustness": "noise_robustness.png",
            "error_heatmaps": "error_heatmaps.png",
            "model_comparison": "model_comparison.png",
            "noise_metrics": "noise_metrics.csv",
            "per_image_noise_metrics": "per_image_noise_metrics.csv",
        },
    }
    with (results_dir / "noise_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_noisy_reconstructions(
        test_pixels,
        test_ids,
        noisy_inputs,
        reconstructions,
        results_dir / "noisy_reconstructions.png",
    )
    plot_robustness_curves(metrics, results_dir / "noise_robustness.png")
    plot_error_heatmaps(test_pixels, test_ids, reconstructions, results_dir / "error_heatmaps.png")
    plot_model_comparison(metrics, results_dir / "model_comparison.png")

    print(f"Saved bonus experiment artifacts to {results_dir}/")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test frozen autoencoders against Gaussian noise.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiment(args.data, args.models_dir, args.results_dir, args.seed)


if __name__ == "__main__":
    main()
