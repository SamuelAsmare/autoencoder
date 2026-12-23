"""Evaluate frozen autoencoder checkpoints on the held-out test split and generate figures.

Loads only the saved lowest-validation-loss checkpoints from `models/`, evaluates exact MSE
across all 270 held-out test images and 64 pixels, reports per-image failure cases driven by
the d=2 bottleneck, and saves all plots and structured metrics in `results/`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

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
    DEFAULT_RESULTS_DIR,
    PROJECT_ROOT,
    load_and_verify_dataset,
)

# Colorblind-safe palette consistent across all figures.
MODEL_COLORS = {
    2: "#D55E00",   # vermilion
    8: "#0072B2",   # blue
    16: "#009E73",  # bluish green
}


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
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct a DigitAutoencoder from a saved checkpoint file."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run `python train.py` first."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_autoencoder(
        latent_dim=int(ckpt["latent_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        input_dim=int(ckpt.get("input_dim", 64)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_test(
    model: torch.nn.Module,
    test_pixels: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reconstructions [N, 64] and latent vectors [N, d] for test images."""
    x = torch.from_numpy(test_pixels).to(device)
    z = model.encode(x)
    x_hat = model.decode(z)
    return x_hat.cpu().numpy(), z.cpu().numpy()


def plot_training_curves(history: dict[str, Any], out_path: Path) -> None:
    """Plot epoch-by-epoch training and validation MSE for all three bottleneck dimensions."""
    models = history["models"]
    all_losses = [v for m in models for v in (m["train_losses"] + m["val_losses"])]
    y_min = max(0.0, min(all_losses) * 0.88)
    y_max = max(all_losses) * 1.05

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), sharey=True, constrained_layout=True)

    for ax, m in zip(axes, models):
        d = m["latent_dim"]
        color = MODEL_COLORS[d]
        epochs = np.arange(1, len(m["train_losses"]) + 1)
        best_ep = m["best_epoch"]
        best_val = m["best_val_loss"]

        ax.plot(epochs, m["train_losses"], label="Train MSE", color=color, linewidth=2.1)
        ax.plot(
            epochs,
            m["val_losses"],
            label="Validation MSE",
            color="#222222",
            linestyle="--",
            linewidth=1.9,
        )
        ax.axvline(best_ep, color=color, linestyle=":", linewidth=1.3, alpha=0.8)
        ax.scatter(
            [best_ep],
            [best_val],
            color="#FFD700",
            edgecolor="#222222",
            s=95,
            zorder=5,
            marker="*",
            label=f"Selected (ep {best_ep}: {best_val:.4f})",
        )

        ax.set_title(f"Bottleneck d = {d} ({m['parameter_counts']['total']:,} params)")
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, len(epochs) + 0.9)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_ylim(y_min, y_max)
        ax.legend(loc="upper right", fontsize=8.3)

    axes[0].set_ylabel("Mean Squared Error (normalized [0, 1] scale)")
    fig.suptitle(
        "Training and Validation Reconstruction Loss Across Bottleneck Dimensions (Seed 42, 30 Epochs)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_test_mse(summary: dict[str, Any], per_image_mse: dict[int, np.ndarray], worst_ids: list[int], test_ids: np.ndarray, out_path: Path) -> None:
    """Plot overall test MSE by bottleneck dimension and per-image test MSE distribution."""
    dims = [m["latent_dim"] for m in summary["models"]]
    test_mses = [m["test_mse"] for m in summary["models"]]
    val_mses = [m["best_val_mse"] for m in summary["models"]]
    params = [m["total_params"] for m in summary["models"]]
    colors = [MODEL_COLORS[d] for d in dims]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.0, 1.2]}, constrained_layout=True
    )

    # Panel A: Aggregate Test MSE vs Validation MSE
    x = np.arange(len(dims))
    width = 0.36
    bars_val = ax1.bar(
        x - width / 2, val_mses, width, label="Best Val MSE", color="#A0A8B0", edgecolor="#333333", linewidth=0.7
    )
    bars_test = ax1.bar(
        x + width / 2, test_mses, width, label="Test MSE (270 imgs)", color=colors, edgecolor="#222222", linewidth=0.8
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"d = {d}\n({p:,} params)" for d, p in zip(dims, params)])
    ax1.set_ylabel("Mean Squared Error (all images × 64 pixels)")
    ax1.set_title("(a) Validation vs. Held-Out Test MSE")
    ax1.set_ylim(0, max(max(val_mses), max(test_mses)) * 1.24)
    ax1.legend(loc="upper right", fontsize=8.8)

    for b in bars_val:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.0008, f"{h:.4f}", ha="center", va="bottom", fontsize=7.9, color="#444444")
    for b in bars_test:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.0008, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel B: Per-image MSE distribution across all 270 test images
    rng = np.random.default_rng(42)
    data = [per_image_mse[d] for d in dims]
    bp = ax2.boxplot(
        data,
        positions=x,
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
        whiskerprops={"color": "#444444"},
        capprops={"color": "#444444"},
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
        patch.set_edgecolor(c)
        patch.set_linewidth(1.3)

    worst_mask = np.isin(test_ids, worst_ids)
    for i, d in enumerate(dims):
        jitter = rng.uniform(-0.14, 0.14, size=len(test_ids))
        ax2.scatter(
            x[i] + jitter[~worst_mask],
            per_image_mse[d][~worst_mask],
            s=11,
            color=colors[i],
            alpha=0.35,
            linewidths=0,
        )
        # Highlight the two worst d=2 test images across all three models.
        for marker, wid in zip(["^", "s"], worst_ids):
            idx = int(np.where(test_ids == wid)[0][0])
            ax2.scatter(
                [x[i]],
                [per_image_mse[d][idx]],
                s=58,
                color="#E69F00" if marker == "^" else "#CC79A7",
                edgecolor="#111111",
                linewidth=0.9,
                marker=marker,
                zorder=5,
                label=f"Worst d=2 ID {wid}" if i == 0 else None,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"d = {d}" for d in dims])
    ax2.set_ylabel("Per-Image Test MSE (mean over 64 pixels)")
    ax2.set_title("(b) Per-Image Test MSE Distribution (n = 270)")
    ax2.set_ylim(0, max(per_image_mse[2]) * 1.12)
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.suptitle(
        "Held-Out Test Reconstruction Quality Improves Strongly with Bottleneck Size",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction_grid(
    sample_ids: list[int],
    test_ids: np.ndarray,
    test_pixels: np.ndarray,
    recons: dict[int, np.ndarray],
    per_image_mse: dict[int, np.ndarray],
    title: str,
    subtitle: str,
    out_path: Path,
    show_abs_error: bool = False,
) -> None:
    """Plot original and reconstructed 8x8 digits with identical [0, 1] grayscale range."""
    cols = ["Original", "d = 2", "d = 8", "d = 16"]
    n_samples = len(sample_ids)
    n_rows = n_samples * 2 if show_abs_error else n_samples
    if show_abs_error:
        fig_h = 2.3 * n_rows
        fig = plt.figure(figsize=(10.2, fig_h))
        gs = fig.add_gridspec(
            n_rows, 5, width_ratios=[1, 1, 1, 1, 0.08], hspace=0.34, wspace=0.14,
            left=0.07, right=0.90, top=0.89, bottom=0.06,
        )
        axes = np.empty((n_rows, 4), dtype=object)
        for r in range(n_rows):
            for c in range(4):
                axes[r, c] = fig.add_subplot(gs[r, c])
        cax_gray = fig.add_subplot(gs[0, 4])
        cax_err = fig.add_subplot(gs[1, 4])
    else:
        fig_h = 2.65 * n_rows
        fig = plt.figure(figsize=(9.8, fig_h))
        gs = fig.add_gridspec(
            n_rows, 5, width_ratios=[1, 1, 1, 1, 0.08], hspace=0.32, wspace=0.14,
            left=0.07, right=0.89, top=0.82, bottom=0.10,
        )
        axes = np.empty((n_rows, 4), dtype=object)
        for r in range(n_rows):
            for c in range(4):
                axes[r, c] = fig.add_subplot(gs[r, c])
        cax_gray = fig.add_subplot(gs[:, 4])
        cax_err = None

    im_gray = None
    im_err = None

    for s_idx, sid in enumerate(sample_ids):
        row_idx = s_idx * 2 if show_abs_error else s_idx
        arr_idx = int(np.where(test_ids == sid)[0][0])
        orig_img = test_pixels[arr_idx].reshape(8, 8)

        # Row of reconstructions
        for c_idx, col_label in enumerate(cols):
            ax = axes[row_idx, c_idx]
            if c_idx == 0:
                img = orig_img
                label_txt = f"ID {sid}\n(original)"
            else:
                d = BOTTLENECK_DIMS[c_idx - 1]
                img = recons[d][arr_idx].reshape(8, 8)
                mse_val = per_image_mse[d][arr_idx]
                label_txt = f"MSE = {mse_val:.4f}"

            im_gray = ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.8)
            if row_idx == 0:
                ax.set_title(col_label, fontsize=11, fontweight="bold", pad=6)
            ax.set_xlabel(label_txt, fontsize=9, labelpad=4)
            if c_idx == 0:
                ax.set_ylabel(f"Test ID {sid}", fontsize=10, fontweight="bold", labelpad=6)

        # Optional absolute error row
        if show_abs_error:
            err_row = row_idx + 1
            for c_idx in range(4):
                ax = axes[err_row, c_idx]
                if c_idx == 0:
                    ax.axis("off")
                    ax.text(
                        0.5,
                        0.5,
                        f"ID {sid}\n|orig − recon|\nerror map\n(same scale)",
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        color="#333333",
                        transform=ax.transAxes,
                    )
                else:
                    d = BOTTLENECK_DIMS[c_idx - 1]
                    diff_img = np.abs(orig_img - recons[d][arr_idx].reshape(8, 8))
                    im_err = ax.imshow(diff_img, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_edgecolor("#444444")
                        spine.set_linewidth(0.8)
                    ax.set_xlabel(f"max |err| = {diff_img.max():.2f}", fontsize=8.6, labelpad=4)

    if im_gray is not None:
        cbar = fig.colorbar(im_gray, cax=cax_gray)
        cbar.set_label("Normalized intensity [0, 1]", fontsize=8.8)

    if show_abs_error and im_err is not None and cax_err is not None:
        cbar2 = fig.colorbar(im_err, cax=cax_err)
        cbar2.set_label("Absolute error |x − x̂|", fontsize=8.8)

    fig.suptitle(f"{title}\n{subtitle}", fontsize=11.8, fontweight="bold", y=0.965)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_latent_2d(
    latents_2d: np.ndarray,
    test_pixels: np.ndarray,
    test_ids: np.ndarray,
    ref_ids: list[int],
    worst_ids: list[int],
    out_path: Path,
) -> None:
    """Visualize unlabeled 2D latent codes colored by mean pixel intensity (no digit labels used)."""
    ink_density = test_pixels.mean(axis=1)
    fig, ax = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)

    sc = ax.scatter(
        latents_2d[:, 0],
        latents_2d[:, 1],
        c=ink_density,
        cmap="viridis",
        s=34,
        alpha=0.82,
        edgecolor="#222222",
        linewidth=0.3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Mean normalized pixel intensity (ink density)")

    for sid in ref_ids:
        idx = int(np.where(test_ids == sid)[0][0])
        ax.scatter(
            [latents_2d[idx, 0]],
            [latents_2d[idx, 1]],
            s=115,
            facecolor="none",
            edgecolor="#0072B2",
            linewidth=2.2,
            zorder=5,
        )
        ax.annotate(
            f"Ref ID {sid}",
            (latents_2d[idx, 0], latents_2d[idx, 1]),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#004C78",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.85, "edgecolor": "#0072B2"},
        )

    for sid in worst_ids:
        idx = int(np.where(test_ids == sid)[0][0])
        ax.scatter(
            [latents_2d[idx, 0]],
            [latents_2d[idx, 1]],
            s=125,
            facecolor="none",
            edgecolor="#D55E00",
            linewidth=2.3,
            zorder=6,
        )
        ax.annotate(
            f"Fail ID {sid}",
            (latents_2d[idx, 0], latents_2d[idx, 1]),
            xytext=(7, -14),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#9C3F00",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.85, "edgecolor": "#D55E00"},
        )

    ax.set_xlabel("Latent coordinate z₁")
    ax.set_ylabel("Latent coordinate z₂")
    ax.set_title("2D Latent Space of Held-Out Test Images (n = 270, No Labels Used)")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def describe_sample(
    sid: int,
    test_ids: np.ndarray,
    test_pixels: np.ndarray,
    recons: dict[int, np.ndarray],
    per_image_mse: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Compute quantitative pixel and error diagnostics for a single test image."""
    idx = int(np.where(test_ids == sid)[0][0])
    orig = test_pixels[idx].reshape(8, 8)
    info: dict[str, Any] = {
        "sample_id": int(sid),
        "mean_intensity": float(orig.mean()),
        "std_intensity": float(orig.std()),
        "active_pixels_gt_0_5": int((orig > 0.5).sum()),
        "nonzero_pixels": int((orig > 0.0).sum()),
        "models": {},
    }
    for d in BOTTLENECK_DIMS:
        rec = recons[d][idx].reshape(8, 8)
        diff = orig - rec
        sq = diff * diff
        worst_r, worst_c = np.unravel_index(int(np.argmax(sq)), (8, 8))
        info["models"][str(d)] = {
            "mse": float(per_image_mse[d][idx]),
            "rmse_raw_0_16": float(np.sqrt(per_image_mse[d][idx]) * 16.0),
            "mae": float(np.abs(diff).mean()),
            "max_abs_error": float(np.abs(diff).max()),
            "worst_pixel_rc": [int(worst_r), int(worst_c)],
            "worst_pixel_orig": float(orig[worst_r, worst_c]),
            "worst_pixel_recon": float(rec[worst_r, worst_c]),
        }
    return info

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved autoencoder checkpoints on the test split and generate figures."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV dataset.")
    parser.add_argument(
        "--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Directory with saved checkpoints."
    )
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory for output figures/JSON."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_plot_style()
    device = torch.device("cpu")
    args.results_dir.mkdir(parents=True, exist_ok=True)

    history_path = args.results_dir / "training_history.json"
    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found at {history_path}. Run `python train.py` first."
        )
    with history_path.open("r", encoding="utf-8") as f:
        history = json.load(f)

    partitions, dataset_stats = load_and_verify_dataset(args.data)
    test_ids = partitions["test"]["sample_id"]
    test_pixels = partitions["test"]["pixels"]

    # Two smallest test IDs as fixed reference.
    ref_ids = [int(x) for x in np.sort(test_ids)[:2]]

    recons: dict[int, np.ndarray] = {}
    latents: dict[int, np.ndarray] = {}
    per_image_mse: dict[int, np.ndarray] = {}
    model_summaries: list[dict[str, Any]] = []

    print("Evaluating frozen best-validation checkpoints on test split (270 images x 64 pixels):")
    for d in BOTTLENECK_DIMS:
        ckpt_path = args.models_dir / f"autoencoder_{d}.pth"
        model, ckpt = load_checkpoint_model(ckpt_path, device)
        x_hat, z = predict_test(model, test_pixels, device)
        sq_diff = (x_hat - test_pixels) ** 2
        img_mse = sq_diff.mean(axis=1)
        overall_mse = float(sq_diff.mean())

        recons[d] = x_hat
        latents[d] = z
        per_image_mse[d] = img_mse

        model_summaries.append(
            {
                "latent_dim": d,
                "compression_ratio": float(64 / d),
                "retained_fraction": float(d / 64),
                "total_params": int(ckpt["parameter_counts"]["total"]),
                "encoder_params": int(ckpt["parameter_counts"]["encoder"]),
                "decoder_params": int(ckpt["parameter_counts"]["decoder"]),
                "best_epoch": int(ckpt["best_epoch"]),
                "best_val_mse": float(ckpt["best_val_loss"]),
                "test_mse": overall_mse,
                "test_rmse_norm": float(np.sqrt(overall_mse)),
                "test_rmse_raw_0_16": float(np.sqrt(overall_mse) * 16.0),
                "per_image_mse_min": float(img_mse.min()),
                "per_image_mse_median": float(np.median(img_mse)),
                "per_image_mse_std": float(img_mse.std()),
                "per_image_mse_p95": float(np.percentile(img_mse, 95)),
                "per_image_mse_max": float(img_mse.max()),
                "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
            }
        )
        print(
            f"  d={d:2d} | params={ckpt['parameter_counts']['total']:,} | "
            f"best_ep={ckpt['best_epoch']:2d} | val_mse={ckpt['best_val_loss']:.6f} | "
            f"test_mse={overall_mse:.6f} | RMSE(0-16)={np.sqrt(overall_mse)*16:.3f} | "
            f"median_img_mse={np.median(img_mse):.6f} | max_img_mse={img_mse.max():.6f}"
        )

    # Two highest per-image MSE examples from the d=2 model.
    worst_order = np.argsort(per_image_mse[2])[::-1]
    worst_ids = [int(test_ids[i]) for i in worst_order[:2]]

    print(f"\nFixed reference test IDs (two smallest): {ref_ids}")
    print(f"Failure-analysis test IDs (two highest d=2 MSE): {worst_ids}")

    ref_details = [describe_sample(sid, test_ids, test_pixels, recons, per_image_mse) for sid in ref_ids]
    worst_details = [describe_sample(sid, test_ids, test_pixels, recons, per_image_mse) for sid in worst_ids]

    for label, details in [("Reference", ref_details), ("Failure", worst_details)]:
        print(f"\n{label} sample details:")
        for item in details:
            m2, m8, m16 = item["models"]["2"], item["models"]["8"], item["models"]["16"]
            print(
                f"  ID {item['sample_id']:4d} | mean_int={item['mean_intensity']:.3f} | "
                f"active(>0.5)={item['active_pixels_gt_0_5']:2d}/64 | "
                f"MSE d=2: {m2['mse']:.5f}, d=8: {m8['mse']:.5f}, d=16: {m16['mse']:.5f}"
            )

    # Relative improvements across bottleneck sizes.
    mse_map = {m["latent_dim"]: m["test_mse"] for m in model_summaries}
    comparisons = {
        "d2_to_d8_abs_reduction": float(mse_map[2] - mse_map[8]),
        "d2_to_d8_pct_reduction": float((mse_map[2] - mse_map[8]) / mse_map[2] * 100.0),
        "d8_to_d16_abs_reduction": float(mse_map[8] - mse_map[16]),
        "d8_to_d16_pct_reduction": float((mse_map[8] - mse_map[16]) / mse_map[8] * 100.0),
        "d2_to_d16_abs_reduction": float(mse_map[2] - mse_map[16]),
        "d2_to_d16_pct_reduction": float((mse_map[2] - mse_map[16]) / mse_map[2] * 100.0),
        "param_delta_d2_to_d8": int(model_summaries[1]["total_params"] - model_summaries[0]["total_params"]),
        "param_delta_d8_to_d16": int(model_summaries[2]["total_params"] - model_summaries[1]["total_params"]),
        "param_delta_d2_to_d16": int(model_summaries[2]["total_params"] - model_summaries[0]["total_params"]),
    }

    summary = {
        "config": history["config"],
        "dataset": dataset_stats,
        "reference_test_ids": ref_ids,
        "worst_d2_test_ids": worst_ids,
        "models": model_summaries,
        "comparisons": comparisons,
        "reference_details": ref_details,
        "failure_details": worst_details,
        "matplotlib_version": matplotlib.__version__,
    }

    # Save structured summaries.
    with (args.results_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (args.results_dir / "per_image_test_mse.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "mse_d2", "mse_d8", "mse_d16", "is_reference", "is_worst_d2"])
        for i, sid in enumerate(test_ids):
            sid_int = int(sid)
            writer.writerow(
                [
                    sid_int,
                    f"{per_image_mse[2][i]:.8f}",
                    f"{per_image_mse[8][i]:.8f}",
                    f"{per_image_mse[16][i]:.8f}",
                    int(sid_int in ref_ids),
                    int(sid_int in worst_ids),
                ]
            )

    # Generate all figures.
    plot_training_curves(history, args.results_dir / "training_curves.png")
    plot_test_mse(summary, per_image_mse, worst_ids, test_ids, args.results_dir / "test_mse.png")
    plot_reconstruction_grid(
        sample_ids=ref_ids,
        test_ids=test_ids,
        test_pixels=test_pixels,
        recons=recons,
        per_image_mse=per_image_mse,
        title="Fixed Reference Test Reconstructions (Two Smallest Test IDs)",
        subtitle="Identical grayscale range [0, 1] across all models and originals",
        out_path=args.results_dir / "reference_reconstructions.png",
        show_abs_error=False,
    )
    plot_reconstruction_grid(
        sample_ids=worst_ids,
        test_ids=test_ids,
        test_pixels=test_pixels,
        recons=recons,
        per_image_mse=per_image_mse,
        title="Failure Analysis: Two Highest Per-Image MSE Test Examples for d = 2",
        subtitle="Reconstructions (grayscale [0, 1]) paired with absolute error maps |x − x̂| (scale [0, 1])",
        out_path=args.results_dir / "failure_analysis.png",
        show_abs_error=True,
    )
    plot_latent_2d(
        latents_2d=latents[2],
        test_pixels=test_pixels,
        test_ids=test_ids,
        ref_ids=ref_ids,   
        worst_ids=worst_ids,
        out_path=args.results_dir / "latent_space_2d.png",
    )
    print(f"\nSaved evaluation summary and figures to {args.results_dir}/.")


if __name__ == "__main__":
    main()
