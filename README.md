# How Small Can the Representation Be?

**Learning Without Labels — Individual Assignment**

A reproducible PyTorch implementation and controlled comparison of symmetric fully connected autoencoders with bottleneck dimensions **2, 8, and 16** on 1,797 unlabeled 8×8 handwritten digit images (`digits_autoencoder.csv`).

---

## Key Results Summary

All three models share the same architecture (`64 → 32 (ReLU) → d (Linear) → 32 (ReLU) → 64 (Sigmoid)`), preprocessing (`float32 / 16`), exact MSE objective, optimizer (`Adam`, `lr = 0.005`), batch size (`64`), epochs (`30`), random seed (`42`), and identical mini-batch shuffle order (`torch.Generator().manual_seed(42)`).

| Bottleneck `d` | Compression | Total Params (Enc / Dec) | Best Epoch | Best Val MSE | Held-Out Test MSE | Test RMSE (0–16 px) | Δ Test MSE vs. `d = 2` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2** | 32× (3.1%) | 4,354 (2,146 / 2,208) | 30 | 0.043457 | **0.040117** | 3.205 | baseline |
| **8** | 8× (12.5%) | 4,744 (2,344 / 2,400) | 30 | 0.019686 | **0.018876** | 2.198 | **−52.9%** |
| **16** | 4× (25.0%) | 5,264 (2,608 / 2,656) | 30 | 0.015273 | **0.014087** | 1.899 | **−64.9%** |

- **Fixed reference test IDs (two smallest):** `5` and `13`
- **Worst `d = 2` failure test IDs:** `1264` (`0.1077 → 0.0585 → 0.0239`) and `1505` (`0.0972 → 0.0184 → 0.0148`)
- **Takeaway:** Widening `d` from 2 → 8 captures **81.6%** of the total MSE reduction achieved at `d = 16`, showing strong diminishing returns beyond 8 latent coordinates.

> **Note on learning rate selection:** Before freezing the setup or accessing the test split, `lr ∈ {0.001, 0.002, 0.003, 0.005}` was checked on the **validation split only**. At `lr = 0.001`, `d = 16` was still under-converged after 30 epochs (`0.0366` vs. `0.0355` for `d = 8`). `lr = 0.005` was frozen uniformly for all three models before evaluating the test set.

---

## Repository Structure

```text
autoencoder/
├── data/
│   └── digits_autoencoder.csv          # Expected dataset location (1,797 rows)
├── model.py                            # DigitAutoencoder PyTorch module & param counter
├── train.py                            # Data checks, train/val loop, checkpoint selection
├── evaluate.py                         # Frozen test evaluation, metrics JSON/CSV & plots
├── demo.ipynb                          # End-to-end Jupyter walkthrough of training and evaluation
├── build_report.py                     # Reproducible generator for report.pdf
├── build_slides.py                     # Reproducible generator for slides.pptx
├── models/
│   ├── autoencoder_2.pth               # Lowest-val-loss checkpoint (d = 2)
│   ├── autoencoder_8.pth               # Lowest-val-loss checkpoint (d = 8)
│   └── autoencoder_16.pth              # Lowest-val-loss checkpoint (d = 16)
├── results/
│   ├── training_history.json           # Full per-epoch train/val MSE & config metadata
│   ├── training_history.csv            # Tabular per-epoch loss log
│   ├── evaluation_summary.json         # Test metrics, failure diagnostics & comparisons
│   ├── per_image_test_mse.csv          # Per-image test MSE for all 270 test IDs
│   ├── training_curves.png             # Train & val MSE curves across 30 epochs
│   ├── test_mse.png                    # Val vs. test MSE bars & per-image distributions
│   ├── reference_reconstructions.png   # Test IDs 5 & 13 on fixed [0, 1] grayscale
│   ├── failure_analysis.png            # Worst d=2 IDs 1264 & 1505 + |x − x'| error maps
│   └── latent_space_2d.png             # Unlabeled 2D test latent codes colored by ink density
├── report.pdf                          # 2-page report with embedded figures & analyses
├── slides.pptx                         # 5-slide presentation deck with speaker notes
├── requirements.txt                    # Pinned Python dependencies
└── README.md                           # This file
```

---

## Expected Dataset Location & Verification

Place `digits_autoencoder.csv` at:

```text
data/digits_autoencoder.csv
```

`train.py` automatically verifies:
- Exact schema: `sample_id`, `split`, `pixel_00` … `pixel_63` (row-major 8×8 image)
- Total rows: **1,797**, zero missing values, zero duplicate `sample_id`s
- Exact partitions: `train = 1,257`, `validation = 270`, `test = 270`
- Pixel values: exact integers in `[0, 16]`, converted to `float32` and divided by `16.0` → `[0.0, 1.0]`
- Strict split hygiene: `train.py` never accesses the `test` partition; only `evaluate.py` evaluates it using the frozen checkpoints.

---

## Environment & Package Versions

Tested on Linux (CPU-only, deterministic PyTorch algorithms enabled):

- **Python:** `3.14.4`
- **torch:** `2.16.0+cpu`
- **numpy:** `2.5.5`
- **matplotlib:** `3.11.2`
- **reportlab:** `5.1.3` (used to generate `report.pdf`)
- **python-pptx:** `1.0.2` (used to generate `slides.pptx`)
- **pillow:** `13.0.0`
- **ipykernel:** `7.4.0` (for running `demo.ipynb`)
- **Random seed:** `42` (Python `random`, NumPy, PyTorch, and `DataLoader` `Generator`)

---

## Setup & Run Commands

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install exact pinned dependencies (CPU PyTorch)
pip install --upgrade pip
pip install -r requirements.txt

# 2a. In VS Code, select this environment as the notebook kernel and open demo.ipynb
#     Run All for the complete data, training, test evaluation, and figure workflow.

# 3. Inspect model architecture & parameter counts (optional)
python model.py

# 4. Train d = 2, 8, and 16 models from scratch (train + validation only)
python train.py

# 5. Evaluate frozen best-validation checkpoints on test split & generate all figures
python evaluate.py

# 6. Rebuild the 2-page PDF report and 5-slide PowerPoint deck (optional)
python build_report.py
python build_slides.py
```

The notebook uses the same functions and outputs as the scripts. It expects to be run with the project root as the working directory (or opened from a subdirectory beneath it).

Running `train.py` takes ~25–30 seconds on CPU; `evaluate.py` takes ~5–10 seconds.

---

## References & Disclosure

- scikit-learn Optical Recognition of Handwritten Digits dataset (`load_digits`, Alpaydin & Kaynak, 1998)
- PyTorch Optimization Tutorial (`https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html`)
- Course lecture: *Learning Without Labels — Autoencoders and Representation Learning* (Birhane Gulilat, Dec 2026)
- **AI Assistance Disclosure:** An AI coding assistant (Antigravity / Gemini) was used to help implement the PyTorch scripts, Matplotlib visualizations, ReportLab PDF report, and PowerPoint slides. All reported numbers, checkpoints, and figures were generated by running the submitted reproducible scripts on `data/digits_autoencoder.csv`.
