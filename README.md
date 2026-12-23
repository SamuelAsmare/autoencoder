# How Small Can the Representation Be?

**Learning Without Labels — Individual Assignment**

A reproducible PyTorch implementation and controlled comparison of symmetric fully connected autoencoders with bottleneck dimensions **2, 8, and 16** on 1,797 unlabeled 8×8 handwritten digit images (`digits_autoencoder.csv`).

---

## 1. Key Results Summary

All three models share the same experimental setup:

- **Architecture:** `64 → 32 (ReLU) → d (Linear) → 32 (ReLU) → 64 (Sigmoid)`
- **Preprocessing:** `float32 / 16`
- **Loss function:** Mean Squared Error (MSE)
- **Optimizer:** Adam (`lr = 0.005`)
- **Batch size:** `64`
- **Training epochs:** `30`
- **Random seed:** `42`
- **Mini-batch shuffle:** Identical order using `torch.Generator().manual_seed(42)`

### Model Performance Comparison

| Bottleneck | Compression | Parameters | Best Epoch | Val MSE | Test MSE | Test RMSE (px) | Δ Test MSE |
|:----------:|:-----------:|-----------:|:----------:|--------:|---------:|---------------:|-----------:|
| **2**  | 32× (3.1%)  | 4,354 | 30 | 0.043457 | **0.040117** | 3.205 | Baseline |
| **8**  | 8× (12.5%)  | 4,744 | 30 | 0.019686 | **0.018876** | 2.198 | **−52.9%** |
| **16** | 4× (25.0%)  | 5,264 | 30 | 0.015273 | **0.014087** | 1.899 | **−64.9%** |

### Parameter Breakdown

| Bottleneck | Encoder Parameters | Decoder Parameters | Total Parameters |
|:----------:|-------------------:|-------------------:|-----------------:|
| 2  | 2,146 | 2,208 | 4,354 |
| 8  | 2,344 | 2,400 | 4,744 |
| 16 | 2,608 | 2,656 | 5,264 |

### Key Findings

- **Fixed reference test IDs:** `5` and `13` (the two smallest test IDs).
- **Worst d = 2 failure test IDs:** `1264` and `1505`.
  - ID `1264`: MSE improved from `0.1077` to `0.0585` to `0.0239`.
  - ID `1505`: MSE improved from `0.0972` to `0.0184` to `0.0148`.
- **Main takeaway:** Increasing the bottleneck from 2 to 8 captures **81.6%** of the total MSE reduction achieved at d = 16, showing diminishing returns beyond 8 latent coordinates.

> **Note on learning rate selection:** Before freezing the experimental setup or accessing the test split, learning rates in `{0.001, 0.002, 0.003, 0.005}` were evaluated using the validation split only. At `lr = 0.001`, d = 16 was still under-converged after 30 epochs (`0.0366` versus `0.0355` for d = 8). Therefore, `lr = 0.005` was selected and frozen uniformly for all three models before evaluating the test set.

---

## 2. Repository Structure

```text
autoencoder/
│
├── data/
│   └── digits_autoencoder.csv
│
├── models/
│   ├── autoencoder_2.pth
│   ├── autoencoder_8.pth
│   └── autoencoder_16.pth
│
├── results/
│   ├── training_history.json
│   ├── training_history.csv
│   ├── evaluation_summary.json
│   ├── per_image_test_mse.csv
│   ├── training_curves.png
│   ├── test_mse.png
│   ├── reference_reconstructions.png
│   ├── failure_analysis.png
│   └── latent_space_2d.png
│
├── model.py
├── train.py
├── evaluate.py
├── demo.ipynb
├── build_report.py
├── build_slides.py
├── requirements.txt
├── report.pdf
├── slides.pptx
└── README.md
```

### Main Files and Their Responsibilities

| File / Directory | Responsibility |
|---|---|
| `data/` | Contains the handwritten digit dataset. |
| `models/` | Stores trained PyTorch model checkpoints. |
| `results/` | Stores evaluation metrics, training logs, and visualizations. |
| `model.py` | Defines the autoencoder architecture and parameter counter. |
| `train.py` | Performs data validation, training, validation, and checkpoint selection. |
| `evaluate.py` | Evaluates frozen checkpoints on the test split and generates metrics and plots. |
| `demo.ipynb` | Provides an end-to-end Jupyter notebook walkthrough. |
| `build_report.py` | Generates the PDF report. |
| `build_slides.py` | Generates the PowerPoint presentation. |
| `requirements.txt` | Lists the required Python dependencies. |
| `report.pdf` | Contains the two-page assignment report. |
| `slides.pptx` | Contains the five-slide presentation deck. |

---

## 3. Expected Dataset Location and Verification

Place the dataset at:

```text
data/digits_autoencoder.csv
```

The training script (`train.py`) automatically verifies the dataset before training.

### Dataset Validation

| Property | Expected Value |
|---|---|
| Total samples | 1,797 |
| Input features | 64 pixels |
| Image dimensions | 8 × 8 |
| Training samples | 1,257 |
| Validation samples | 270 |
| Test samples | 270 |
| Missing values | 0 |
| Duplicate sample IDs | 0 |
| Pixel value range | Integer values from 0 to 16 |

### Dataset Schema

The CSV file contains:

- `sample_id`: Unique identifier for each image.
- `split`: Dataset partition (`train`, `validation`, or `test`).
- `pixel_00` through `pixel_63`: The 64 pixel values representing an 8×8 grayscale image in row-major order.

### Preprocessing

The original pixel values range from 0 to 16.

They are converted to `float32` and normalized by dividing by 16:

\[
X_{\text{normalized}} = \frac{X}{16.0}
\]

Therefore, the normalized pixel values fall within:

\[
X_{\text{normalized}}\in[0,1]
\]

### Data Leakage Prevention

The project follows strict dataset split hygiene:

1. `train.py` accesses only the training and validation partitions.
2. The validation partition is used for checkpoint selection.
3. The test partition is not accessed during training or model selection.
4. `evaluate.py` evaluates the frozen best-validation checkpoints on the test partition.

This ensures that the final test results provide an independent evaluation of the trained models.

---

## 4. Autoencoder Architecture

All three models use the same symmetric fully connected architecture, with only the bottleneck dimension changing.

### Architecture

\[
64\rightarrow32\rightarrow d\rightarrow32\rightarrow64
\]

Where:

\[
d\in\{2,8,16\}
\]

### Encoder

The encoder compresses the original 64-dimensional input into a smaller latent representation.

\[
64\rightarrow32\rightarrow d
\]

- Input layer: 64 neurons.
- Hidden layer: 32 neurons with ReLU activation.
- Latent layer: d neurons with linear activation.

### Decoder

The decoder reconstructs the original input from the compressed latent representation.

\[
d\rightarrow32\rightarrow64
\]

- Input: d latent values.
- Hidden layer: 32 neurons with ReLU activation.
- Output layer: 64 neurons with Sigmoid activation.

### Bottleneck Comparison

| Bottleneck | Latent Representation | Compression Ratio |
|:----------:|:---------------------:|:-----------------:|
| 2  | 2 numbers | 32× |
| 8  | 8 numbers | 8× |
| 16 | 16 numbers | 4× |

The experiment investigates how much reconstruction information can be preserved when the original 64-dimensional representation is compressed into increasingly smaller latent spaces.

---

## 5. Environment and Package Versions

The project was tested on Linux using CPU-only execution with deterministic PyTorch algorithms enabled.

### Software Environment

| Component | Version |
|---|---|
| Operating System | Linux |
| Python | 3.14.4 |
| PyTorch | 2.16.0+cpu |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2 |
| ReportLab | 5.1.3 |
| python-pptx | 1.0.2 |
| Pillow | 13.0.0 |
| ipykernel | 7.4.0 |

### Reproducibility Configuration

The random seed is fixed at:

```python
SEED = 42
```

It is applied to:

- Python `random`
- NumPy
- PyTorch
- DataLoader generator

The DataLoader uses:

```python
torch.Generator().manual_seed(42)
```

This ensures identical mini-batch shuffle order across the three model experiments.

---

## 6. Setup and Installation

### Step 1. Clone the Repository

```bash
git clone https://github.com/SamuelAsmare/autoencoder.git
cd autoencoder
```

### Step 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Step 3. Activate the Environment

```bash
source .venv/bin/activate
```

### Step 4. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5. Select the Jupyter Kernel in VS Code

1. Open the project in VS Code.
2. Open `demo.ipynb`.
3. Click the kernel selector in the top-right corner.
4. Select the Python interpreter from `.venv`.
5. Run the notebook cells.

---

## 7. Running the Project

The following commands execute the complete project workflow.

### 1. Inspect the Model Architecture

```bash
python model.py
```

Displays the model architecture and parameter counts.

### 2. Train the Autoencoders

```bash
python train.py
```

Trains the three autoencoders using the training and validation partitions.

The trained checkpoints are saved in:

```text
models/
├── autoencoder_2.pth
├── autoencoder_8.pth
└── autoencoder_16.pth
```

### 3. Evaluate the Models

```bash
python evaluate.py
```

Evaluates the frozen checkpoints on the test partition and generates:

- Test reconstruction metrics.
- Per-image test MSE.
- Model comparison results.
- Training and evaluation visualizations.
- Reference reconstruction comparisons.
- Failure analysis.
- Latent space visualization.

### 4. Generate the PDF Report

```bash
python build_report.py
```

Generates:

```text
report.pdf
```

### 5. Generate the PowerPoint Presentation

```bash
python build_slides.py
```

Generates:

```text
slides.pptx
```

### 6. Run the Complete Jupyter Notebook

Open:

```text
demo.ipynb
```

Select the `.venv` kernel and use **Run All** to execute the complete data, training, evaluation, and visualization workflow.

---

## 8. Expected Runtime

Approximate execution times on the tested CPU environment:

| Script | Expected Runtime |
|---|---:|
| `model.py` | A few seconds |
| `train.py` | 25–30 seconds |
| `evaluate.py` | 5–10 seconds |
| `build_report.py` | Depends on report generation |
| `build_slides.py` | Depends on slide generation |

Actual execution times depend on the machine and environment.

---

## 9. Bonus Experiment: Robustness Evaluation Against Gaussian Noise

This bonus experiment evaluates the three already-trained autoencoders under controlled Gaussian-noise perturbations. It does **not** train, fine-tune, or modify the checkpoints. It uses only the held-out test partition of 270 normalized 8x8 digit images.

### Purpose and Noise Model

Gaussian noise simulates random pixel-level measurement or sensor disturbances. For a clean normalized image $x \in [0,1]^{64}$, a noisy copy is generated with:

\[
x_{\mathrm{noisy}}=\operatorname{clamp}(x+\epsilon,0,1),
\qquad
\epsilon=\sigma z,\quad z\sim\mathcal{N}(0,I)
\]

The noise standard deviations are `0.00` (clean baseline), `0.10` (low), `0.20` (medium), and `0.40` (high). Seed `42` controls generation, and one identical noisy tensor is reused across the d=2, d=8, and d=16 models at each noise level.

### Existing Models and Evaluation

The experiment loads `models/autoencoder_2.pth`, `models/autoencoder_8.pth`, and `models/autoencoder_16.pth`, restores their `model_state_dict`, and places each model in evaluation mode. Reconstruction quality is measured against the original clean test images:

- **MSE:** mean squared pixel error over all test images and pixels
- **RMSE:** square root of MSE
- **MAE:** mean absolute pixel error

Per-image MSE, RMSE, and MAE are also retained for all 270 test images.

### Running the Experiment

From the project root:

```bash
python bonus/noise_experiment.py
```

The standalone script creates the following files in `bonus/results/`:

- `noisy_reconstructions.png`
- `noise_robustness.png`
- `error_heatmaps.png`
- `model_comparison.png`
- `noise_metrics.csv`
- `per_image_noise_metrics.csv`
- `noise_summary.json`

The same experiment is integrated into `autoencoder.ipynb` after the original evaluation. Run the notebook from top to bottom to reproduce the data verification, original workflow, bonus experiment, tables, and displayed figures.

### Actual Measured Findings

| Latent dimension | σ=0.00 MSE | σ=0.10 MSE | σ=0.20 MSE | σ=0.40 MSE |
|:----------------:|-----------:|-----------:|-----------:|-----------:|
| 2 | 0.04011718 | 0.04160896 | 0.04638445 | 0.05880823 |
| 8 | 0.01887598 | 0.02164485 | 0.02957640 | 0.05527663 |
| 16 | 0.01408736 | 0.01626209 | 0.02412569 | 0.04893660 |

Every model's reconstruction error increases as Gaussian noise increases. The d=16 model has the lowest MSE, RMSE, and MAE at every tested noise level. The d=2 model has the highest absolute MSE at each noisy level, so it is the least robust of the three in this setting.

The d=16 model improves absolute clean reconstruction and remains best under noise, but larger latent capacity does not make it immune to degradation: its MSE increases from `0.01408736` to `0.04893660` from sigma 0.00 to 0.40. This is a 247.4% relative increase, compared with 46.6% for d=2 and 192.9% for d=8. Baseline size strongly affects relative comparisons, so absolute and relative degradation should be considered separately.

### Limitations

The findings are limited to 270 held-out test images, a single fixed random seed, four zero-mean Gaussian-noise levels, and frozen checkpoints trained only on clean images. The experiment does not test all possible noise realizations, spatially correlated noise, occlusion, adversarial noise, or repeated denoising behavior. It cannot establish that larger latent capacity is universally more robust.
