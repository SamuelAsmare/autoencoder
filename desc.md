# Complete Autoencoder Project Workflow: File-Based and Function-Based

We will understand your project in two levels:

1. **File-based pipeline:** Which file runs first, what it receives, what it produces, and which file comes next.
2. **Function-based pipeline:** Inside each Python file, which class or function calls which other function, and what happens internally.

Then we will connect all the functions into one complete execution flow.

# 1. File-based pipeline

First, understand the relationship between all the files.

## Complete project pipeline

**Input dataset**

`data/digits_autoencoder.csv`

**1. `model.py`**

Defines the neural network architecture.

Imported by the training and evaluation scripts.

**2. `train.py`**

Loads and verifies data, trains three models, validates them and saves checkpoints.

**Model checkpoints**

`models/`

Three .pth files

**Training history**

`results/`

JSON and CSV

**3. `evaluate.py`**

Loads saved checkpoints, evaluates the test set and generates five visualizations.

**Evaluation results**

`evaluation_summary.json`

`per_image_test_mse.csv`

**Figures**

`results/*.png`

Five plots

**4. `build_report.py`**

Produces `report.pdf`

**5. `build_slides.py`**

Produces `slides.pptx`

---

**6. `autoencoder.ipynb`**

Interactive notebook that imports and calls functions from the Python scripts. It is an alternative way to explore and run the workflow, not another independent training implementation.

## 1.1 What does each file do?

| File | Main responsibility | Output |
|--------|--------|--------|
| `model.py` | Defines neural network | Model objects |
| `train.py` | Trains models | `.pth`, training history |
| `evaluate.py` | Evaluates models | Metrics and plots |
| `build_report.py` | Generates report | `report.pdf` |
| `build_slides.py` | Generates presentation | `slides.pptx` |
| `autoencoder.ipynb` | Interactive workflow | Uses the other scripts |

An important distinction:

- `model.py` defines what the model looks like.
- `train.py` teaches the model.
- `evaluate.py` measures what it learned.
- `build_report.py` and `build_slides.py` communicate the findings.

---

# 2. Function-based pipeline

Now let's go inside each file.

We will list every class and function identified in your project outline, explain its responsibility, and show how the functions connect.

## File 1: `model.py` — Neural network definition

This file defines the architecture of your autoencoder.

It does not train the model. It only defines how information flows through the network.

### Class: `DigitAutoencoder`

```
class DigitAutoencoder(nn.Module):
```



This is your main neural network class.

It inherits from `nn.Module`, which is PyTorch's base class for neural networks.

Its responsibility is to define the encoder, bottleneck and decoder.

It contains four methods:

### 1. `encode(x)`

**Purpose:** Compress the input image.

Input:

```
x: [batch_size, 64]
```



For a batch size of 64:

```
[64, 64]
```



Output:

```
z: [batch_size, d]
```



For bottleneck size 8:

```
[64, 8]
```



Conceptually:

[
64\rightarrow32\rightarrow d
]

### 2. `decode(z)`

**Purpose:** Reconstruct the image from the compressed representation.

Input:

```
z: [64, 8]
```



Output:

```
reconstructed: [64, 64]
```



Conceptually:

[
d\rightarrow32\rightarrow64
]

The output contains 64 reconstructed pixel values per image.

### 3. `forward(x)`

**Purpose:** Define the complete forward propagation process.

It calls:

```
z = self.encode(x)reconstructed = self.decode(z)return reconstructed
```



This means whenever you write:

```
reconstructed = model(images)
```



PyTorch calls `forward()` automatically.

The complete flow is:

```
model(images)
      |
      ▼
forward(images)
      |
      ├── encode(images)
      |       |
      |       ▼
      |    latent z
      |
      ├── decode(z)
      |       |
      |       ▼
      |    reconstructed images
      |
      ▼
return reconstructed
```



### 4. `count_parameters()`

**Purpose:** Count the trainable parameters in the network.

It counts:

- Encoder parameters.
- Decoder parameters.
- Total parameters.

For your architecture:

[
Parameters=4224+65d
]

For example:

| Bottleneck | Parameters |
|--------|--------|
| 2 | 4,354 |
| 8 | 4,744 |
| 16 | 5,264 |

This function helps you understand the size of each model.

### Function: `build_autoencoder()`

```
build_autoencoder(    latent_dim,    hidden_dim=32,    input_dim=64)
```



**Purpose:** Create an instance of `DigitAutoencoder`.

Instead of repeating the model construction code throughout your project, other scripts call this helper.

For example:

```
model = build_autoencoder(latent_dim=8)
```



This creates the 8-dimensional autoencoder.

**Complete `model.py` call relationship**

`build_autoencoder(d)`

Creates `DigitAutoencoder`

`forward(x)`

`encode(x)`

`decode(z)`

`count_parameters()` is another method available on the model instance.

**What should you remember?**

`model.py` defines the model. It does not decide how many epochs to train, how to split the dataset, or when to save checkpoints.

Those responsibilities belong to `train.py`.

---

## File 2: `train.py` — Data preparation and training

This is the main training script.

It coordinates:

1. Random seed configuration.
2. Dataset loading.
3. Data verification.
4. Preprocessing.
5. DataLoader creation.
6. Model creation.
7. Training.
8. Validation.
9. Checkpoint saving.
10. Training history saving.

Let's examine its functions in the order they are used.

### 1. `set_seed(seed)`

**Purpose:** Make the experiment reproducible.

It controls randomness in:

- Python.
- NumPy.
- PyTorch.

Your project uses:

```
set_seed(42)
```



Why?

Because model weights are initialized randomly and training data is shuffled.

Using the same seed helps you reproduce the experiment.

### 2. `load_and_verify_dataset(csv_path)`

**Purpose:** Load and check the dataset before training.

It reads:

```
data/digits_autoencoder.csv
```



It checks:

- Required columns exist.
- Expected number of images exists.
- No missing values.
- No duplicate sample IDs.
- Pixel values are integers between 0 and 16.
- Dataset splits have the expected sizes.

Then it normalizes the pixel values:

[
X_{\text{normalized}}=\frac{X}{16}
]

It returns the prepared data needed by the training and evaluation scripts.

For example:

```
Training:   1257 × 64
Validation:  270 × 64
Test:        270 × 64
```



Notice that `sample_id` and `split` are not passed into the neural network.

Only the pixel values are used as input.

### 3. `evaluate_mse(model, loader, device)`

**Purpose:** Calculate the reconstruction MSE across an entire dataset.

This function is used for training and validation monitoring.

Its internal workflow is conceptually:

```
Receive model and data loader
          |
          ▼
Put model in evaluation mode
          |
          ▼
Disable gradient calculation
          |
          ▼
Loop through batches
          |
          ▼
Reconstruct images
          |
          ▼
Calculate squared errors
          |
          ▼
Accumulate total squared error
          |
          ▼
Divide by total number of pixels
          |
          ▼
Return dataset-level MSE
```



An important detail in your implementation is that it uses summed squared errors and divides by the total number of pixels.

This avoids incorrectly giving the smaller final batch the same weight as a full batch.

### 4. `train_one_model(...)`

(Main training function)

This is the most important function in `train.py`.

It trains one autoencoder.

For example:

```
train_one_model(latent_dim=2, ...)
```



trains the 2-dimensional autoencoder.

Then the function is called again for 8 and 16.

What happens inside?

**Step A: Create the model**

```
model = build_autoencoder(latent_dim=d)
```



This calls the factory function from `model.py`.

**Step B: Configure the optimizer**

```
optimizer = torch.optim.Adam(    model.parameters(),    lr=0.005)
```



Adam receives the trainable parameters of the model.

**Step C: Configure the loss function**

```
criterion = torch.nn.MSELoss(reduction="sum")
```



The implementation uses the summed squared error and normalizes it by the number of pixels when computing the mean loss.

**Step D: Train over epochs**

```
for epoch in range(epochs):
```



For each epoch, it processes every training batch.

Inside each batch:

```
optimizer.zero_grad()reconstructed = model(batch_x)loss = criterion(reconstructed, batch_x)loss.backward()optimizer.step()
```



Let's connect this to the concepts you have already learned:

| Operation | Meaning |
|--------|--------|
| `zero_grad()` | Clear old gradients |
| `model(batch_x)` | Forward propagation |
| `criterion(...)` | Calculate reconstruction error |
| `backward()` | Backpropagation |
| `step()` | Update weights and biases |

**Step E: Evaluate the model**

After the training batches finish, it calculates:

- Training MSE.
- Validation MSE.

Validation does not update the weights.

**Step F: Save the best checkpoint**

The function compares the current validation MSE with the best validation MSE seen so far.

If the current one is lower, it saves the model parameters.

For example:

```
models/autoencoder_2.pth
```



This is how the best-performing checkpoint is selected.

### 5. `save_training_history(...)`

**Purpose:** Save information about the training experiment.

It saves:

- Training configuration.
- Dataset statistics.
- Training loss for each epoch.
- Validation loss for each epoch.
- Best checkpoint information.

It generates:

```
results/training_history.json
results/training_history.csv
```



Why save this?

Because later, `evaluate.py` needs training history to generate training curves.

### 6. `parse_args()`

**Purpose:** Read command-line arguments.

For example:

```
python train.py --epochs 30 --batch-size 64 --lr 0.005
```



This function reads the values provided by the user and makes them available to the script.

It allows you to change training settings without modifying the source code.

### 7. `main()`

(Training script entry point)

This function coordinates the other training functions.

Its responsibility is not to implement every operation itself. It calls the functions that perform the individual tasks.

Conceptually:

```
def main():    args = parse_args()    set_seed(args.seed)    data = load_and_verify_dataset(args.data)    for d in (2, 8, 16):        train_one_model(            latent_dim=d,            ...        )    save_training_history(...)
```



The exact argument names and returned data structures depend on the implementation.

### Complete `train.py` call graph

**`main()`**

`parse_args()`

`set_seed()`

`load_and_verify_dataset()`

**Loop over d = 2, 8, 16**

`train_one_model()`

`build_autoencoder()` from `model.py`

**Training loop: forward → MSE → backward → optimizer update**

`evaluate_mse()`

Train and validation monitoring

Save best `.pth`

Model checkpoint

`save_training_history()`

One important detail: `evaluate_mse()` is called by `train_one_model()` to monitor training and validation performance. It is not the same as the final test evaluation performed in `evaluate.py`.

---

## File 3: `evaluate.py` — Testing and visualization

Now training is complete.

You have three saved models:

```
models/
├── autoencoder_2.pth
├── autoencoder_8.pth
└── autoencoder_16.pth
```



The responsibility of `evaluate.py` is to load these models and investigate their reconstruction performance on the test set.

It also generates the figures used in your report.

### 1. `setup_plot_style()`

**Purpose:** Configure Matplotlib.

It establishes consistent:

- Fonts.
- Figure styling.
- Grid appearance.
- Spacing.
- DPI.

Why?

You want all five figures to look consistent.

### 2. `load_checkpoint_model(checkpoint_path, device)`

**Purpose:** Load a previously trained model.

It performs these operations:

1. Determine the model architecture.
2. Create a model instance using `build_autoencoder()`.
3. Load saved weights from the `.pth` file.
4. Move the model to the appropriate device.
5. Switch to evaluation mode.

For example:

```
model = load_checkpoint_model(    "models/autoencoder_8.pth",    device)
```



The model is now ready for inference.

Remember: this function does not train the model again.

### 3. `predict_test(model, test_pixels, device)`

**Purpose:** Generate reconstructed test images and their latent representations.

It returns two important outputs:

```
reconstructions: [270, 64]
latent_vectors:  [270, d]
```



Why do we need both?

- Reconstructions help us visually inspect image quality.
- Latent vectors help us understand what the encoder has learned.

### 4. `plot_training_curves(history, out_path)`

**Purpose:** Visualize training and validation MSE across epochs.

It reads the saved training history.

It creates:

```
results/training_curves.png
```



This helps answer:

- Did the model learn?
- Did the loss decrease?
- Was there evidence of overfitting?
- Which epoch achieved the best validation loss?

### 5. `plot_test_mse(...)`

**Purpose:** Compare the reconstruction errors of the models.

It creates:

```
results/test_mse.png
```



It includes comparisons of validation and test MSE and per-image test error distributions.

It helps us understand which bottleneck performed best.

### 6. `plot_reconstruction_grid(...)`

**Purpose:** Display original and reconstructed images together.

This is a reusable plotting function.

Your project calls it twice:

**First call:**

```
results/reference_reconstructions.png
```



Compares reference images with IDs 5 and 13.

**Second call:**

```
results/failure_analysis.png
```



Compares failure cases with IDs 1264 and 1505, including pixel error maps.

Why is it reusable?

Because both figures need the same fundamental plotting logic. The function receives different image IDs and plotting options.

### 7. `plot_latent_2d(...)`

**Purpose:** Visualize the two-dimensional latent representations.

It uses the two values produced by the 2-dimensional encoder:

[
z=[z_1,z_2]
]

Each image becomes one point in a 2D coordinate system.

It creates:

```
results/latent_space_2d.png
```



Your project colors points by mean pixel brightness, not by digit labels.

### 8. `describe_sample(...)`

**Purpose:** Analyze the reconstruction of one image in detail.

It calculates:

- Mean intensity.
- Number of active pixels.
- MSE.
- RMSE in the original 0–16 scale.
- MAE.
- Maximum pixel error.
- Location of the worst pixel.

For example, if one image has a high MSE, this function helps investigate where the reconstruction failed.

### 9. `parse_args()`

**Purpose:** Read command-line options.

For example, it reads:

- Dataset location.
- Models directory.
- Results directory.

### 10. `main()`

(Evaluation script entry point)

This function coordinates the entire evaluation process.

Its high-level execution is:

```
def main():    args = parse_args()    setup_plot_style()    data = load_and_verify_dataset(args.data)    history = load_training_history(...)    for d in (2, 8, 16):        model = load_checkpoint_model(...)        reconstructions, latent = predict_test(...)        # Calculate test metrics    # Save evaluation results    # Generate five figures
```



The dataset loader is imported from `train.py`, so preprocessing is consistent between training and evaluation.

It saves:

```
results/
├── evaluation_summary.json
└── per_image_test_mse.csv
```



And generates five figures.

### Complete `evaluate.py` call graph

**`main()`**

`parse_args()`

`setup_plot_style()`

`load_and_verify_dataset()` from `train.py`

Load training history

**Loop over three checkpoints**

`load_checkpoint_model()`

`predict_test()`

Calculate test MSE, per-image errors and diagnostics using `describe_sample()`

Save JSON and CSV results

**Generate plots**

- `plot_training_curves()`
- `plot_test_mse()`
- `plot_reconstruction_grid()` — reference
- `plot_reconstruction_grid()` — failures
- `plot_latent_2d()`

---

## File 4: `build_report.py` — PDF generation

This script takes the evaluation results and figures and turns them into a PDF report.

It does not train or evaluate the model.

It focuses on presenting the findings.

### 1. `scaled_image(path, max_w, max_h)`

**Purpose:** Insert an image into the PDF while preserving its aspect ratio.

For example, your training curve might be wider than the available report space.

This helper resizes it so it fits without distortion.

### 2. `build_styles()`

**Purpose:** Define text styles for the report.

Examples:

- Main title.
- Section headings.
- Body text.
- Captions.
- Table headers.
- Table cells.

### 3. `section_bar(text, styles)`

**Purpose:** Generate a numbered section heading with a line underneath.

It helps organize the report visually.

### 4. `build_report()`

(Main PDF generator)

This is the main function.

It:

1. Reads `evaluation_summary.json`.
2. Reads the generated figures.
3. Creates result tables.
4. Adds failure analysis.
5. Adds limitations.
6. Adds the downstream evaluation discussion.
7. Builds the final PDF.

Output:

```
report.pdf
```



### Call graph

```
build_report()
    |
    ├── build_styles()
    |
    ├── Read evaluation_summary.json
    |
    ├── section_bar()
    |
    ├── scaled_image()
    |
    └── Generate report.pdf
```



---

## File 5: `build_slides.py` — PowerPoint generation

This script creates your five-slide presentation.

It reads the evaluation results and uses the generated figures.

Again, it does not train the model.

### 1. `add_bg(slide, color)`

Sets the background color of a slide.

### 2. `add_header(slide, kicker, title, slide_num, total)`

Adds:

- Header.
- Title.
- Accent line.
- Footer.
- Slide number.

### 3. `add_card(...)`

Creates a rounded card to group related information.

### 4. `add_text_block(...)`

Adds formatted text and bullet points.

### 5. `add_scaled_pic(...)`

Inserts an image into a defined area without distorting its aspect ratio.

### 6. `set_cell(...)`

Formats a PowerPoint table cell.

It handles font, fill, padding and alignment.

### 7. `add_notes(slide, text)`

Adds speaker notes to the slide.

These notes contain talking points and presentation timing.

### 8. `build_slides()`

(Main PowerPoint generator)

This function:

1. Reads `evaluation_summary.json`.
2. Creates a presentation.
3. Creates five slides.
4. Adds text, tables and figures.
5. Adds speaker notes.
6. Saves the PowerPoint.

Output:

```
slides.pptx
```



### Call graph

```
build_slides()
    |
    ├── Read evaluation_summary.json
    |
    ├── For each slide:
    |       |
    |       ├── add_bg()
    |       ├── add_header()
    |       ├── add_card()
    |       ├── add_text_block()
    |       ├── add_scaled_pic()
    |       ├── set_cell()
    |       └── add_notes()
    |
    └── Save slides.pptx
```



---

## File 6: `autoencoder.ipynb` — Interactive notebook

Your notebook is different from the other scripts.

It is not another independent implementation of the model.

It provides an interactive environment where you can execute the project in sections.

According to your project outline, it has six sequential sections:

| Section | What happens |
|--------|--------|
| 1. Setup | Import packages and configure the environment |
| 2. Data | Load and inspect the dataset |
| 3. Architecture | Create and inspect the autoencoder |
| 4. Training | Run or skip training using `RUN_TRAINING` |
| 5. Evaluation | Evaluate saved checkpoints |
| 6. Results | Display plots and takeaways |

The notebook calls functions from:

- `model.py`
- `train.py`
- `evaluate.py`

This is useful because you can inspect intermediate outputs rather than only running a complete script from the terminal.

---

# 3. Complete list of classes and functions

Here is the consolidated inventory of all the named project classes and functions from your supplied project outline.

## `model.py`

| Type | Name |
|--------|--------|
| Class | `DigitAutoencoder` |
| Method | `encode()` |
| Method | `decode()` |
| Method | `forward()` |
| Method | `count_parameters()` |
| Function | `build_autoencoder()` |

## `train.py`

| Type | Name |
|--------|--------|
| Function | `set_seed()` |
| Function | `load_and_verify_dataset()` |
| Function | `evaluate_mse()` |
| Function | `train_one_model()` |
| Function | `save_training_history()` |
| Function | `parse_args()` |
| Function | `main()` |

## `evaluate.py`

| Type | Name |
|--------|--------|
| Function | `setup_plot_style()` |
| Function | `load_checkpoint_model()` |
| Function | `predict_test()` |
| Function | `plot_training_curves()` |
| Function | `plot_test_mse()` |
| Function | `plot_reconstruction_grid()` |
| Function | `plot_latent_2d()` |
| Function | `describe_sample()` |
| Function | `parse_args()` |
| Function | `main()` |

## `build_report.py`

| Type | Name |
|--------|--------|
| Function | `scaled_image()` |
| Function | `build_styles()` |
| Function | `section_bar()` |
| Function | `build_report()` |

## `build_slides.py`

| Type | Name |
|--------|--------|
| Function | `add_bg()` |
| Function | `add_header()` |
| Function | `add_card()` |
| Function | `add_text_block()` |
| Function | `add_scaled_pic()` |
| Function | `set_cell()` |
| Function | `add_notes()` |
| Function | `build_slides()` |

**Project inventory**

# 1

Main class

# 28

Named functions and methods

Six Python/notebook files are covered. The count includes the four methods of `DigitAutoencoder`, and excludes imported library functions and notebook cell-level code.

# 4. The most important thing: Understand the execution order

Now imagine you execute your project from the terminal.

```
python train.py
```



What actually happens?

Let's follow the execution.

### Stage A: Python starts `train.py`

Python first executes the imports and definitions.

It imports:

```
from model import build_autoencoder
```



This makes the model factory available.

It defines all the functions in `train.py`.

Then it reaches the script entry point:

```
if __name__ == "__main__":    main()
```



This calls `main()`.

### Stage B: `main()` prepares the data

```
main()
  |
  ├── parse_args()
  ├── set_seed()
  └── load_and_verify_dataset()
```



At this point, the data is loaded and ready.

### Stage C: `main()` trains three models

```
main()
  |
  ├── train_one_model(d=2)
  |
  ├── train_one_model(d=8)
  |
  └── train_one_model(d=16)
```



Each call creates a new neural network.

Each network has independent weights and biases.

Each is trained for 30 epochs.

### Stage D: Training creates the checkpoints

```
models/
├── autoencoder_2.pth
├── autoencoder_8.pth
└── autoencoder_16.pth
```



The training history is saved too.

### Stage E: You execute evaluation

```
python evaluate.py
```



Python calls:

```
evaluate.py
    |
    └── main()
```



The evaluation script loads the three checkpoints.

It then evaluates all three on the test dataset.

It generates the metrics and five plots.

### Stage F: Generate your final documents

```
python build_report.py
python build_slides.py
```



These scripts consume the evaluation results and figures.

They produce:

```
report.pdf
slides.pptx
```



---

# 5. What should you study first?

Don't try to memorize all 28 functions at once. Understand them in the following order:

1. **First: `model.py`**
   
   Understand `DigitAutoencoder`, `encode()`, `decode()` and `forward()`.
   
   You should be able to explain how 64 pixel values become d latent values and return to 64 reconstructed values.
2. **Second: `train.py`**
   
   Focus on `load_and_verify_dataset()`, `train_one_model()` and `evaluate_mse()`.
   
   Understand how data enters training, how batches work, and how MSE and backpropagation update the parameters.
3. **Third: `evaluate.py`**
   
   Understand how saved models are loaded and tested without training again.
   
   Learn how the evaluation metrics and visualizations are generated.
4. **Fourth: `build_report.py` and `build_slides.py`**
   
   Understand how the results are transformed into presentation materials.
5. **Finally: `autoencoder.ipynb`**
   
   Use the notebook to revisit the entire workflow interactively.

**One clarification:** This function inventory and call graph are based on the project structure and function descriptions you supplied. I haven't inspected the actual `.py` source files, so the exact internal calls, helper functions, and line-by-line implementation may differ. To verify every call precisely, the next useful step is to inspect your actual `model.py`, `train.py`, `evaluate.py`, `build_report.py`, and `build_slides.py` source files.