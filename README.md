# 🫁 Deep Learning Integrador — From Perceptron to CNN
### Medical Image Classification · Chest X-Ray Pneumonia Detection

> **Course:** Introduction to Deep Learning - NRC 18522 - Weeks 1–7 | **Framework:** PyTorch | **Dataset:** Chest X-Ray Pneumonia (Kaggle, CC BY 4.0)

---

## Group Members

| Student Code | Full Name |
|---|---|
| U202210644 | Anaya Vadillo, Nathaly Eliane |
| U202220990 | Figueroa Larragán, Marsi Valeria |
| U20221E167 | Quino Neff, Liam Mikael |
| U202115571 | Rodriguez Matos, Loana Colleen |

**Professor:** Jairo Pinedo Taquía

---

## 📖 About this project

This notebook builds a **complete deep learning pipeline** for binary medical image classification — detecting pneumonia from chest X-rays. It is structured as a 7-week progressive journey where each section introduces a new concept and applies it to the same dataset, so you can directly compare how each model improvement affects real results.

The pipeline goes from the simplest possible model (logistic regression with a single pixel feature) all the way to a ResNet-18 with transfer learning from ImageNet, passing through fully connected networks, manual convolution, and a VGG-style CNN with Batch Normalization.

### What you will find in this notebook

**Week 1 — EDA & Mathematical Formulation**
Before writing any model, we answer the most important questions about the data: Is it balanced? What do the images actually look like? Are there measurable pixel differences between classes? We also formally define the learning problem with mathematical notation (input space X, output space Y, hypothesis h, loss function L) and implement linear regression as a baseline to show why it fails for classification.

**Week 2 — Logistic Regression from Scratch**
Implemented entirely in NumPy — no sklearn, no PyTorch layers. We code the sigmoid function, binary cross-entropy loss, and mini-batch gradient descent by hand. This is the mathematical neuron in its simplest form, and it becomes our performance baseline for all subsequent models.

**Week 3 — Multilayer Perceptron (MLP)**
We move to PyTorch and build a 3-layer network (4096 → 512 → 256 → 1). This section includes a step-by-step tensor shape walkthrough, a manual LaTeX derivation of the backpropagation gradient ∂L/∂W₃, and a comparison table against the logistic regression baseline.

**Week 4 — Regularization & Optimizers**
We first deliberately overfit the MLP to visualize the train/val gap, then fix it by comparing three regularization techniques (L2, Dropout, Early Stopping) and three optimizers (SGD+Momentum, RMSProp, Adam). The best combination is selected and becomes the final MLP reference model.

**Week 5 — 2D Convolution from Scratch**
We implement `conv2d_numpy()` using only NumPy loops — no `torch.nn.Conv2d`. Three classic kernels (Sobel X, Sobel Y, Gaussian) are applied manually to real X-rays and visualized. We then explain why CNNs use 7,000× fewer parameters than MLPs for the same image.

**Week 6 — CNN + Transfer Learning**
Part A builds a VGG-style CNN with Batch Normalization from random initialization. Part B loads a ResNet-18 pretrained on ImageNet, freezes all convolutional layers, and trains only the final FC head for 10 epochs. Both are compared against all previous models.

**Week 7 — Full Evaluation & Error Analysis**
The best model is evaluated on the held-out test set (never seen during training) with accuracy, precision, recall, F1, confusion matrix, ROC curve, and AUC. We visualize correct and incorrect predictions, analyze what the misclassified images have in common, and reflect on what we would do differently with more time or resources.

---

## 📁 Project Structure

```
deep-learning-integrador/
│
├── deep_learning_integrador.ipynb   ← Main deliverable (run this)
├── setup_env.py                     ← Run this ONCE before the notebook
├── requirements.txt                 ← Reference only (setup_env.py handles installs)
├── informe.pdf                      ← In-depth report of the project
├── README.md                        ← You are here
├── .gitignore                       ← Git ignore rules
│
├── data/                            ← Auto-created by setup_env.py
│   └── chest_xray/
│       ├── train/
│       │   ├── NORMAL/              (1,341 images)
│       │   └── PNEUMONIA/           (3,875 images)
│       ├── val/
│       │   ├── NORMAL/              (8 images)
│       │   └── PNEUMONIA/           (8 images)
│       └── test/
│           ├── NORMAL/              (234 images)
│           └── PNEUMONIA/           (390 images)
│
├── models/                          ← Auto-created when notebook runs
│   ├── logreg_weights.npy
│   ├── mlp_best.pt
│   ├── cnn_best.pt
│   └── resnet18.pt
│
├── results/                         ← Auto-created when notebook runs
│   ├── all_metrics.json             (feeds the web app)
│   └── *.png                        (all plots)
│
└── app/
    ├── index.html                   ← Web dashboard (open in browser)
    └── server.py                    ← Optional: real inference backend
```

---

## 🚀 Option A — Automatic Setup (recommended)

One script handles everything: Python version check, GPU detection, PyTorch installation, all dependencies, dataset download, and kernel registration.

### Prerequisites
- Python 3.10, 3.11, or 3.12 installed (NOT 3.13 — see troubleshooting)
- Internet connection (~1.5 GB total: PyTorch + dataset)
- Free Kaggle account — [register here](https://www.kaggle.com)

---

### Step 1 — Open a terminal inside the project folder

**Windows:** Right-click inside the folder → "Open in Terminal" (PowerShell)

**macOS / Linux:**
```bash
cd path/to/deep-learning-integrador
```

---

### Step 2 — Create a virtual environment with the right Python

This is the most common source of errors. Make sure you create the venv with Python 3.10 or 3.11, not whichever version `python` defaults to.

```powershell
# Windows — use py launcher to specify the version
py -3.10 -m venv .venv

# macOS / Linux
python3.10 -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

You should see `(.venv)` at the start of your prompt. If you don't, the venv is not active.

---

### Step 3 — Run the setup script

```bash
python setup_env.py
```

> ⚠️ **Important:** always run `python setup_env.py` with the venv active (you see `(.venv)` in the prompt), never `py -3.11 setup_env.py`. The `py -3.xx` launcher bypasses the venv and installs to the system Python.

The script runs 8 steps automatically:

```
Step 1 — Python version check          detects version, finds alternatives if needed
Step 2 — Detecting GPU & CUDA          runs nvidia-smi to find your GPU
Step 3 — Selecting PyTorch build       picks cu124 / cu121 / cu118 / CPU-only
Step 4 — Installing PyTorch            ~800 MB, takes a few minutes on first run
Step 5 — Installing other dependencies numpy, pandas, sklearn, opencv, etc.
Step 6 — Registering Jupyter kernel    creates "Python (DL Integrador)" kernel
Step 7 — Verifying installation        smoke test: imports + GPU check
Step 8 — Dataset setup                 asks A (auto via kagglehub) or B (manual)
```

---

### Step 4 — Dataset download (inside the script)

When the script reaches Step 8, it asks:

```
  ? Option (A/B):
```

**Choose A — Automatic:**
The script will ask you to paste your Kaggle API token. Get it from:
`kaggle.com → Settings → API → Create New API Token`

You'll see a token starting with `KGAT_...`. Paste it when prompted — the script saves it automatically and downloads the dataset (~1.1 GB) via `kagglehub`.

**Choose B — Manual:**
The script prints the URL and exact folder structure, then waits for you to place the files and press Enter to verify.

---

### Step 5 — Open the notebook

1. Open `deep_learning_integrador.ipynb` in VS Code
2. Click the kernel selector (top-right corner of the notebook)
3. Select **".venv (3.10.x)"** or **"Python (DL Integrador)"**
4. Run All Cells (`Ctrl+F9`) or `Shift+Enter` cell by cell

---

## 🛠️ Option B — Manual Setup

Follow this if you prefer full control or `setup_env.py` fails.

### Step 1 — Check Python version

```bash
python --version
# Need 3.10, 3.11, or 3.12
```

### Step 2 — Create venv with the right Python

```powershell
# Windows
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1

# macOS / Linux
python3.10 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Check your CUDA version and install PyTorch

```bash
nvidia-smi
# Look for "CUDA Version: X.Y" in the output
```

```bash
# CUDA 12.4 or newer
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.1 – 12.3
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# No GPU
pip install torch torchvision torchaudio
```

Verify:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Step 4 — Install other dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn Pillow opencv-python kagglehub ipykernel ipywidgets
```

### Step 5 — Register the Jupyter kernel

```bash
python -m ipykernel install --user --name=dl-integrador --display-name "Python (DL Integrador)"
```

### Step 6 — Download the dataset

```bash
python -c "import kagglehub; p = kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia'); print(p)"
```

Copy the printed path. Then:
```bash
# Windows PowerShell — replace CACHE_PATH with what was printed above
mkdir data
xcopy "CACHE_PATH\chest_xray" "data\chest_xray" /E /I /H

# macOS / Linux
mkdir -p data
cp -r CACHE_PATH/chest_xray data/chest_xray
```

### Step 7 — Open the notebook

Select the `.venv` kernel in VS Code and run all cells.

---

## ☁️ Google Colab

The notebook detects Colab automatically — no local setup needed.

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. **File → Upload notebook** → `deep_learning_integrador.ipynb`
3. **Runtime → Change runtime type → T4 GPU**
4. Run all cells — the notebook handles package installation automatically

> Do **not** run `setup_env.py` on Colab.

---

## 🌐 Web Dashboard (`app/index.html`)

The dashboard shows all model metrics, training curves, and a live inference demo. It works in two modes depending on whether the inference server is running.

### Mode 1 — Dashboard only (no server needed)

Just open `app/index.html` directly in your browser — double-click it or drag it into Chrome/Firefox. It loads `results/all_metrics.json` automatically if it exists (generated by the notebook), showing your real metrics and training curves. The inference tab works in simulation mode.

### Mode 2 — Real inference (server required)

For actual model inference where the image is preprocessed and passed through the real `.pt` weights:

**Step 1 — Install server dependencies** (with venv active):
```bash
pip install flask flask-cors
```

**Step 2 — Run the server** from the project root:
```bash
python app/server.py
```

You should see:
```
Loading models...
  ✓ Logistic Regression loaded
  ✓ MLP loaded
  ✓ CNN from Scratch loaded
  ✓ ResNet-18 loaded

  4 model(s) ready. Server starting...
```

**Step 3 — Open `app/index.html`** in your browser as usual.

The dashboard auto-detects the running server. When active, the inference tab shows a green `✓ Real inference` badge and the result comes from actually running the image through the selected model. When the server is not running, it falls back to simulation mode with a yellow warning.

> The server must be running on `localhost:5000`. Keep the terminal open while using the dashboard.

---

## ⚡ Training Time Reference

Training times depend heavily on your hardware:

| Model | GPU (NVIDIA) | CPU only |
|---|---|---|
| Logistic Regression (S2) | Fast — runs on CPU regardless | Comparable |
| ResNet-18 Transfer (S6B) | Fast — only FC head trained | Slow |
| CNN from Scratch (S6A) | Moderate | Very slow |
| MLP comparisons (S3–S4) | Moderate — runs 4 separate models | Slow |

A modern NVIDIA GPU (RTX 3060 or better) is significantly faster than CPU for S4, S6, and S7. On CPU only, expect the full notebook to take several hours.

---

## 🐛 Troubleshooting

### ❌ Python 3.13 — PyTorch not installing

PyTorch does not have stable wheels for Python 3.13 yet. The setup script will detect this and show you the compatible versions installed on your machine. Re-run with the correct version:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python setup_env.py
```

---

### ❌ Venv was created with the wrong Python (e.g. 3.13)

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1
python --version   # should say 3.10.x
python setup_env.py
```

> If `Remove-Item` says the path doesn't exist, skip that step and continue.

---

### ❌ "CUDA not available" after setup

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Or re-run `python setup_env.py`.

---

### ❌ Kernel "Python (DL Integrador)" not showing in VS Code

**Option 1:** `Ctrl+Shift+P` → `Python: Select Interpreter` → `Enter interpreter path...` → `Find...` → navigate to `.venv\Scripts\python.exe`

**Option 2:** Re-register manually:
```bash
python -m ipykernel install --user --name=dl-integrador --display-name "Python (DL Integrador)"
```
Then `Ctrl+Shift+P` → `Developer: Reload Window`.

**Option 3:** Look for `.venv (3.10.11)` under the **Workspace** section of the kernel dropdown.

---

### ❌ Running `py -3.11 setup_env.py` installs to the wrong Python

Always use `python setup_env.py` (no version prefix) when the venv is active. The `py -3.xx` launcher bypasses the venv.

---

### ❌ "Deep" not recognized as command (spaces in path)

The setup script handles this automatically. Make sure you have the latest `setup_env.py`.

---

### ❌ Dataset folder structure wrong after extracting

```powershell
# Windows — if you see chest-xray-pneumonia\ instead of chest_xray\
Move-Item "data\chest-xray-pneumonia\chest_xray" "data\chest_xray"

# Delete _MACOSX folder if present (safe to remove)
Remove-Item -Recurse -Force "data\_MACOSX"
```

---

### ❌ Out of memory during CNN or ResNet training

```python
BATCH_SIZE = 32   # change from 64 to 32 in the notebook
```
Then restart the kernel and run all cells again.

---

### ❌ Dashboard inference tab shows "simulation mode" warning

The server is not running. Start it with:
```bash
python app/server.py
```
Keep that terminal open while using the dashboard.

---

### ❌ "No module named 'cv2'"

```bash
pip install opencv-python
```

---

### ❌ Notebook runs but CUDA shows False

Wrong kernel selected. Check the top-right of VS Code — should show `.venv` or `Python (DL Integrador)`. Switch via `Ctrl+Shift+P` → `Notebook: Select Notebook Kernel`.

---

## 📊 Key Concepts

| Concept | Week | What it means |
|---|---|---|
| Binary Cross-Entropy | S1–S7 | Loss function: heavily penalizes confident wrong predictions |
| Sigmoid | S2 | Maps any real number to (0,1) — gives valid probabilities |
| Gradient descent | S2–S4 | Iteratively update weights in the direction that reduces loss |
| Backpropagation | S3 | Chain rule applied backwards through all layers |
| ReLU | S3–S6 | max(0,x) — avoids vanishing gradients for positive values |
| Overfitting | S4 | Model memorizes training data, fails on new examples |
| Dropout | S4 | Randomly zero neurons during training → forces robustness |
| Weight decay (L2) | S4 | Penalizes large weights → smoother decision boundary |
| Convolution | S5 | Slide kernel over image, compute dot product at each position |
| MaxPooling | S6 | Downsample by keeping the maximum value in each region |
| Batch Normalization | S6 | Normalize layer inputs within each mini-batch |
| Transfer learning | S6 | Reuse features learned on ImageNet for a new task |
| ROC / AUC | S7 | Curve showing sensitivity vs specificity tradeoff |
| Recall | S7 | TP/(TP+FN) — fraction of actual pneumonia cases caught |

---

## 📖 References

1. LeCun et al. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11).
2. Krizhevsky, Sutskever & Hinton (2012). ImageNet classification with deep CNNs. *NeurIPS*.
3. Simonyan & Zisserman (2014). Very deep convolutional networks. *ICLR 2015*.
4. He et al. (2016). Deep residual learning for image recognition. *CVPR*.
5. Ioffe & Szegedy (2015). Batch normalization. *ICML*.
6. Goodfellow, Bengio & Courville (2016). *Deep Learning*. MIT Press. deeplearningbook.org
7. Mooney (2018). Chest X-Ray Images (Pneumonia). Kaggle. CC BY 4.0.

---

*Deep Learning course — Weeks 1–7 Integrator Project.*