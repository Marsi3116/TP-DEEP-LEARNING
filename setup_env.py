"""
setup_env.py — Smart environment setup for Deep Learning Integrador
Run this ONCE before opening the notebook:

    python setup_env.py
"""

import subprocess, sys, os, platform, zipfile, shutil
from pathlib import Path

# Colors
GREEN="\033[92m"; YELLOW="\033[93m"; RED="\033[91m"
BLUE="\033[94m";  CYAN="\033[96m";   RESET="\033[0m"; BOLD="\033[1m"

def ok(m):    print(f"{GREEN}  ✓ {m}{RESET}")
def warn(m):  print(f"{YELLOW}  ⚠ {m}{RESET}")
def err(m):   print(f"{RED}  ✗ {m}{RESET}")
def info(m):  print(f"{BLUE}  → {m}{RESET}")
def hint(m):  print(f"{CYAN}    {m}{RESET}")
def title(m): print(f"\n{BOLD}{m}{RESET}")
def div():    print(f"{BOLD}{'─'*60}{RESET}")
def ask(m):   return input(f"{YELLOW}  ? {m}{RESET}").strip()

# Quoted executable — handles paths with spaces like "Deep Learning"
PY = f'"{sys.executable}"'

def run(cmd, show=False):
    """Run a shell command. show=True streams output to terminal."""
    if show:
        r = subprocess.run(cmd, shell=True)
        return "", r.returncode
    else:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return r.stdout.strip(), r.returncode

def pip(pkg, quiet=True):
    q = "--quiet" if quiet else ""
    _, code = run(f"{PY} -m pip install {pkg} {q}", show=not quiet)
    return code == 0

# Main setup flow
div()
print(f"{BOLD}  🫁  Deep Learning Integrador — Environment Setup{RESET}")
div()

OS       = platform.system()
PY_VER   = sys.version_info
IN_COLAB = 'google.colab' in sys.modules

# Step 1: Python version
title("Step 1 — Python version check")
info(f"OS: {OS} ({platform.machine()})")
info(f"Python: {PY_VER.major}.{PY_VER.minor}.{PY_VER.micro}")
info(f"Executable: {sys.executable}")

GOOD = PY_VER.major == 3 and PY_VER.minor in (10, 11, 12)
BAD  = PY_VER.major == 3 and PY_VER.minor >= 13

if GOOD:
    ok(f"Python 3.{PY_VER.minor} is supported ✓")
    in_venv = hasattr(sys, 'real_prefix') or sys.base_prefix != sys.prefix
    if in_venv:
        ok(f"Running inside venv: {sys.prefix}")
    else:
        warn("Not inside a virtual environment — installing to system Python")

elif BAD:
    err(f"Python 3.{PY_VER.minor} — PyTorch not supported yet.")
    candidates = []
    if OS == "Windows":
        for m in (11, 10, 12):
            out, code = run(f"py -3.{m} --version")
            if code == 0 and out:
                exe, _ = run(f"py -3.{m} -c \"import sys; print(sys.executable)\"")
                candidates.append((f"3.{m}", exe, f"py -3.{m} setup_env.py"))
    else:
        for m in (11, 10, 12):
            out, code = run(f"python3.{m} --version")
            if code == 0 and out:
                exe, _ = run(f"python3.{m} -c \"import sys; print(sys.executable)\"")
                candidates.append((f"3.{m}", exe, f"python3.{m} setup_env.py"))

    if candidates:
        print(f"\n{BOLD}  Compatible Python found:{RESET}\n")
        for ver, exe, cmd in candidates:
            print(f"{GREEN}    Python {ver}{RESET}  →  {CYAN}{cmd}{RESET}")
        print(f"\n  Run: {CYAN}{candidates[0][2]}{RESET}\n")
    else:
        hint("Install Python 3.11 from https://www.python.org/downloads/")
    sys.exit(1)

# Step 2: GPU & CUDA
title("Step 2 — Detecting GPU & CUDA")

gpu_name, cuda_version = None, None

smi_out, code = run("nvidia-smi --query-gpu=name --format=csv,noheader")
if code == 0 and smi_out:
    gpu_name = smi_out.splitlines()[0].strip()
    ok(f"GPU: {gpu_name}")

smi_full, _ = run("nvidia-smi")
for line in smi_full.splitlines():
    if "CUDA Version" in line:
        try:
            cuda_version = line.split("CUDA Version:")[1].strip().split()[0]
            ok(f"CUDA: {cuda_version}")
        except:
            pass
        break

if not gpu_name:
    warn("No NVIDIA GPU — will install CPU-only PyTorch")

# Step 3: PyTorch build
title("Step 3 — Selecting PyTorch build")

def parse_cuda(v):
    try: return tuple(int(x) for x in str(v).split(".")[:2])
    except: return (0, 0)

if IN_COLAB:
    INDEX = "https://download.pytorch.org/whl/cu121"
    info("Colab → cu121")
elif gpu_name and cuda_version:
    maj, min_ = parse_cuda(cuda_version)
    if maj == 12:
        INDEX = "https://download.pytorch.org/whl/cu124" if min_ >= 4 else \
                "https://download.pytorch.org/whl/cu121"
    elif maj == 11:
        INDEX = "https://download.pytorch.org/whl/cu118" if min_ >= 8 else \
                "https://download.pytorch.org/whl/cu117"
    else:
        INDEX = None
    info(f"CUDA {maj}.{min_} → {INDEX or 'CPU only'}")
elif gpu_name:
    INDEX = "https://download.pytorch.org/whl/cu121"
    warn("CUDA version unclear → defaulting to cu121")
else:
    INDEX = None
    info("No GPU → CPU only")

# Step 4: Install PyTorch
title("Step 4 — Installing PyTorch")

if INDEX:
    cmd = f"{PY} -m pip install torch torchvision torchaudio --index-url {INDEX} --quiet"
    info(f"pip install torch torchvision torchaudio --index-url {INDEX}")
else:
    cmd = f"{PY} -m pip install torch torchvision torchaudio --quiet"
    info("pip install torch torchvision torchaudio (CPU)")

print("  Installing... (2–5 min first time, ~30s if cached)")
_, code = run(cmd, show=True)
if code == 0:
    ok("PyTorch installed")
else:
    err("PyTorch installation failed")
    sys.exit(1)

# Step 5: Other dependencies
title("Step 5 — Installing dependencies")

DEPS = [
    "numpy>=1.24.0", "pandas>=2.0.0", "matplotlib>=3.7.0",
    "seaborn>=0.12.0", "scikit-learn>=1.3.0", "Pillow>=10.0.0",
    "opencv-python>=4.8.0", "kagglehub>=0.2.0",
    "ipykernel>=6.25.0", "ipywidgets>=8.1.0",
]

for pkg in DEPS:
    name = pkg.split(">=")[0]
    ok(name) if pip(pkg) else warn(f"{name} had issues")

# Step 6: Jupyter kernel
title("Step 6 — Registering Jupyter kernel")

_, code = run(f'{PY} -m ipykernel install --user '
              f'--name=dl-integrador --display-name "Python (DL Integrador)"')
ok("Kernel 'Python (DL Integrador)' registered") if code == 0 else \
    warn("Kernel registration failed — select interpreter manually in VS Code")

# Step 7: Verify
title("Step 7 — Verifying installation")

verify = (
    "import torch, torchvision, numpy, pandas, sklearn, cv2, seaborn; "
    "print('PyTorch:    ', torch.__version__); "
    "print('CUDA:       ', torch.cuda.is_available()); "
    "print('GPU:        ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); "
    "v=round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0; "
    "print('VRAM:       ', str(v)+'GB') if v else None"
)
out, code = run(f'{PY} -c "{verify}"')
if code == 0:
    [ok(l) for l in out.splitlines() if l.strip()]
else:
    err("Verification failed:"); print(out)

# Step 8: Dataset
title("Step 8 — Dataset setup")

DATA_DIR    = Path("data")
DATASET_DIR = DATA_DIR / "chest_xray"
TRAIN_DIR   = DATASET_DIR / "train"
TRAIN_NOR   = TRAIN_DIR / "NORMAL"
TRAIN_PNE   = TRAIN_DIR / "PNEUMONIA"

DATA_DIR.mkdir(exist_ok=True)
ok("data/ folder ready")

def count_dataset():
    if not TRAIN_NOR.exists(): return 0, 0
    n = len(list(TRAIN_NOR.glob("*.jpeg")) + list(TRAIN_NOR.glob("*.jpg")))
    p = len(list(TRAIN_PNE.glob("*.jpeg")) + list(TRAIN_PNE.glob("*.jpg")))
    return n, p

n, p = count_dataset()
if n > 100 and p > 100:
    ok(f"Dataset already present: {n} NORMAL + {p} PNEUMONIA in train/")
    DATASET_OK = True
else:
    warn("Dataset not found — let's download it.")
    print()
    print(f"  Dataset: Chest X-Ray Images (Pneumonia) — ~1.1 GB")
    print()
    print(f"    {CYAN}A{RESET} — Automatic via kagglehub  (recommended)")
    print(f"    {CYAN}B{RESET} — Manual download")
    print()
    choice = ask("Option (A/B): ").upper()
    DATASET_OK = False

    # Option A: kagglehub
    if choice == "A":
        print()

        # Get token
        token_file = Path.home() / ".kaggle" / "access_token"
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

        has_creds = token_file.exists() or kaggle_json.exists() or os.environ.get("KAGGLE_API_TOKEN")

        if not has_creds:
            print(f"  You need a Kaggle API token.")
            print(f"  Get it from: {CYAN}kaggle.com → Settings → API → Create New API Token{RESET}")
            print(f"  You'll see a token starting with KGAT_...")
            print()
            token = ask("Paste your token here: ").strip()
            if token:
                token_file.parent.mkdir(parents=True, exist_ok=True)
                token_file.write_text(token)
                ok(f"Token saved to {token_file}")
            else:
                warn("No token — switching to manual download")
                choice = "B"

        if choice == "A":
            info("Downloading via kagglehub (this may take a few minutes)...")
            print()

            dl_script = (
                "import kagglehub, shutil; "
                "from pathlib import Path; "
                "p = kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia'); "
                "print('OK:' + p)"
            )
            out, code = run(f'{PY} -c "{dl_script}"', show=False)

            # Also try showing progress — run again with show if it failed silently
            if code != 0 or "OK:" not in out:
                print("  (running with output visible...)")
                _, code2 = run(f'{PY} -c "{dl_script}"', show=True)
                # Re-capture output
                out, _ = run(f'{PY} -c "{dl_script}"')

            if "OK:" in out:
                src = Path(out.split("OK:")[-1].strip())
                ok(f"Downloaded to cache: {src}")

                # Find the chest_xray folder inside the download
                chest_src = None
                for candidate in [src / "chest_xray", src]:
                    if (candidate / "train").exists():
                        chest_src = candidate
                        break
                if not chest_src:
                    for sub in sorted(src.rglob("train")):
                        chest_src = sub.parent
                        break

                if chest_src:
                    info(f"Copying to {DATASET_DIR} ...")
                    if DATASET_DIR.exists():
                        shutil.rmtree(DATASET_DIR)
                    shutil.copytree(str(chest_src), str(DATASET_DIR))
                    n, p = count_dataset()
                    if n > 100:
                        ok(f"Dataset ready: {n} NORMAL + {p} PNEUMONIA in train/")
                        DATASET_OK = True
                    else:
                        err("Copy done but images not found — check folder structure")
                else:
                    err(f"Could not find chest_xray inside {src}")
                    warn("Switching to manual instructions")
                    choice = "B"
            else:
                err("Download failed.")
                print()
                if out: print(f"  Output: {out}")
                warn("Switching to manual instructions")
                choice = "B"

    # Option B: Manual
    if choice == "B":
        print()
        print(f"{BOLD}  Manual download instructions:{RESET}")
        print()
        hint("1. Go to: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        hint("2. Click Download (free Kaggle account required)")
        hint("3. Extract the zip — you'll get a chest_xray/ folder")
        hint(f"4. Place it at: {DATASET_DIR.absolute()}")
        print()
        hint("Final structure:")
        hint("  data/chest_xray/train/NORMAL/     ← ~1341 .jpeg files")
        hint("  data/chest_xray/train/PNEUMONIA/  ← ~3875 .jpeg files")
        hint("  data/chest_xray/val/")
        hint("  data/chest_xray/test/")
        print()
        input(f"{YELLOW}  Press Enter once the dataset is in place to verify...{RESET}")
        n, p = count_dataset()
        if n > 100:
            ok(f"Dataset verified: {n} NORMAL + {p} PNEUMONIA in train/")
            DATASET_OK = True
        else:
            warn("Dataset not found at expected path.")
            warn(f"Make sure the folder is at: {DATASET_DIR.absolute()}")

# Done
print()
div()
print(f"{BOLD}  {'✅  Setup complete!' if DATASET_OK else '⚠️   Setup done — dataset still missing'}{RESET}")
div()
print()
if not DATASET_OK:
    warn("Place the dataset at data/chest_xray/ before running the notebook.")
    print()
print("  Next steps:")
print("  1. Open deep_learning_integrador.ipynb in VS Code")
print("  2. Kernel selector (top-right) → 'Python (DL Integrador)'")
print("  3. Run All Cells")
print()