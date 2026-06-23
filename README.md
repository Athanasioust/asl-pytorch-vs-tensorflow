# ASL Benchmark: PyTorch vs TensorFlow

Real-time **American Sign Language** alphabet recognition that runs the **same model
architecture** in **PyTorch** and **TensorFlow/Keras** side by side, comparing their
predictions, confidence, and inference latency live from your webcam.

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.1%2Bcu121-EE4C2C)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-FF6F00)
![License](https://img.shields.io/badge/license-MIT-green)

MediaPipe extracts the **21 hand landmarks** from each webcam frame, those landmarks are
normalized identically for both frameworks (centered on the wrist, scaled by hand size),
and both models classify the resulting 63-number vector every frame. The result is a
single split-screen window:

```
+-------------------------------+-------------------------------+
|        PyTorch (CUDA)         |       TensorFlow (CUDA)       |
|                               |                               |
|     [ live webcam + hand      |     [ live webcam + hand      |
|        landmarks/box ]        |        landmarks/box ]        |
|                               |                               |
|  Prediction: A                |  Prediction: A                |
|  [#########----] 98.7%        |  [#########----] 99.1%        |
|  Latency: 0.6 ms              |  Latency: 56 ms               |
+-------------------------------+-------------------------------+
|  FPS: 28.4    VRAM: 1927/12288 MB    GPU Util: 9%   [Q] quit  |
+-------------------------------+-------------------------------+
```

---

## Why landmarks, not raw pixels?

An earlier version of this project fed a **64×64 grayscale crop of the hand** into a CNN
trained on the Kaggle ASL Alphabet images. It scored ~99% on that dataset's own test
split but was nearly useless on a real webcam: a pixel CNN memorizes the *appearance* of
its training set (that specific background, lighting, skin tone, and hand size), so any
change in camera, room, or angle breaks it.

This version classifies the **hand geometry** instead. MediaPipe already locates 21
landmarks; after normalization they are invariant to:

- **background** (it isn't in the input at all),
- **lighting and skin tone** (only coordinates matter),
- **position in frame** (wrist is recentered to the origin),
- **distance from camera** (scaled by hand span).

Training adds small landmark-space augmentation (in-plane rotation, jitter, left/right
mirror) so it also tolerates hand tilt and either hand. The model shrinks from tens of MB
to ~50 KB and runs in well under a millisecond.

> **Note on J and Z:** these two letters are *motions*, not static poses. Any
> single-frame classifier (including the old one) can only guess at them from a still
> hand shape. Treat them as a known limitation.

---

## Architecture

Both frameworks implement the **identical** MLP over the normalized landmark vector:

```
Input: 63 floats  (21 landmarks × x, y, z, normalized)

Dense(256) -> BatchNorm -> ReLU -> Dropout(0.3)
Dense(128) -> BatchNorm -> ReLU -> Dropout(0.3)
Dense(num_classes)
```

28 classes: `A`–`Z`, plus `del` and `space`. (The dataset's `nothing` class is
dropped — "no hand" is handled by the demo, which simply shows *"No hand detected"*
when MediaPipe finds no hand, so the classifier never needs that label.)

---

## Results

Trained for 40 epochs on **66,270 hand-landmark samples** extracted from the Kaggle ASL
Alphabet images (20,728 images were skipped because MediaPipe found no hand in them).

| Framework  | Best Val Acc | Per-sample latency* |
|------------|:------------:|:-------------------:|
| PyTorch    |   **98.85%** |   ~3 ms (CUDA)      |
| TensorFlow |   **98.88%** |   ~62 ms (CPU)      |

\* *Measured on this machine: PyTorch on the GPU, TensorFlow on CPU (TF has no native-Windows
GPU support). The gap is GPU-vs-CPU **plus** TF's well-known per-call `model.predict()`
dispatch overhead on single samples — not a statement that "TF is 20× slower" at real
compute.*

Validation accuracy is on a held-out 20% split of the **same** landmark distribution, so
treat it as a sanity check, not a webcam guarantee. The real win over the old pixel CNN is
out-of-distribution robustness: because the input is normalized geometry (not appearance),
and training augments it with rotation/jitter/mirroring, it holds up far better on a
different camera, room, and hand than the old model did.

---

## Reproduce it from scratch

Anyone with a webcam can rebuild this end to end in well under two hours (most of which is
unattended landmark extraction). A CUDA GPU is **optional** — it speeds up training and
powers the live GPU readout, but the landmark MLP trains and runs fine on CPU.

### Prerequisites

- **Python 3.11** — the pinned stack has no wheels for 3.12+. Check with `python --version`.
- **git**, and a free **[Kaggle](https://www.kaggle.com) account** (to get the dataset).
- **~2 GB** free disk (the dataset is ~1 GB zipped, ~1.5 GB extracted).
- *(Optional)* an NVIDIA GPU + recent driver (CUDA 12.x). For **TensorFlow GPU you need
  Linux or WSL2** — Google dropped native-Windows GPU support after TF 2.10. On native
  Windows, PyTorch uses the GPU and TensorFlow falls back to CPU (perfectly fine here).

### 1. Clone the project

```bash
git clone https://github.com/<your-username>/asl-pytorch-vs-tensorflow.git
cd asl-pytorch-vs-tensorflow
```

### 2. Create and activate a virtual environment

```powershell
# Windows (PowerShell)
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS / WSL2
python3.11 -m venv venv
source venv/bin/activate
```

Everything below assumes this venv is **active**, so `python` resolves to the venv's
interpreter. If a command later fails with `ModuleNotFoundError: No module named 'cv2'`,
you're running the wrong Python — re-activate the venv (or call `venv\Scripts\python.exe`
explicitly).

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This also pins `jax`/`jaxlib`/`ml_dtypes` so MediaPipe and TensorFlow 2.15 coexist. See
[docs/SETUP.md](docs/SETUP.md) for GPU wiring on WSL2 and the `tensorflow[and-cuda]`
TensorRT pitfall.

### 4. Download the dataset

Get the [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) dataset
(87,000 images, 29 classes). Easiest via the Kaggle CLI:

```bash
pip install kaggle
# Put your kaggle.json token in ~/.kaggle/  (Kaggle -> Settings -> API -> Create New Token)
kaggle datasets download -d grassknoted/asl-alphabet -p data/asl_dataset --unzip
```

…or download the zip from the website and extract it into `data/asl_dataset/`.

**⚠️ Gotcha:** the archive is **double-nested** (`asl_alphabet_train/asl_alphabet_train/…`).
Flatten it so the class folders sit directly under `asl_alphabet_train/`:

```powershell
# Windows (PowerShell)
Move-Item data\asl_dataset\asl_alphabet_train\asl_alphabet_train\* data\asl_dataset\asl_alphabet_train\ -Force
Remove-Item data\asl_dataset\asl_alphabet_train\asl_alphabet_train
Move-Item data\asl_dataset\asl_alphabet_test\asl_alphabet_test\*   data\asl_dataset\asl_alphabet_test\  -Force
Remove-Item data\asl_dataset\asl_alphabet_test\asl_alphabet_test
```

```bash
# Linux / macOS / WSL2
mv data/asl_dataset/asl_alphabet_train/asl_alphabet_train/* data/asl_dataset/asl_alphabet_train/
mv data/asl_dataset/asl_alphabet_test/asl_alphabet_test/*   data/asl_dataset/asl_alphabet_test/
rmdir data/asl_dataset/asl_alphabet_train/asl_alphabet_train data/asl_dataset/asl_alphabet_test/asl_alphabet_test
```

The final layout must be:

```
data/asl_dataset/asl_alphabet_train/<A..Z, del, nothing, space>/*.jpg
data/asl_dataset/asl_alphabet_test/*_test.jpg
```

### 5. Extract hand landmarks (one-time, the slow step)

```bash
python data/extract_landmarks.py
```

Runs MediaPipe over all 87,000 images and writes `data/landmarks/train.npz` plus
`models/weights/class_names.json`. **Expect ~45–60 minutes** — it's CPU-bound (~25 img/s)
and unattended. Images with no detectable hand are skipped and counted, and the `nothing`
class is dropped on purpose. You should finish with **~66,000 samples across 28 classes**.

### 6. Train both models

```bash
python train/train_pytorch.py    # -> models/weights/pytorch_asl.pt
python train/train_tf.py         # -> models/weights/tf_asl.h5
```

Fast — it's an MLP over 63 numbers, roughly **2–5 minutes each**. Expect **~98–99%
validation accuracy** for both. (Training accuracy reads slightly *lower* than validation
because augmentation is applied only to the training set — that's expected and healthy.)

### 7. Run the live demo

```bash
python demo.py
```

A split-screen window opens; sign a letter and both frameworks predict it every frame with
confidence and latency. Press **Q** to quit.

> **Tip:** hold each sign steady and roughly upright at first; once it's tracking well, try
> different angles and distances — the landmark normalization is designed to handle them.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'cv2'` (or `torch`/`tensorflow`) | You're running a Python without the deps. Activate the venv, or run `venv\Scripts\python.exe demo.py`. |
| `extract_landmarks.py`: "No class folders found" | The dataset isn't flattened — see the double-nesting gotcha in step 4. |
| A class keeps very few samples | MediaPipe couldn't find a hand in many of its images (common for fist-like signs such as `M`, `N`). Still fine for training. |
| `train_*.py`: `train.npz not found` | Run step 5 first. |
| TensorFlow prints `GPU: []` on Windows | Expected — TF GPU needs Linux/WSL2. PyTorch still uses the GPU. |

---

## Project structure

```
asl-pytorch-vs-tensorflow/
├── data/
│   ├── asl_dataset/               # Kaggle ASL Alphabet dataset (not committed)
│   │   ├── asl_alphabet_train/    # 29 class folders, 3000 imgs each
│   │   └── asl_alphabet_test/
│   ├── landmarks/                 # extracted landmark dataset (generated, not committed)
│   └── extract_landmarks.py       # images -> normalized landmark .npz
├── models/
│   ├── landmark_utils.py          # shared normalization (train == inference)
│   ├── pytorch_model.py           # ASLNet (PyTorch MLP)
│   ├── tf_model.py                # build_asl_model (Keras MLP)
│   └── weights/                   # trained weights (not committed)
├── train/
│   ├── train_pytorch.py
│   └── train_tf.py
├── inference/
│   ├── pytorch_infer.py           # PyTorchInference
│   └── tf_infer.py                # TensorFlowInference
├── demo.py                        # webcam + MediaPipe + split-screen UI
├── requirements.txt
└── README.md
```

---

## How it works

1. **Capture** a webcam frame (OpenCV), mirror it.
2. **Detect** the hand with MediaPipe Hands; read its 21 landmarks.
3. **Normalize** the landmarks to a 63-number vector — identical to the training pipeline
   (`models/landmark_utils.py`), so live input matches what the models were trained on.
4. **Infer** with both models every frame; collect prediction, confidence, latency.
5. **Render** the split-screen UI with both results plus FPS / VRAM / GPU-util (pynvml).

The same landmark vector is fed to both frameworks, so the comparison is apples-to-apples.

---

## License

[MIT](LICENSE)
