# ASL Benchmark: PyTorch vs TensorFlow

Real-time **American Sign Language** alphabet recognition that runs the **same CNN
architecture** in **PyTorch** and **TensorFlow/Keras** side by side, comparing their
predictions, confidence, and inference latency live from your webcam.

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.1%2Bcu121-EE4C2C)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-FF6F00)
![License](https://img.shields.io/badge/license-MIT-green)

MediaPipe detects and crops the hand from each webcam frame, the crop is preprocessed
identically for both frameworks (64×64 grayscale, normalized to [-1, 1]), and both
models classify it every frame. The result is a single split-screen window:

```
+-------------------------------+-------------------------------+
|        PyTorch (CUDA)         |       TensorFlow (CUDA)       |
|                               |                               |
|     [ live webcam + hand      |     [ live webcam + hand      |
|        landmarks/box ]        |        landmarks/box ]        |
|                               |                               |
|  Prediction: A                |  Prediction: A                |
|  [#########----] 98.7%        |  [#########----] 99.1%        |
|  Latency: 1.8 ms              |  Latency: 56 ms               |
+-------------------------------+-------------------------------+
|  FPS: 28.4    VRAM: 1927/12288 MB    GPU Util: 9%   [Q] quit  |
+-------------------------------+-------------------------------+
```

---

## Results

Both models were trained for 20 epochs on the [ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
(87,000 images, 29 classes) on an **NVIDIA RTX 3060**.

| Framework  | Best Val Acc | Test Acc (28 imgs) | Single-image latency* |
|------------|:------------:|:------------------:|:---------------------:|
| PyTorch    |   **99.90%** |     **100%**       |   ~1.7 ms (GPU)       |
| TensorFlow |   **99.96%** |     **100%**       |   ~56 ms (GPU)        |

\* *The latency gap is dominated by per-call dispatch overhead in TensorFlow's
`model.predict()` on single samples, not raw compute — PyTorch's direct forward pass is
far leaner for one-at-a-time inference. It is an honest artifact of the inference code,
not a statement that "TF is 30× slower."*

---

## Architecture

Both frameworks implement the **identical** 4-block CNN:

```
Input: 64×64×1 (grayscale, normalized to [-1, 1])

[Conv3x3 32  -> BatchNorm -> ReLU -> MaxPool2]   ->  32 × 32 × 32
[Conv3x3 64  -> BatchNorm -> ReLU -> MaxPool2]   ->  64 × 16 × 16
[Conv3x3 128 -> BatchNorm -> ReLU -> MaxPool2]   -> 128 ×  8 ×  8
[Conv3x3 256 -> BatchNorm -> ReLU -> MaxPool2]   -> 256 ×  4 ×  4

Flatten -> Dense(512) -> ReLU -> Dropout(0.5) -> Dense(29)
```

29 classes: `A`–`Z`, plus `space`, `del`, `nothing`.

---

## Project structure

```
asl-pytorch-vs-tensorflow/
├── data/
│   └── asl_dataset/              # Kaggle ASL Alphabet dataset (not committed)
│       ├── asl_alphabet_train/   # 29 class folders, 3000 imgs each
│       └── asl_alphabet_test/
├── models/
│   ├── pytorch_model.py          # ASLNet (PyTorch)
│   ├── tf_model.py               # build_asl_model (Keras)
│   └── weights/                  # trained weights (not committed)
├── train/
│   ├── train_pytorch.py
│   └── train_tf.py
├── inference/
│   ├── pytorch_infer.py          # PyTorchInference
│   └── tf_infer.py               # TensorFlowInference
├── demo.py                       # webcam + MediaPipe + split-screen UI
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites
- NVIDIA GPU + recent driver (CUDA 12.x). Trained/tested on an RTX 3060.
- **Python 3.11** (the pinned stack does not have wheels for 3.12+).

> **Note on GPU support:** TensorFlow only supports the **GPU on Linux / WSL2** — Google
> dropped native-Windows GPU support after TF 2.10. So:
> - **Train** (both frameworks on CUDA) → use **Linux or WSL2**.
> - **Run the demo** → Linux/WSL2 (both on GPU) *or* native Windows (PyTorch on GPU,
>   TensorFlow on CPU — fine for this tiny model).

### 1. Install dependencies

```bash
# PyTorch + torchvision from the CUDA 12.1 index
pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121

# TensorFlow 2.15 (GPU on Linux/WSL2, CPU on Windows)
pip install tensorflow==2.15.0

# Everything else
pip install opencv-python==4.9.0.80 mediapipe==0.10.11 numpy==1.26.4 \
            Pillow==10.3.0 pynvml==11.5.0 scikit-learn==1.4.2 \
            matplotlib==3.8.4 tqdm==4.66.2

# mediapipe pulls a newer jax that conflicts with TF 2.15's ml_dtypes — pin them:
pip install jax==0.4.20 jaxlib==0.4.20 ml_dtypes==0.2.0
```

See [docs/SETUP.md](docs/SETUP.md) for the full reproducible environment notes
(WSL2 CUDA wiring, the `tensorflow[and-cuda]` tensorrt pitfall, etc.).

### 2. Get the dataset

Download [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and
extract so the layout is:

```
data/asl_dataset/asl_alphabet_train/<A..Z, del, nothing, space>/*.jpg
data/asl_dataset/asl_alphabet_test/*.jpg
```

### 3. Train both models (run from the project root)

```bash
python train/train_pytorch.py     # -> models/weights/pytorch_asl.pt
python train/train_tf.py          # -> models/weights/tf_asl.h5
```

Both also write `models/weights/class_names.json` — the shared label map used at inference.

### 4. Run the live demo

```bash
python demo.py
```

Point your hand at the webcam and sign letters. Press **Q** to quit.

---

## How it works

1. **Capture** a webcam frame (OpenCV), mirror it.
2. **Detect** the hand with MediaPipe Hands; compute a padded bounding box.
3. **Crop + preprocess** to 64×64 grayscale, normalized to [-1, 1] — identical for both.
4. **Infer** with both models every frame; collect prediction, confidence, latency.
5. **Render** the split-screen UI with both results plus FPS / VRAM / GPU-util (pynvml).

The same crop is fed to both frameworks, so the comparison is apples-to-apples.

---

## License

[MIT](LICENSE)
