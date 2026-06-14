# Environment & Setup Notes

This project runs **PyTorch and TensorFlow on CUDA in a single environment**, which has a
few real-world pitfalls. This doc records exactly how the environment was built and the
fixes for the issues you'll hit.

## TL;DR

| Goal | Environment | Why |
|------|-------------|-----|
| Train both models on GPU | **Linux / WSL2** | TensorFlow GPU is Linux-only since TF 2.10 |
| Run the live webcam demo | Windows *or* Linux/WSL2 | Native Windows gives PyTorch-GPU + TF-CPU, which is fine here |

Use **Python 3.11** — the pinned versions (`torch 2.2.1`, `tensorflow 2.15`,
`mediapipe 0.10.11`, `numpy 1.26.4`) have no wheels for Python 3.12+.

---

## Gotcha 1 — `tensorflow[and-cuda]==2.15.0` won't install

The `[and-cuda]` extra pins `tensorrt-libs==8.6.1`, which was removed from PyPI:

```
ERROR: No matching distribution found for tensorrt-libs==8.6.1; extra == "and-cuda"
```

**Fix:** install plain `tensorflow==2.15.0`. On Linux/WSL2 you then make the CUDA
libraries discoverable (see Gotcha 3). TensorRT is **not** required for normal GPU
training/inference — only for TF-TRT optimization.

## Gotcha 2 — mediapipe drags in an incompatible `jax` / `ml_dtypes`

`mediapipe` depends on `jax` (unpinned → latest, e.g. 0.7.x), which requires
`ml_dtypes>=0.5`, but `tensorflow==2.15` requires `ml_dtypes~=0.2`. `import tensorflow`
imports jax internally (TFLite), so the mismatch crashes TF with:

```
AttributeError: cannot import name 'float8_e3m4' from 'ml_dtypes'
```

**Fix:** pin a jax that's happy with `ml_dtypes 0.2`:

```bash
pip install jax==0.4.20 jaxlib==0.4.20 ml_dtypes==0.2.0
```

After this, `pip check` reports **no broken requirements**.

## Gotcha 3 — making TensorFlow find CUDA on WSL2 (without the broken extra)

Since we installed plain `tensorflow`, point it at the CUDA libraries that the PyTorch
`+cu121` wheels already bundle. TF loads CUDA by major-version SONAME (`libcudart.so.12`,
`libcudnn.so.8`), and CUDA 12.x is minor-version compatible, so TF 2.15 runs fine on
torch's 12.1 / cuDNN 8.9 libraries:

```bash
# add every nvidia/*/lib dir from the venv + the WSL driver stub to the loader path
NV=$(python -c "import os,nvidia; print(os.path.dirname(nvidia.__file__))")
export LD_LIBRARY_PATH="$(ls -d $NV/*/lib | tr '\n' ':')/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
```

For XLA/JIT (and to silence `ptxas`/`libdevice` warnings) also install nvcc and point XLA
at it:

```bash
pip install nvidia-cuda-nvcc-cu12==12.1.105
export PATH="$NV/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$NV/cuda_nvcc"
```

Tip: append these `export`s to your venv's `bin/activate` so they're always set.

Benign messages you can ignore:
- `Unable to register cuDNN/cuFFT/cuBLAS factory ... already registered`
- `TF-TRT Warning: Could not find TensorRT`

## Verify

```python
import torch;       print("torch CUDA:", torch.cuda.is_available())   # True
import tensorflow as tf
print("TF GPUs:", tf.config.list_physical_devices('GPU'))             # [GPU:0] on Linux/WSL2
```

---

## Native Windows demo runtime

PyTorch CUDA works on Windows; TensorFlow runs CPU-only (still fast for this tiny model):

```powershell
py -3.11 -m venv venv
venv\Scripts\python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
venv\Scripts\python -m pip install tensorflow==2.15.0 opencv-python==4.9.0.80 mediapipe==0.10.11 numpy==1.26.4 Pillow==10.3.0 pynvml==11.5.0 scikit-learn==1.4.2 matplotlib==3.8.4 tqdm==4.66.2
venv\Scripts\python -m pip install jax==0.4.20 jaxlib==0.4.20 ml_dtypes==0.2.0
venv\Scripts\python demo.py
```

Copy `models/weights/{pytorch_asl.pt, tf_asl.h5, class_names.json}` from your training
machine if you trained on Linux/WSL2.
