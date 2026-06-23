"""
Convert the Kaggle ASL Alphabet image dataset into a hand-landmark dataset.

Runs MediaPipe Hands over every training image once, normalizes the detected
landmarks (see models/landmark_utils.py), and saves them to a single compressed
.npz. Training then loads that tiny file instead of re-decoding 87k images every
run.

Usage (from the project root):
    python data/extract_landmarks.py

Outputs:
    data/landmarks/train.npz          # X: (N, 63) float32, y: (N,) int64
    models/weights/class_names.json   # ordered label map shared with inference
"""

import os
import sys
import json
import glob

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

from models.landmark_utils import normalize_landmarks, landmarks_from_mediapipe

DATA_DIR = "data/asl_dataset/asl_alphabet_train"
OUT_DIR = "data/landmarks"
OUT_NPZ = os.path.join(OUT_DIR, "train.npz")
CLASS_NAMES_PATH = "models/weights/class_names.json"

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png")

# 'nothing' is the dataset's "no hand in frame" category, so MediaPipe extracts
# almost no landmarks from it. A landmark classifier can't (and shouldn't) learn
# it — the demo already reports "No hand detected" when MediaPipe finds no hand —
# so we drop it from the label set entirely.
SKIP_CLASSES = {"nothing"}


def list_classes(data_dir):
    classes = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and d not in SKIP_CLASSES
    )
    if not classes:
        sys.exit(
            f"No class folders found in '{data_dir}'.\n"
            "Download the Kaggle ASL Alphabet dataset and extract it so the "
            "layout is data/asl_dataset/asl_alphabet_train/<A..Z, del, nothing, "
            "space>/*.jpg (see README)."
        )
    return classes


def main():
    classes = list_classes(DATA_DIR)
    print(f"Found {len(classes)} classes: {classes}")

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLASS_NAMES_PATH), exist_ok=True)

    hands = mp.solutions.hands.Hands(
        static_image_mode=True,      # independent images, not a video stream
        max_num_hands=1,
        min_detection_confidence=0.3,  # permissive: keep as many samples as we can
    )

    X, y = [], []
    skipped = 0

    for label_idx, cls in enumerate(classes):
        paths = []
        for ext in IMG_EXTS:
            paths.extend(glob.glob(os.path.join(DATA_DIR, cls, ext)))
        paths.sort()

        for path in tqdm(paths, desc=f"{cls:>7}", leave=False):
            img = cv2.imread(path)
            if img is None:
                skipped += 1
                continue
            results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not results.multi_hand_landmarks:
                skipped += 1
                continue
            raw = landmarks_from_mediapipe(results.multi_hand_landmarks[0])
            X.append(normalize_landmarks(raw))
            y.append(label_idx)

        kept = sum(1 for v in y if v == label_idx)
        print(f"  {cls:>7}: kept {kept} / {len(paths)}")

    hands.close()

    if not X:
        sys.exit("No hands were detected in any image — nothing to save.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    np.savez_compressed(OUT_NPZ, X=X, y=y)
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(classes, f)

    print(
        f"\nSaved {len(X)} samples ({skipped} images skipped: no hand detected) "
        f"-> {OUT_NPZ}"
    )
    print(f"Class names -> {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
