import cv2
import mediapipe as mp
import numpy as np
import json
import time
import os
import pynvml
import sys

# Load class names
CLASS_NAMES_PATH = "models/weights/class_names.json"
PYTORCH_WEIGHTS = "models/weights/pytorch_asl.pt"
TF_WEIGHTS = "models/weights/tf_asl.h5"

with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

# Import inference classes
from inference.pytorch_infer import PyTorchInference
from inference.tf_infer import TensorFlowInference

# Initialize models
print("Loading PyTorch model...")
pt_model = PyTorchInference(PYTORCH_WEIGHTS, CLASS_NAMES)

print("Loading TensorFlow model...")
tf_model = TensorFlowInference(TF_WEIGHTS, CLASS_NAMES)

# Initialize pynvml for GPU stats
pynvml.nvmlInit()
gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

def get_gpu_stats():
    mem_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
    util_info = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle)
    used_mb = mem_info.used // (1024 ** 2)
    total_mb = mem_info.total // (1024 ** 2)
    gpu_util = util_info.gpu
    return used_mb, total_mb, gpu_util

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

# OpenCV window config
WINDOW_NAME = "ASL Benchmark: PyTorch vs TensorFlow"
PANEL_W = 640       # width of each panel
PANEL_H = 480       # height of each panel
BOTTOM_H = 80       # height of bottom stats bar
TOTAL_W = PANEL_W * 2
TOTAL_H = PANEL_H + BOTTOM_H

# Colors (BGR)
COLOR_BG = (30, 30, 30)
COLOR_PYTORCH = (0, 120, 255)       # orange-ish
COLOR_TF = (0, 200, 100)            # green
COLOR_WHITE = (255, 255, 255)
COLOR_GRAY = (180, 180, 180)
COLOR_DIVIDER = (80, 80, 80)
COLOR_BOX = (50, 50, 50)

# Font
FONT = cv2.FONT_HERSHEY_SIMPLEX

def draw_panel(canvas, x_offset, label, color, pred_class, confidence, latency_ms, frame):
    """Draw one half of the split screen."""
    # Background
    cv2.rectangle(canvas, (x_offset, 0), (x_offset + PANEL_W, PANEL_H), COLOR_BG, -1)

    # Webcam frame (scaled to panel)
    frame_resized = cv2.resize(frame, (PANEL_W, PANEL_H))
    canvas[0:PANEL_H, x_offset:x_offset + PANEL_W] = frame_resized

    # Dark overlay for text readability
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x_offset, PANEL_H - 120), (x_offset + PANEL_W, PANEL_H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)

    # Framework label (top bar)
    cv2.rectangle(canvas, (x_offset, 0), (x_offset + PANEL_W, 40), color, -1)
    cv2.putText(canvas, label, (x_offset + 10, 28), FONT, 0.8, COLOR_WHITE, 2)

    # Prediction
    pred_text = f"Prediction: {pred_class}" if pred_class else "No hand detected"
    cv2.putText(canvas, pred_text, (x_offset + 10, PANEL_H - 80), FONT, 1.0, COLOR_WHITE, 2)

    # Confidence bar
    if confidence is not None:
        bar_w = int((PANEL_W - 20) * confidence)
        cv2.rectangle(canvas, (x_offset + 10, PANEL_H - 60), (x_offset + PANEL_W - 10, PANEL_H - 40), COLOR_BOX, -1)
        cv2.rectangle(canvas, (x_offset + 10, PANEL_H - 60), (x_offset + 10 + bar_w, PANEL_H - 40), color, -1)
        cv2.putText(canvas, f"{confidence*100:.1f}%", (x_offset + 10, PANEL_H - 25),
                    FONT, 0.6, COLOR_WHITE, 1)

    # Latency
    if latency_ms is not None:
        cv2.putText(canvas, f"Latency: {latency_ms:.1f} ms", (x_offset + PANEL_W - 200, PANEL_H - 25),
                    FONT, 0.6, COLOR_WHITE, 1)


def draw_bottom_bar(canvas, fps, used_mb, total_mb, gpu_util):
    """Draw the bottom stats bar."""
    y = PANEL_H
    cv2.rectangle(canvas, (0, y), (TOTAL_W, TOTAL_H), (20, 20, 20), -1)

    # Divider line
    cv2.line(canvas, (0, y), (TOTAL_W, y), COLOR_DIVIDER, 2)

    # FPS
    cv2.putText(canvas, f"FPS: {fps:.1f}", (20, y + 50), FONT, 0.8, COLOR_WHITE, 2)

    # VRAM
    vram_text = f"VRAM: {used_mb} / {total_mb} MB"
    cv2.putText(canvas, vram_text, (200, y + 50), FONT, 0.8, COLOR_GRAY, 2)

    # GPU util
    gpu_text = f"GPU Util: {gpu_util}%"
    cv2.putText(canvas, gpu_text, (600, y + 50), FONT, 0.8, COLOR_GRAY, 2)

    # Center divider of split panels
    cv2.line(canvas, (TOTAL_W // 2, 0), (TOTAL_W // 2, PANEL_H), COLOR_DIVIDER, 2)

    # Help text
    cv2.putText(canvas, "Press Q to quit", (TOTAL_W - 200, y + 50), FONT, 0.6, COLOR_GRAY, 1)


def crop_hand_region(frame, hand_landmarks, padding=0.2):
    """
    Given MediaPipe hand landmarks on the original frame,
    return a 64x64 grayscale crop of the bounding box around the hand.
    Returns None if crop is invalid.
    """
    h, w = frame.shape[:2]
    x_coords = [lm.x for lm in hand_landmarks.landmark]
    y_coords = [lm.y for lm in hand_landmarks.landmark]

    x_min = max(0, int((min(x_coords) - padding) * w))
    x_max = min(w, int((max(x_coords) + padding) * w))
    y_min = max(0, int((min(y_coords) - padding) * h))
    y_max = min(h, int((max(y_coords) + padding) * h))

    if x_max <= x_min or y_max <= y_min:
        return None, None

    crop = frame[y_min:y_max, x_min:x_max]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_64 = cv2.resize(gray, (64, 64))

    # Also return the bounding box for drawing
    bbox = (x_min, y_min, x_max, y_max)
    return gray_64, bbox


# Main loop
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, PANEL_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PANEL_H)

print("\nDemo running. Press Q to quit.\n")

# FPS tracking
fps = 0.0
frame_count = 0
fps_start = time.time()

# Prediction state (persists across frames when no hand found)
pt_pred = None
pt_conf = None
pt_lat = None
tf_pred = None
tf_conf = None
tf_lat = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read from webcam.")
        break

    frame = cv2.flip(frame, 1)  # Mirror for natural feel
    canvas = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)

    # MediaPipe hand detection
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_detected = False
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        crop_gray, bbox = crop_hand_region(frame, hand_landmarks)

        if crop_gray is not None:
            hand_detected = True

            # Draw bounding box on frame (shown in both panels)
            if bbox:
                x_min, y_min, x_max, y_max = bbox
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), COLOR_WHITE, 2)

            # Draw landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Run both inferences
            pt_pred, pt_conf, pt_lat = pt_model.predict(crop_gray)
            tf_pred, tf_conf, tf_lat = tf_model.predict(crop_gray)

    # Draw both panels with same webcam frame
    draw_panel(canvas, 0, "PyTorch (CUDA)", COLOR_PYTORCH,
               pt_pred if hand_detected else None,
               pt_conf if hand_detected else None,
               pt_lat if hand_detected else None,
               frame)

    draw_panel(canvas, PANEL_W, "TensorFlow (CUDA)", COLOR_TF,
               tf_pred if hand_detected else None,
               tf_conf if hand_detected else None,
               tf_lat if hand_detected else None,
               frame)

    # GPU stats
    used_mb, total_mb, gpu_util = get_gpu_stats()

    # FPS calculation
    frame_count += 1
    elapsed = time.time() - fps_start
    if elapsed > 0.5:
        fps = frame_count / elapsed
        frame_count = 0
        fps_start = time.time()

    draw_bottom_bar(canvas, fps, used_mb, total_mb, gpu_util)

    cv2.imshow(WINDOW_NAME, canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
pynvml.nvmlShutdown()
print("Demo closed.")
