"""
Shared hand-landmark preprocessing.

This module is the single source of truth for turning the 21 MediaPipe hand
landmarks into the fixed-length feature vector the models consume. Training
(``data/extract_landmarks.py``) and live inference (``demo.py``) BOTH import
``normalize_landmarks`` from here, so the preprocessing can never drift between
the two — which is the classic reason a model that scores well in training
falls apart on a real webcam.

Why landmarks instead of pixels?
    The geometry of the hand skeleton is invariant to background, lighting and
    skin tone, and (after the normalization below) to where the hand is in the
    frame and how big it is. That is exactly the generalization the old
    64x64-grayscale CNN lacked.
"""

import numpy as np

NUM_LANDMARKS = 21            # MediaPipe Hands returns 21 (x, y, z) points
NUM_FEATURES = NUM_LANDMARKS * 3   # 63 floats per sample

# Landmark indices we use as the scale reference (wrist -> middle-finger MCP).
WRIST = 0
MIDDLE_MCP = 9


def normalize_landmarks(landmarks):
    """Turn raw MediaPipe landmarks into a translation/scale-invariant vector.

    Args:
        landmarks: array-like of shape (21, 3). Each row is one landmark's
            (x, y, z) as returned by MediaPipe (x, y in [0, 1] image space,
            z a relative depth in roughly the same units as x).

    Returns:
        np.ndarray of shape (63,), float32. Centered on the wrist and scaled so
        the hand has a consistent size regardless of distance from the camera.
        Rotation is intentionally preserved — orientation is part of the sign.
    """
    pts = np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, 3)

    # Translate so the wrist sits at the origin -> position-in-frame invariant.
    pts = pts - pts[WRIST]

    # Scale by overall hand span (largest wrist-to-landmark distance) ->
    # distance-from-camera invariant. Guard against a degenerate all-zero hand.
    max_dist = float(np.max(np.linalg.norm(pts, axis=1)))
    if max_dist > 1e-6:
        pts = pts / max_dist

    return pts.reshape(-1).astype(np.float32)


def landmarks_from_mediapipe(hand_landmarks):
    """Extract a (21, 3) array from a MediaPipe ``hand_landmarks`` object."""
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )


def augment_landmarks(vec, rng, rot_deg=15.0, jitter=0.02, flip_prob=0.5):
    """Cheap landmark-space augmentation used during training only.

    Makes the classifier robust to the variations a fixed dataset (e.g. Kaggle's
    single signer) never shows: hand tilt, small position noise, and left vs.
    right hand.

    Args:
        vec: (63,) normalized landmark vector.
        rng: a ``numpy.random.Generator``.
        rot_deg: max absolute in-plane rotation, degrees.
        jitter: stddev of Gaussian noise added to every coordinate.
        flip_prob: probability of mirroring the hand (negate x).
    """
    pts = np.asarray(vec, dtype=np.float32).reshape(NUM_LANDMARKS, 3).copy()

    # Random mirror -> works for either hand.
    if rng.random() < flip_prob:
        pts[:, 0] = -pts[:, 0]

    # Random in-plane (x, y) rotation -> robust to hand tilt / camera angle.
    theta = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    c, s = np.cos(theta), np.sin(theta)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    pts[:, 0] = c * x - s * y
    pts[:, 1] = s * x + c * y

    # Small coordinate jitter.
    pts += rng.normal(0.0, jitter, size=pts.shape).astype(np.float32)

    return pts.reshape(-1).astype(np.float32)
