import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

from models.tf_model import build_asl_model
from models.landmark_utils import NUM_FEATURES, augment_landmarks

# Config
LANDMARKS_NPZ = "data/landmarks/train.npz"
CLASS_NAMES_PATH = "models/weights/class_names.json"
WEIGHTS_PATH = "models/weights/tf_asl.h5"
BATCH_SIZE = 128
EPOCHS = 40
LR = 0.001
VAL_SPLIT = 0.2
SEED = 42

# GPU setup - limit memory growth
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
print(f"GPUs available: {gpus}")

_rng = np.random.default_rng(SEED)


def main():
    if not os.path.exists(LANDMARKS_NPZ):
        sys.exit(
            f"'{LANDMARKS_NPZ}' not found. Run `python data/extract_landmarks.py` first."
        )

    data = np.load(LANDMARKS_NPZ)
    X, y = data["X"].astype(np.float32), data["y"].astype(np.int64)

    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    num_classes = len(class_names)
    print(f"Loaded {len(X)} samples, {num_classes} classes: {class_names}")

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    n_val = int(VAL_SPLIT * len(X))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    def _aug_batch(batch):
        arr = batch.numpy()
        out = np.stack([augment_landmarks(v, _rng) for v in arr])
        return out.astype(np.float32)

    def aug_map(vecs, labels):
        vecs = tf.py_function(_aug_batch, [vecs], tf.float32)
        vecs.set_shape([None, NUM_FEATURES])
        return vecs, labels

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train), seed=SEED)
        .batch(BATCH_SIZE)
        .map(aug_map)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    model = build_asl_model(num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    model.summary()

    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            WEIGHTS_PATH, monitor='val_accuracy', save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=4, verbose=1
        ),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks
    )

    print("\nTraining complete.")
    print(f"Best Val Acc: {max(history.history['val_accuracy']):.4f}")
    print(f"Weights saved to: {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
