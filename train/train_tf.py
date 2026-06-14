import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
import numpy as np
import json
from models.tf_model import build_asl_model

# Config
DATA_DIR = "data/asl_dataset/asl_alphabet_train"
WEIGHTS_PATH = "models/weights/tf_asl.h5"
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.001
IMG_SIZE = 64
NUM_CLASSES = 29

# GPU setup - limit memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
print(f"GPUs available: {gpus}")

# Data pipeline using tf.keras preprocessing
# Convert to grayscale, resize, normalize
def preprocess(image, label):
    image = tf.image.rgb_to_grayscale(image)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - 0.5) / 0.5  # normalize to [-1, 1]
    return image, label

def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    return image, label

# Load dataset
train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="rgb",
)

val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="rgb",
)

CLASS_NAMES = train_ds_raw.class_names
print(f"Classes ({len(CLASS_NAMES)}): {CLASS_NAMES}")

# Apply preprocessing
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds_raw.map(preprocess, num_parallel_calls=AUTOTUNE)
train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)
train_ds = train_ds.cache().prefetch(AUTOTUNE)

val_ds = val_ds_raw.map(preprocess, num_parallel_calls=AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# Model
model = build_asl_model(num_classes=NUM_CLASSES, input_shape=(IMG_SIZE, IMG_SIZE, 1))
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Callbacks
os.makedirs("models/weights", exist_ok=True)
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        WEIGHTS_PATH, monitor='val_accuracy', save_best_only=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.1, patience=5, verbose=1
    ),
]

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

print(f"\nTraining complete.")
print(f"Best Val Acc: {max(history.history['val_accuracy']):.4f}")
print(f"Weights saved to: {WEIGHTS_PATH}")

# Save class names
with open("models/weights/class_names.json", "w") as f:
    json.dump(CLASS_NAMES, f)
print("Class names saved to models/weights/class_names.json")
