import tensorflow as tf
import numpy as np
import time
import os


class TensorFlowInference:
    def __init__(self, weights_path, class_names):
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

        self.class_names = class_names
        self.model = tf.keras.models.load_model(weights_path)
        # Warm up the model with a dummy pass
        dummy = np.zeros((1, 64, 64, 1), dtype=np.float32)
        self.model.predict(dummy, verbose=0)
        print(f"[TensorFlow] Model loaded. GPU: {gpus}")

    def preprocess(self, crop_gray_64):
        """
        Input: numpy array (64, 64) uint8 grayscale
        Output: numpy array (1, 64, 64, 1) float32 normalized
        """
        img = crop_gray_64.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = img[..., np.newaxis]   # (64, 64, 1)
        img = img[np.newaxis, ...]   # (1, 64, 64, 1)
        return img

    def predict(self, crop_gray_64):
        """
        Returns: (class_name, confidence_float, inference_ms_float)
        """
        tensor = self.preprocess(crop_gray_64)
        start = time.perf_counter()
        probs = self.model.predict(tensor, verbose=0)
        end = time.perf_counter()

        predicted_idx = np.argmax(probs[0])
        confidence_val = float(probs[0][predicted_idx])
        class_name = self.class_names[predicted_idx]
        latency_ms = (end - start) * 1000.0

        return class_name, confidence_val, latency_ms
