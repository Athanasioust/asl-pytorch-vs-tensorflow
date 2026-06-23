import time

import numpy as np
import tensorflow as tf


class TensorFlowInference:
    def __init__(self, weights_path, class_names):
        gpus = tf.config.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        self.class_names = class_names
        self.model = tf.keras.models.load_model(weights_path)
        # Warm up so the first real prediction isn't paying graph-build cost.
        self.model.predict(np.zeros((1, self.model.input_shape[-1]), dtype=np.float32), verbose=0)
        print(f"[TensorFlow] Model loaded. GPU: {gpus}")

    def predict(self, landmark_vec):
        """Classify one normalized 63-D landmark vector.

        Returns:
            (class_name, confidence_float, inference_ms_float)
        """
        tensor = np.asarray(landmark_vec, dtype=np.float32)[np.newaxis, :]

        start = time.perf_counter()
        probs = self.model.predict(tensor, verbose=0)
        latency_ms = (time.perf_counter() - start) * 1000.0

        predicted_idx = int(np.argmax(probs[0]))
        return self.class_names[predicted_idx], float(probs[0][predicted_idx]), latency_ms
