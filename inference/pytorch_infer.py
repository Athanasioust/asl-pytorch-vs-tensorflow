import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from models.pytorch_model import ASLNet


class PyTorchInference:
    def __init__(self, weights_path, class_names, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = class_names
        self.model = ASLNet(num_classes=len(class_names)).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()
        print(f"[PyTorch] Model loaded on {self.device}")

    def predict(self, landmark_vec):
        """Classify one normalized 63-D landmark vector.

        Args:
            landmark_vec: np.ndarray shape (63,), already normalized by
                models.landmark_utils.normalize_landmarks.

        Returns:
            (class_name, confidence_float, inference_ms_float)
        """
        tensor = torch.from_numpy(
            np.asarray(landmark_vec, dtype=np.float32)[np.newaxis, :]
        ).to(self.device)

        start = time.perf_counter()
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)
        latency_ms = (time.perf_counter() - start) * 1000.0

        confidence, predicted_idx = probs.max(1)
        return self.class_names[predicted_idx.item()], confidence.item(), latency_ms
