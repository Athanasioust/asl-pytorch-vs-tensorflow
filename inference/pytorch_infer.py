import torch
import numpy as np
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.pytorch_model import ASLNet


class PyTorchInference:
    def __init__(self, weights_path, class_names, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = class_names
        self.model = ASLNet(num_classes=len(class_names)).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()
        print(f"[PyTorch] Model loaded on {self.device}")

    def preprocess(self, crop_gray_64):
        """
        Input: numpy array (64, 64) uint8 grayscale
        Output: torch tensor (1, 1, 64, 64) float32 normalized, on device
        """
        img = crop_gray_64.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1, 1, 64, 64)
        return tensor.to(self.device)

    def predict(self, crop_gray_64):
        """
        Returns: (class_name, confidence_float, inference_ms_float)
        """
        tensor = self.preprocess(crop_gray_64)
        start = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
        end = time.perf_counter()

        confidence, predicted_idx = probs.max(1)
        class_name = self.class_names[predicted_idx.item()]
        confidence_val = confidence.item()
        latency_ms = (end - start) * 1000.0

        return class_name, confidence_val, latency_ms
