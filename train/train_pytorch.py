import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models.pytorch_model import ASLNet
from models.landmark_utils import augment_landmarks

# Config
LANDMARKS_NPZ = "data/landmarks/train.npz"
CLASS_NAMES_PATH = "models/weights/class_names.json"
WEIGHTS_PATH = "models/weights/pytorch_asl.pt"
BATCH_SIZE = 128
EPOCHS = 40
LR = 0.001
VAL_SPLIT = 0.2
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Training on: {DEVICE}")


class LandmarkDataset(Dataset):
    """Wraps the (N, 63) landmark array. Augments on the fly during training."""

    def __init__(self, X, y, train=False, seed=SEED):
        self.X = X
        self.y = y
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        vec = self.X[idx]
        if self.train:
            vec = augment_landmarks(vec, self.rng)
        return torch.from_numpy(vec), int(self.y[idx])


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

    # Stratified-ish split via a shuffled index.
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    n_val = int(VAL_SPLIT * len(X))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    train_ds = LandmarkDataset(X[train_idx], y[train_idx], train=True)
    val_ds = LandmarkDataset(X[val_idx], y[val_idx], train=False)

    # drop_last avoids a size-1 final batch, which BatchNorm1d rejects in train mode.
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = ASLNet(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for vecs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False):
            vecs, labels = vecs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(vecs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / total
        train_loss = running_loss / len(train_loader)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for vecs, labels in val_loader:
                vecs, labels = vecs.to(DEVICE), labels.to(DEVICE)
                val_correct += model(vecs).argmax(1).eq(labels).sum().item()
                val_total += labels.size(0)
        val_acc = 100.0 * val_correct / val_total
        scheduler.step(train_loss)

        print(f"Epoch {epoch+1}: Loss={train_loss:.4f} | Train Acc={train_acc:.2f}% | Val Acc={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
            torch.save(model.state_dict(), WEIGHTS_PATH)
            print(f"  --> Saved best model (Val Acc: {val_acc:.2f}%)")

    print(f"\nTraining complete. Best Val Acc: {best_val_acc:.2f}%")
    print(f"Weights saved to: {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
