import torch.nn as nn

from models.landmark_utils import NUM_FEATURES


class ASLNet(nn.Module):
    """Small MLP that classifies a normalized 63-D hand-landmark vector.

    Replaces the old 64x64 grayscale CNN. Working on landmark geometry instead
    of raw pixels makes the model tiny (~50 KB), sub-millisecond to run, and far
    more robust to background/lighting/camera differences.
    """

    def __init__(self, num_classes=29, in_features=NUM_FEATURES):
        super(ASLNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)
