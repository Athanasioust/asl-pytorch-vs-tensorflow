from tensorflow.keras import layers, models

from models.landmark_utils import NUM_FEATURES


def build_asl_model(num_classes=29, in_features=NUM_FEATURES):
    """Keras MLP mirroring the PyTorch ASLNet, over a 63-D landmark vector.

    Same layer sizes / dropout as the PyTorch model so the PyTorch-vs-TensorFlow
    comparison stays apples-to-apples.
    """
    model = models.Sequential([
        layers.Input(shape=(in_features,)),

        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.3),

        layers.Dense(128),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.3),

        layers.Dense(num_classes, activation='softmax'),
    ])
    return model
