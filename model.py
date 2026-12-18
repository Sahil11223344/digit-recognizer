"""CNN used for both MNIST (10 classes) and EMNIST-balanced (47 classes)."""
import torch.nn as nn

# EMNIST "balanced" has 47 classes: digits, uppercase, and 11 lowercase
# letters (the lowercase ones that look different from their uppercase form).
LABELS = {
    "mnist": list("0123456789"),
    "emnist": list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"),
}


class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Input: 1 x 28 x 28
        self.features = nn.Sequential(
            # Block 1: learn edges and strokes
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # -> 32 x 14 x 14
            nn.Dropout(0.25),
            # Block 2: combine strokes into loops, corners, curves
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # -> 64 x 7 x 7
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
