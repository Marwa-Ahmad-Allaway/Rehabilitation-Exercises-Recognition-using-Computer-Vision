

"""1D CNN classifier for hand exercise sequences."""

from torch import nn


class GestureCNN(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()

        self.features = nn.Sequential(
            # Input: (batch, 78, 30)
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        # Input: (batch, frames, features)
        x = x.transpose(1, 2)

        x = self.features(x)
        return self.classifier(x)
