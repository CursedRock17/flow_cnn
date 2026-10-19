"""Small two-frame CNN: grayscale pixels in, heading forward/right m/s out."""

import torch
from torch import nn


class VelocityCNN(nn.Module):
    # Convolution Neural Network (CNN) to calculate Drone Velocity
    def __init__(self, attention=False):
        super().__init__()
        # Architecture: 2 frames → 24×64×64 → 32×32×32 → 48×16×16 → 64×8×8.
        # Pool the 64 feature maps, then predict forward and right velocity in m/s.
        self.layers = nn.Sequential(
            nn.Conv2d(2, 24, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 2),
        )
        # Compare spatial locations before pooling removes their layout.
        # Attention compares all 64 locations in the final feature map.
        self.attention = (
            nn.MultiheadAttention(64, num_heads=1, batch_first=True)
            if attention
            else None
        )
        # Normalize each location's features before comparing locations.
        self.token_norm = nn.LayerNorm(64) if attention else None

    def forward(self, x):
        # Shared normalization preserves differences between the two exposures.
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(0.02)
        x = (x - mean) / std
        if self.attention is None:
            return self.layers(x)
        # Let image regions exchange information before pooling removes their positions.
        # Turn the 8×8 feature map into 64 tokens, one for each image location.
        features = self.layers[:8](x)
        tokens = features.flatten(2).transpose(1, 2)
        normalized = self.token_norm(tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        features = (tokens + attended).transpose(1, 2).reshape_as(features)
        return self.layers[8:](features)


def load_model(path):
    # Read the saved architecture settings before rebuilding the matching network.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["pair_dt"] != 0.1 or checkpoint["image_size"] != 64:
        raise ValueError("Checkpoint camera contract does not match this experiment")
    architecture = checkpoint.get("architecture", "baseline")
    if architecture not in ("baseline", "attention"):
        raise ValueError(f"Unknown checkpoint architecture: {architecture}")
    model = VelocityCNN(attention=architecture == "attention")
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
