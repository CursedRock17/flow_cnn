"""Small two-frame CNN: grayscale pixels in, heading forward/right m/s out."""

import torch
from torch import nn


class VelocityCNN(nn.Module):
    # Convolution Neural Network (CNN) to calculate Drone Velocity
    def __init__(
        self,
        attention=False,
        widths=(24, 32, 48, 64),
        first_kernel=5,
        heads=1,
        positional=False,
        input_norm=True,
    ):
        super().__init__()
        # Default architecture: 2 frames → 24×64×64 → 32×32×32 → 48×16×16 → 64×8×8.
        # Each layer after the first halves the feature map; widths sets the depth.
        # Pool the last feature maps, then predict forward and right velocity in m/s.
        layers, channels = [], 2
        for i, width in enumerate(widths):
            kernel, stride = (first_kernel, 1) if i == 0 else (3, 2)
            layers += [
                nn.Conv2d(channels, width, kernel, stride=stride, padding=kernel // 2),
                nn.ReLU(),
            ]
            channels = width
        self.conv_count = 2 * len(widths)
        self.layers = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 2)
        )
        self.input_norm = input_norm
        # Compare spatial locations before pooling removes their layout.
        # Attention compares all locations in the final feature map.
        self.attention = (
            nn.MultiheadAttention(channels, num_heads=heads, batch_first=True)
            if attention
            else None
        )
        # Normalize each location's features before comparing locations.
        self.token_norm = nn.LayerNorm(channels) if attention else None
        # Optionally tell attention where each location sits in the image.
        side = 64 // 2 ** (len(widths) - 1)
        self.position = (
            nn.Parameter(torch.zeros(1, side * side, channels))
            if attention and positional
            else None
        )

    def forward(self, x):
        if self.input_norm:
            # Shared normalization preserves differences between the two exposures.
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(0.02)
            x = (x - mean) / std
        if self.attention is None:
            return self.layers(x)
        # Let image regions exchange information before pooling removes their positions.
        # Turn the final feature map into tokens, one for each image location.
        features = self.layers[: self.conv_count](x)
        tokens = features.flatten(2).transpose(1, 2)
        if self.position is not None:
            tokens = tokens + self.position
        normalized = self.token_norm(tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        features = (tokens + attended).transpose(1, 2).reshape_as(features)
        return self.layers[self.conv_count :](features)


def load_model(path):
    # Read the saved architecture settings before rebuilding the matching network.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["pair_dt"] != 0.1 or checkpoint["image_size"] != 64:
        raise ValueError("Checkpoint camera contract does not match this experiment")
    architecture = checkpoint.get("architecture", "baseline")
    if architecture not in ("baseline", "attention"):
        raise ValueError(f"Unknown checkpoint architecture: {architecture}")
    # Checkpoints without model_config use the default layer sizes.
    model = VelocityCNN(
        attention=architecture == "attention", **checkpoint.get("model_config", {})
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
