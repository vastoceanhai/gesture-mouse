"""Compact verifier that resolves a detected hand into a full gesture vocabulary."""
from pathlib import Path

from settings import DATA, RESULTS

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


CLASS_NAMES = (
    "call", "dislike", "fist", "four", "like", "mute", "no_gesture", "ok", "one",
    "palm", "peace", "peace_inverted", "rock", "stop", "stop_inverted", "three",
    "three2", "two_up", "two_up_inverted",
)
CROP_SIZE = 96
VERIFIER_PATH = RESULTS / "crop_classifier" / "best.pt"


def crop_rgb(rgb, xyxy):
    """Crop a padded, square view of the hand from pixel coordinates."""
    image_height, image_width = rgb.shape[:2]
    x1, y1, x2, y2 = xyxy
    x1 = max(0.0, min(image_width, x1))
    y1 = max(0.0, min(image_height, y1))
    x2 = max(0.0, min(image_width, x2))
    y2 = max(0.0, min(image_height, y2))
    side = 1.30 * max(x2 - x1, y2 - y1, 1.0)
    left, top = (x1 + x2 - side) / 2, (y1 + y2 - side) / 2
    scale = CROP_SIZE / side
    transform = np.array([[scale, 0.0, -left * scale],
                          [0.0, scale, -top * scale]], dtype=np.float32)
    return cv2.warpAffine(rgb, transform, (CROP_SIZE, CROP_SIZE),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(114, 114, 114))


class GestureClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        mobile = mobilenet_v3_small()
        if pretrained:
            state = torch.load(DATA / "mobilenet_v3_small-047dcff4.pth", map_location="cpu", weights_only=True)
            mobile.load_state_dict(state)
        self.features = mobile.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(576, 256), nn.Hardswish(), nn.Dropout(0.15), nn.Linear(256, len(CLASS_NAMES)),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def embedding(self, rgb):
        data = (rgb.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        return self.pool(self.features(data)).flatten(1)

    def forward(self, rgb):
        return self.classifier(self.embedding(rgb))


def load_classifier(path, device):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASS_NAMES:
        raise ValueError("Gesture verifier class order differs from its checkpoint")
    model = GestureClassifier()
    model.load_state_dict(checkpoint["model"])
    return model.to(device=device, memory_format=torch.channels_last).eval()
