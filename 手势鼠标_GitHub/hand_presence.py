"""Reject non-hand proposals from the existing spatial crop features."""
from pathlib import Path

from settings import RESULTS

import torch
from torch import nn


PRESENCE_PATH = RESULTS / "hand_presence" / "best.pt"
EMBEDDING_SIZE = 576


class HandPresence(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(EMBEDDING_SIZE))
        self.register_buffer("scale", torch.ones(EMBEDDING_SIZE))
        self.head = nn.Sequential(nn.Linear(EMBEDDING_SIZE, 32), nn.SiLU(),
                                  nn.Dropout(0.12), nn.Linear(32, 1))

    def forward(self, embedding):
        normalized = ((embedding.float() - self.mean) / self.scale).clamp(-12, 12)
        return self.head(normalized).squeeze(-1).float()


def load_presence(path, device):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = HandPresence()
    model.load_state_dict(checkpoint["model"])
    return model.to(device=device).eval()
