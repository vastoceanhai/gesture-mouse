"""Class-agnostic hand localization, including poses outside the command vocabulary."""
from pathlib import Path

from settings import RESULTS
from detector import GestureDetector

import torch
from torch import nn
from torchvision.ops import nms


LOCATOR_PATH = RESULTS / "hand_locator" / "best.pt"


class HandLocator(GestureDetector):
    def __init__(self, initialize_from=None):
        super().__init__()
        prior = self.head[-1]
        self.head[-1] = nn.Conv2d(prior.in_channels, 5, 1)
        if initialize_from is not None:
            checkpoint = torch.load(initialize_from, map_location="cpu", weights_only=True)
            state = dict(checkpoint["model"])
            output = f"head.{len(self.head) - 1}"
            state[f"{output}.weight"] = state[f"{output}.weight"][:5]
            state[f"{output}.bias"] = state[f"{output}.bias"][:5]
            self.load_state_dict(state)

    @torch.no_grad()
    def detections(self, raw, confidence=0.005, iou=0.45):
        scores = raw[..., 0].float().sigmoid()
        boxes = self.boxes(raw[..., 1:5].float()).clamp_(0, 1)
        output = []
        for frame_boxes, frame_scores in zip(boxes, scores):
            mask = frame_scores >= confidence
            chosen_boxes, chosen_scores = frame_boxes[mask], frame_scores[mask]
            indices = nms(chosen_boxes, chosen_scores, iou)[:50]
            best_scores = chosen_scores[indices, None]
            output.append(torch.cat((torch.zeros_like(best_scores), best_scores, chosen_boxes[indices]), dim=1)
                          .cpu().numpy())
        return output


def load_locator(path, device):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = HandLocator()
    model.load_state_dict(checkpoint["model"])
    return model.to(device=device, memory_format=torch.channels_last).eval()
