"""A lightweight one-stage detector with a MobileNetV3-Small feature extractor."""
from settings import DATA, GESTURES, SIZE, STRIDE

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small
from torchvision.ops import batched_nms, generalized_box_iou_loss


GRID = SIZE // STRIDE


def conv_block(input_channels, output_channels, kernel=3, groups=1):
    return nn.Sequential(nn.Conv2d(input_channels, output_channels, kernel, padding=kernel // 2,
                                   groups=groups, bias=False), nn.BatchNorm2d(output_channels), nn.SiLU())


class GestureDetector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        mobilenet = mobilenet_v3_small()
        if pretrained:
            path = DATA / "mobilenet_v3_small-047dcff4.pth"
            mobilenet.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.shallow = mobilenet.features[:9]
        self.deep = mobilenet.features[9:12]
        self.project = conv_block(96, 48, kernel=1)
        self.head = nn.Sequential(conv_block(96, 64, kernel=1), conv_block(64, 64, groups=64),
                                  conv_block(64, 64, kernel=1), nn.Conv2d(64, 5 + len(GESTURES), 1))
        with torch.no_grad():
            self.head[-1].bias[0] = -3.5
            self.head[-1].bias[3:5] = -1.6
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        y, x = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
        self.register_buffer("cells", torch.stack((x, y), dim=-1))

    def forward(self, rgb):
        rgb = (rgb.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        fine = self.shallow(rgb)
        coarse = self.project(self.deep(fine))
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        return self.head(torch.cat((fine, coarse), dim=1)).permute(0, 2, 3, 1)

    def boxes(self, offsets):
        center = (offsets[..., :2].sigmoid() + self.cells) / GRID
        half_size = offsets[..., 2:].sigmoid() / 2
        return torch.cat((center - half_size, center + half_size), dim=-1)

    def detections(self, raw, confidence=0.005, iou=0.45):
        classes = raw[..., 5:].float().softmax(dim=-1)
        class_scores, labels = classes.max(dim=-1)
        scores = class_scores * raw[..., 0].float().sigmoid()
        boxes = self.boxes(raw[..., 1:5].float()).clamp_(0, 1)
        results = []
        for sample_boxes, sample_scores, sample_labels in zip(boxes, scores, labels):
            mask = sample_scores >= confidence
            sample_boxes = sample_boxes[mask]
            sample_scores = sample_scores[mask]
            sample_labels = sample_labels[mask]
            keep = batched_nms(sample_boxes, sample_scores, sample_labels, iou)[:50]
            results.append(torch.cat((sample_labels[keep, None], sample_scores[keep, None],
                                      sample_boxes[keep]), dim=1).cpu().numpy())
        return results


def detector_loss(model, raw, targets):
    raw = raw.float()
    positive = targets[..., 0].bool()
    truth = targets[..., 0]
    logits = raw[..., 0]
    probability = logits.sigmoid()
    focus = (truth - probability).square()
    weight = torch.where(positive, 1.0, 0.5)
    object_loss = (F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
                   * focus * weight).sum() / positive.sum().clamp_min(1)
    pred_boxes = model.boxes(raw[..., 1:5])[positive]
    true_boxes = targets[..., 1:5][positive]
    # Empty tensors produce zero sums when a batch contains only negative examples.
    count = positive.sum().clamp_min(1)
    box_loss = generalized_box_iou_loss(pred_boxes, true_boxes, reduction="sum") / count
    class_loss = F.cross_entropy(raw[..., 5:][positive], targets[..., 5][positive].long(),
                                 reduction="sum") / count
    return object_loss + 4.0 * box_loss + class_loss


def load_detector(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = GestureDetector().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model
