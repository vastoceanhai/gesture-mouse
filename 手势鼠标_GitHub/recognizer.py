"""Two-stage hand localization and gesture recognition for the live mouse."""
from dataclasses import dataclass, fields
import json
from pathlib import Path

from settings import GESTURES, RESULTS, SIZE

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from classifier import CLASS_NAMES, crop_rgb, load_classifier
from controller import CLICK_ACTIONS, PrecisionController
from detector import load_detector
from metrics import iou_many
from prepare import letterbox


COMMAND_INDICES = tuple(CLASS_NAMES.index(gesture) for gesture in GESTURES)
ROI_TO_COMMAND = np.full(len(CLASS_NAMES), -1, dtype=np.int64)
ROI_TO_COMMAND[list(COMMAND_INDICES)] = np.arange(len(GESTURES))
MAX_PROPOSALS = 4
CACHE_PROPOSAL_FLOOR = 0.08
EXTENDED_GESTURES = (*GESTURES, "ok", "rock")
EXTENDED_CLASS_IDS = np.full(len(CLASS_NAMES), -1, dtype=np.int64)
EXTENDED_CLASS_IDS[[CLASS_NAMES.index(name) for name in EXTENDED_GESTURES]] = np.arange(len(EXTENDED_GESTURES))
EXTENDED_CLICK_IDS = [EXTENDED_GESTURES.index(name) for name in CLICK_ACTIONS]
LOWER_EDGE_PAD_RATIO = 0.14
LOWER_EDGE_COMMANDS = tuple(EXTENDED_GESTURES.index(name) for name in ("palm", "like"))


@dataclass(frozen=True)
class Rule:
    proposal_floor: float
    crop_floor: float
    crop_margin: float
    class_agreement: float
    confidence: float
    click_offset: float
    max_proposals: int

    @classmethod
    def from_json(cls, config):
        return cls(**{field.name: config[field.name] for field in fields(cls)})


@dataclass(frozen=True)
class ActionRule:
    proposal_floor: float
    crop_floor: float
    confidence: float
    click_offset: float
    click_margin: float
    max_proposals: int

    @classmethod
    def from_json(cls, config):
        return cls(**{field.name: config[field.name] for field in fields(cls)})


def calibrate_scores(detector_scores, crop_scores, rule):
    """Vectorized fusion used by both live recognition and threshold evaluation."""
    best = crop_scores.argmax(axis=-1)
    commands = ROI_TO_COMMAND[best]
    crop_best = crop_scores.max(axis=-1)
    second = np.partition(crop_scores, -2, axis=-1)[..., -2]
    detector_best = detector_scores.max(axis=-1)
    same_class = np.take_along_axis(detector_scores, commands.clip(min=0)[..., None], axis=-1)[..., 0]
    detector_strength = detector_best * (1 - rule.class_agreement) + same_class * rule.class_agreement
    score = np.sqrt(detector_strength * crop_best)
    eligible = ((commands >= 0) & (detector_best >= rule.proposal_floor) & (crop_best >= rule.crop_floor)
                & (crop_best - second >= rule.crop_margin))
    return commands, score, eligible


def decode_commands(detector_scores, crop_scores, rule, confidence=None):
    commands, scores, valid = calibrate_scores(detector_scores, crop_scores, rule)
    threshold = rule.confidence if confidence is None else confidence
    valid &= scores >= threshold + rule.click_offset * (commands == GESTURES.index("like"))
    return commands, scores, valid


def action_components(detector_scores, crop_scores):
    commands = EXTENDED_CLASS_IDS[crop_scores.argmax(axis=-1)]
    crop_best = crop_scores.max(axis=-1)
    margin = crop_best - np.partition(crop_scores, -2, axis=-1)[..., -2]
    hand = detector_scores[..., 0]
    return commands, hand, crop_best, margin


def pass_action_scores(commands, hand, crop, margin, rule, confidence=None):
    clicks = np.isin(commands, EXTENDED_CLICK_IDS)
    scores = np.sqrt(hand * crop)
    threshold = rule.confidence if confidence is None else confidence
    passes = ((commands >= 0) & (hand >= rule.proposal_floor) & (crop >= rule.crop_floor)
              & (scores >= threshold + rule.click_offset * clicks) & (~clicks | (margin >= rule.click_margin)))
    return scores, passes


def _localized_result(name, box, score):
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    return name, center, box, float(score)


def lower_edge_support(candidate):
    detector_scores, _, boxes = candidate
    return (detector_scores[:, 0] >= 0.16) & (boxes[:, 3] >= 0.80)


def resolve_lower_edge_retry(initial, padded, height_ratio, rule, confidence=None):
    """Accept a recovered lower hand only when both views support its location."""
    detector_scores, crop_scores, padded_boxes = padded
    if not len(padded_boxes):
        return None
    components = action_components(detector_scores, crop_scores)
    commands = components[0]
    scores, valid = pass_action_scores(*components, rule, confidence)
    source_boxes = padded_boxes * [1, height_ratio, 1, height_ratio]
    valid &= (np.isin(commands, LOWER_EDGE_COMMANDS) & (source_boxes[:, 1] >= 0.40)
              & (source_boxes[:, 3] >= 0.85) & (source_boxes[:, 3] <= 1.06))
    source_boxes = source_boxes.clip(0, 1)
    _, original_crops, original_boxes = initial
    anchors = lower_edge_support(initial)
    like_evidence = original_crops[:, CLASS_NAMES.index("like")] >= 0.20
    for index in np.flatnonzero(valid):
        overlapping = anchors & (iou_many(source_boxes[index], original_boxes) >= 0.20)
        if commands[index] == EXTENDED_GESTURES.index("like"):
            overlapping &= like_evidence
        valid[index] = overlapping.any()
    if not valid.any():
        return None
    best = np.where(valid, scores, -1).argmax()
    return _localized_result(EXTENDED_GESTURES[commands[best]], source_boxes[best], scores[best])


class TwoStageRecognizer:
    def __init__(self, detector, classifier, device, rule, controller_options, extended=False,
                 presence=None, presence_threshold=0.0):
        self.detector = detector
        self.classifier = classifier
        self.device = device
        self.rule = rule
        self.controller_options = controller_options
        self.extended = extended
        self.presence = presence
        self.presence_threshold = presence_threshold

    def new_controller(self, sensitivity=None, *, continuous_scroll=False, fist_scroll=False,
                       adaptive_pointer=False):
        options = dict(self.controller_options)
        if sensitivity is not None:
            options["sensitivity"] = sensitivity
        return PrecisionController(extended=self.extended, continuous_scroll=continuous_scroll,
                                   fist_scroll=fist_scroll, adaptive_pointer=adaptive_pointer, **options)

    @torch.inference_mode()
    def proposals(self, rgbs, count=MAX_PROPOSALS):
        """Return scored candidate crops and boxes normalized to the original frame."""
        canvas, geometry = zip(*(letterbox(frame) for frame in rgbs))
        images = torch.from_numpy(np.stack(canvas)).to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            raw = self.detector(images)
        raw = raw.float()
        detector_scores = raw[..., :1].sigmoid()
        if not self.extended:
            detector_scores = detector_scores * raw[..., 5:].softmax(dim=-1)
        detector_scores = detector_scores.flatten(1, 2)
        boxes = self.detector.boxes(raw[..., 1:5]).flatten(1, 2).clamp_(0, 1)
        packed = []
        crops = []
        for rgb, (left, top, w, h), sample_scores, sample_boxes in zip(rgbs, geometry, detector_scores, boxes):
            ranks = sample_scores.max(dim=-1).values
            mask = ranks >= CACHE_PROPOSAL_FLOOR
            candidates = sample_boxes[mask]
            keep = nms(candidates, ranks[mask], 0.45)[:MAX_PROPOSALS]
            candidates = candidates[keep].cpu().numpy()
            scores = sample_scores[mask][keep].cpu().numpy()
            candidates = np.clip((candidates * SIZE - [left, top, left, top]) / [w, h, w, h], 0, 1)
            height, width = rgb.shape[:2]
            lengths = (candidates[:, 2:] - candidates[:, :2]) * [width, height]
            valid = lengths.min(axis=1) >= 5
            candidates, scores = candidates[valid][:count], scores[valid][:count]
            crops.extend(crop_rgb(rgb, tuple(box * [width, height, width, height])) for box in candidates)
            packed.append((scores, candidates))

        crop_probs = np.empty((0, len(CLASS_NAMES)), dtype=np.float32)
        if crops:
            crop_tensor = torch.from_numpy(np.stack(crops)).to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                if self.presence is None:
                    logits = self.classifier(crop_tensor)
                else:
                    embedding = self.classifier.embedding(crop_tensor)
                    logits = self.classifier.classifier(embedding)
            probabilities = logits.float().softmax(dim=-1)
            if self.presence is not None:
                presence = self.presence(embedding.float()).reshape(-1).sigmoid()
                probabilities[presence < self.presence_threshold] = 0
            crop_probs = probabilities.cpu().numpy()
        index = 0
        results = []
        for scores, candidates in packed:
            end = index + len(candidates)
            results.append((scores, crop_probs[index:end], candidates))
            index = end
        return results

    def classify(self, frame, confidence=None, *, border_retry=False):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        initial = self.proposals([rgb], self.rule.max_proposals)[0]
        detector_scores, crop_scores, boxes = initial
        if not len(boxes):
            return None, None, None, 0.0
        if self.extended:
            components = action_components(detector_scores, crop_scores)
            scores, valid = pass_action_scores(*components, self.rule, confidence)
            commands, names = components[0], EXTENDED_GESTURES
        else:
            commands, scores, valid = decode_commands(detector_scores, crop_scores, self.rule, confidence)
            names = GESTURES
        if valid.any():
            selected = np.where(valid, scores, -1).argmax()
            return _localized_result(names[commands[selected]], boxes[selected], scores[selected])
        if border_retry and self.extended and self.presence is not None and lower_edge_support(initial).any():
            height = rgb.shape[0]
            padding = max(1, round(height * LOWER_EDGE_PAD_RATIO))
            padded = cv2.copyMakeBorder(rgb, 0, padding, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            alternate = self.proposals([padded], self.rule.max_proposals)[0]
            result = resolve_lower_edge_retry(initial, alternate, (height + padding) / height, self.rule, confidence)
            if result is not None:
                return result
        return None, None, None, 0.0


def load_recognizer(weights, device, config_path=None):
    path = Path(config_path) if config_path is not None else RESULTS / "final" / "deployment.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    classifier_weights = path.parent / config["classifier_weights"]
    if "locator_weights" in config:
        from hand_locator import load_locator

        locator = load_locator(path.parent / config["locator_weights"], device)
        verifier = None
        presence_threshold = 0.0
        if "presence_weights" in config:
            from hand_presence import load_presence

            presence_threshold = float(config["presence_threshold"])
            if not 0 < presence_threshold < 1:
                raise ValueError("Hand verification threshold must be between 0 and 1")
            verifier = load_presence(path.parent / config["presence_weights"], device)
        return TwoStageRecognizer(locator, load_classifier(classifier_weights, device), device,
                                  ActionRule.from_json(config["rule"]), config["controller"], extended=True,
                                  presence=verifier, presence_threshold=presence_threshold)
    return TwoStageRecognizer(load_detector(weights, device), load_classifier(classifier_weights, device),
                              device, Rule.from_json(config["rule"]), config["controller"])
