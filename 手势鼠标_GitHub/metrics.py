"""One-to-one, class-aware matching and 101-point interpolated average precision."""
import numpy as np

from settings import GESTURES


def iou_many(box, truth):
    intersection = (np.minimum(box[2:], truth[:, 2:]) - np.maximum(box[:2], truth[:, :2])).clip(0)
    intersection = intersection[:, 0] * intersection[:, 1]
    area = (box[2] - box[0]) * (box[3] - box[1])
    truth_area = (truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1])
    return intersection / np.maximum(area + truth_area - intersection, 1e-10)


def average_precision(hit, positive_count):
    tp = np.cumsum(hit)
    recall = tp / positive_count
    precision = tp / np.arange(1, len(hit) + 1)
    envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.0]
    return float(envelope[np.searchsorted(recall, np.linspace(0, 1, 101))].mean())


def detection_metrics(predictions, truths, thresholds=(0.5,), confidence=0.35):
    report = {}
    for category, name in enumerate(GESTURES):
        expected = [np.array([b[1:] for b in boxes if b[0] == category]).reshape(-1, 4)
                    for boxes in truths]
        total = sum(map(len, expected))
        if total == 0:
            raise ValueError(f"No ground truth for {name}")
        proposals = sorted(((float(row[1]), idx, row[2:]) for idx, rows in enumerate(predictions)
                            for row in rows if row[0] == category), key=lambda row: -row[0])
        matched = [np.zeros((len(thresholds), len(boxes)), dtype=bool) for boxes in expected]
        hits = np.zeros((len(thresholds), len(proposals)), dtype=bool)
        for col, (_, idx, box) in enumerate(proposals):
            if not len(expected[idx]):
                continue
            overlaps = iou_many(box, expected[idx])
            for row, threshold in enumerate(thresholds):
                eligible = np.where(matched[idx][row], -1, overlaps)
                best = eligible.argmax()
                if eligible[best] >= threshold:
                    matched[idx][row, best] = True
                    hits[row, col] = True
        ap = [average_precision(row, total) for row in hits]
        active = sum(score >= confidence for score, _, _ in proposals)
        true_positive = int(hits[0, :active].sum())
        report[name] = {"ap50": ap[0], "map": float(np.mean(ap)), "gt": total,
                        "precision": true_positive / max(active, 1), "recall": true_positive / total}
    return {"map50": float(np.mean([row["ap50"] for row in report.values()])),
            "map": float(np.mean([row["map"] for row in report.values()])), "classes": report}
