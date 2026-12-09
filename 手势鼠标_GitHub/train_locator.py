"""Train a hand localization model from all gesture categories in the public archive."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import PurePosixPath
import random
import time
import zipfile

from settings import DATA, RESULTS, ROOT, SEED, SIZE
from classifier import CLASS_NAMES
from crop_data import records
from detector import GRID
from hand_locator import LOCATOR_PATH, HandLocator, load_locator
from metrics import average_precision, iou_many
from prepare import ARCHIVE, DISK_LIMIT, letterbox

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import generalized_box_iou_loss


COMMANDS = ("palm", "like", "peace", "fist", "ok", "rock")
CHECKPOINT = RESULTS / "main" / "best.pt"
RUN = LOCATOR_PATH.parent


def pick_rows(zipped):
    base = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["samples"]
    test_users = {row["user_id"] for row in base if row["split"] == "test"}
    base_val_users = {row["user_id"] for row in base if row["split"] == "val"}
    rows = defaultdict(list)
    for name, user, split, labels in records(zipped):
        if user in test_users or (split == "train" and user in base_val_users):
            raise ValueError("Subject split conflicts with the original hand gesture detector")
        pose = PurePosixPath(name).parent.name.removeprefix("train_val_")
        if pose in CLASS_NAMES and any(CLASS_NAMES[index] == pose for index, _ in labels):
            rows[split, pose].append((name, user, pose, labels))
    rng = random.Random(SEED)
    chosen = {"train": [], "val": []}
    for (split, pose), candidates in sorted(rows.items()):
        limit = (500 if pose in COMMANDS else 420) if split == "train" else 80
        chosen[split].extend(rng.sample(candidates, min(limit, len(candidates))))
    training_users = {row[1] for row in chosen["train"]}
    validation_users = {row[1] for row in chosen["val"]}
    assert not training_users & validation_users
    assert not test_users & (training_users | validation_users)
    assert all(any(row[2] == pose for row in chosen["val"]) for pose in COMMANDS)
    return chosen, len(test_users)


def to_targets(boxes, mirrored=False):
    targets = np.zeros((GRID, GRID, 5), dtype=np.float32)
    for _, x1, y1, x2, y2 in sorted(boxes, key=lambda b: (b[3] - b[1]) * (b[4] - b[2])):
        if mirrored:
            x1, x2 = 1 - x2, 1 - x1
        row = min(int((y1 + y2) / 2 * GRID), GRID - 1)
        col = min(int((x1 + x2) / 2 * GRID), GRID - 1)
        targets[row, col] = [1, x1, y1, x2, y2]
    return targets


def decode(zipped, rows, prepare_targets=False):
    pixels = np.empty((len(rows), SIZE, SIZE, 3), dtype=np.uint8)
    grids = np.empty((len(rows), 2, GRID, GRID, 5), dtype=np.float32) if prepare_targets else None
    annotations = []
    for i, (name, _, pose, labels) in enumerate(rows):
        image = cv2.imdecode(np.frombuffer(zipped.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable public archive image: {name}")
        fitted, (left, top, width, height) = letterbox(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        pixels[i] = fitted
        boxes = []
        for label, xyxy in labels:
            x1, y1, x2, y2 = np.clip(xyxy, 0, 1)
            if x2 > x1 and y2 > y1:
                boxes.append((label, (left + x1 * width) / SIZE, (top + y1 * height) / SIZE,
                              (left + x2 * width) / SIZE, (top + y2 * height) / SIZE))
        if grids is not None:
            grids[i, 0] = to_targets(boxes)
            grids[i, 1] = to_targets(boxes, mirrored=True)
        annotations.append((pose, np.asarray(boxes, dtype=np.float32).reshape(-1, 5)))
        if (i + 1) % 3000 == 0:
            print(f"Decoded {i + 1:,} frames in RAM", flush=True)
    return pixels, grids, annotations


def localization_loss(model, raw, target):
    raw = raw.float()
    present = target[..., 0]
    positives = present.bool()
    logits = raw[..., 0]
    probability = logits.sigmoid()
    focus = (present - probability).square()
    weight = torch.where(positives, 1.0, 0.5)
    normalizer = positives.sum().clamp_min(1)
    objectness = (F.binary_cross_entropy_with_logits(logits, present, reduction="none") * focus * weight).sum()
    box_loss = generalized_box_iou_loss(model.boxes(raw[..., 1:])[positives], target[..., 1:][positives],
                                        reduction="sum")
    return (objectness + 4 * box_loss) / normalizer


def localization_metrics(predictions, truth):
    all_count = sum(len(boxes) for _, boxes in truth)
    proposals = sorted(((row[1], idx, row[2:]) for idx, rows in enumerate(predictions) for row in rows),
                       key=lambda item: -item[0])
    overlaps = [iou_many(box, truth[idx][1][:, 1:]) for _, idx, box in proposals]
    thresholds = (0.50, 0.75)
    scores = {}
    for threshold in thresholds:
        matched = [np.zeros(len(boxes), dtype=bool) for _, boxes in truth]
        hits = np.zeros(len(proposals), dtype=bool)
        for j, ((_, idx, _), ious) in enumerate(zip(proposals, overlaps)):
            if not len(ious):
                continue
            available = np.where(matched[idx], -1, ious)
            found = int(available.argmax())
            if available[found] >= threshold:
                matched[idx][found] = True
                hits[j] = True
        scores[f"ap{int(threshold * 100)}"] = average_precision(hits, all_count)

    covered = defaultdict(Counter)
    for rows, (pose, boxes) in zip(predictions, truth):
        target = boxes[boxes[:, 0] == CLASS_NAMES.index(pose), 1:]
        if not len(target):
            continue
        stats = covered[pose]
        stats["frames"] += 1
        for rank, proposal in enumerate(rows[:3]):
            if proposal[1] >= 0.20 and iou_many(proposal[2:], target).max() >= 0.5:
                stats["top1_iou50"] += rank == 0
                stats["top3_iou50"] += 1
                break
    scores["coverage_at_0_20"] = {name: dict(counts) for name, counts in covered.items()}
    scores["six_command_top3"] = float(np.mean([covered[k]["top3_iou50"] / covered[k]["frames"] for k in COMMANDS]))
    scores["selection_score"] = 0.30 * scores["ap50"] + 0.35 * scores["ap75"] + 0.35 * scores["six_command_top3"]
    return scores


@torch.inference_mode()
def proposals(model, validation, batch, device):
    model.eval()
    output = []
    for images in validation.split(batch, dim=0):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            raw = model(images)
        output.extend(model.detections(raw, confidence=0.025))
    return output


def evaluate(model, validation, truth, batch, device):
    return localization_metrics(proposals(model, validation, batch, device), truth)


def position_strata(row):
    """Image geometry proxies, independent of whether a face sits behind the hand."""
    _, _, pose, annotations = row
    primary = [box for label, box in annotations if CLASS_NAMES[label] == pose]
    x1, y1, x2, y2 = max(primary, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    upper_center = 0.30 <= cx <= 0.70 and 0.12 <= cy <= 0.60
    fully_inside = min(x1, y1, 1 - x2, 1 - y2) >= 0.005
    large = min(x2 - x1, y2 - y1) >= 0.12
    groups = ["all", "upper_center" if upper_center else "other_position"]
    if large and fully_inside:
        groups.append("large_box_inside")
        if upper_center:
            groups.append("large_box_inside_upper_center")
    return groups


def position_recall(predictions, rows, truth):
    rates = defaultdict(Counter)
    for predicted, row, (pose, annotations) in zip(predictions, rows, truth):
        target = annotations[annotations[:, 0] == CLASS_NAMES.index(pose), 1:]
        if not len(target):
            continue
        matches = [p[1] >= 0.20 and iou_many(p[2:], target).max() >= 0.50 for p in predicted[:3]]
        for group in position_strata(row):
            rates[group]["frames"] += 1
            rates[group]["top1"] += bool(matches and matches[0])
            rates[group]["top3"] += any(matches)
    return {key: dict(value) for key, value in rates.items()}


def position_diagnostics(batch, device, metadata_only=False):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(ARCHIVE) as zipped:
        rows, _ = pick_rows(zipped)
        report = {f"{split}_group_counts": dict(Counter(group for row in values for group in position_strata(row)))
                  for split, values in rows.items()}
        if not metadata_only:
            validation, _, truth = decode(zipped, rows["val"])
    if not metadata_only:
        validation = torch.from_numpy(validation).to(device)
        initial = HandLocator(initialize_from=CHECKPOINT).to(device=device, memory_format=torch.channels_last)
        final = load_locator(LOCATOR_PATH, device)
        report["initial"] = position_recall(proposals(initial, validation, batch, device), rows["val"], truth)
        report["trained"] = position_recall(proposals(final, validation, batch, device), rows["val"], truth)
    RUN.mkdir(exist_ok=True, parents=True)
    (RUN / "position_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def train(epochs, batch, device):
    current = sum(path.stat().st_size for path in ROOT.rglob("*") if path.is_file())
    if current + 12_000_000 >= DISK_LIMIT:
        raise RuntimeError("Insufficient disk space for the locator checkpoint and temporary output")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(ARCHIVE) as zipped:
        rows, held_out_count = pick_rows(zipped)
        training, targets, training_truth = decode(zipped, rows["train"], prepare_targets=True)
        validation, _, validation_truth = decode(zipped, rows["val"])
    data = {}
    for split, ground_truth in (("train", training_truth), ("val", validation_truth)):
        data[split] = {
            "subjects": len({row[1] for row in rows[split]}),
            "images": len(rows[split]),
            "boxes": sum(len(boxes) for _, boxes in ground_truth),
            "no_gesture_boxes": sum(int((boxes[:, 0] == CLASS_NAMES.index("no_gesture")).sum()) for _, boxes in ground_truth),
            "source_poses": dict(sorted(Counter(row[2] for row in rows[split]).items())),
        }
    data["excluded_original_test_subjects"] = held_out_count
    data["input_size"] = SIZE
    training = torch.from_numpy(training).to(device)
    targets = torch.from_numpy(targets).to(device)
    validation = torch.from_numpy(validation).to(device)
    model = HandLocator(initialize_from=CHECKPOINT).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([{"params": model.shallow.parameters(), "lr": 0.00035},
                                   {"params": model.deep.parameters(), "lr": 0.00055},
                                   {"params": model.project.parameters(), "lr": 0.0012},
                                   {"params": model.head.parameters(), "lr": 0.0015}], weight_decay=0.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    RUN.mkdir(exist_ok=True, parents=True)
    (RUN / "data_summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2), flush=True)
    initial = evaluate(model, validation, validation_truth, batch, device)
    (RUN / "initial_metrics.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
    print(f"Initialized: AP50={initial['ap50']:.4f}, six-command top3={initial['six_command_top3']:.4f}", flush=True)
    best = -1.0
    with (RUN / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        history = csv.writer(stream)
        history.writerow(("epoch", "loss", "ap50", "ap75", "six_command_top3", "seconds"))
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            model.train()
            total = torch.zeros((), device=device)
            ids = torch.randperm(len(training), device=device)
            for idx in ids.split(batch):
                mirror = torch.rand(len(idx), device=device) < 0.5
                images = training[idx]
                images = torch.where(mirror[:, None, None, None], images.flip(2), images)
                exposures = 0.69 + 0.62 * torch.rand((len(idx), 1, 1, 1), device=device)
                casts = 0.9 + 0.2 * torch.rand((len(idx), 1, 1, 3), device=device)
                images = (images * exposures * casts).clamp_(0, 255)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    raw = model(images)
                loss = localization_loss(model, raw, targets[idx, mirror.long()])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.detach() * len(idx)
            schedule.step()
            metrics = evaluate(model, validation, validation_truth, batch, device)
            if metrics["selection_score"] > best:
                best = metrics["selection_score"]
                metrics["epoch"] = epoch
                partial = RUN / "best.partial.pt"
                torch.save({"model": model.state_dict(), "epoch": epoch}, partial)
                partial.replace(LOCATOR_PATH)
                (RUN / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            result = (epoch, float(total / len(training)), metrics["ap50"], metrics["ap75"],
                      metrics["six_command_top3"], round(time.perf_counter() - started, 2))
            history.writerow(result)
            stream.flush()
            print("epoch=%d loss=%.4f AP50=%.4f AP75=%.4f six-command top3=%.4f seconds=%.2f" % result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch", type=int, default=56)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--position-diagnostics", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2:
        parser.error("epochs must be positive and batch size must be at least 2")
    device = torch.device(args.device)
    if args.position_diagnostics or args.metadata_only:
        position_diagnostics(args.batch, device, args.metadata_only)
    else:
        train(args.epochs, args.batch, device)


if __name__ == "__main__":
    main()
