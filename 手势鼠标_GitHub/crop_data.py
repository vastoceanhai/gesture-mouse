"""Prepare compact, subject-disjoint hand crops and train the gesture verifier."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import PurePosixPath
import random
import time
import zipfile

from settings import DATA, GESTURES, RESULTS, ROOT, SEED
from classifier import CLASS_NAMES, CROP_SIZE, GestureClassifier, crop_rgb

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from prepare import ARCHIVE, split_for


CACHE = DATA / "crops_96.npz"
RUN = RESULTS / "crop_classifier"
MAX_CACHE = 113_000_000
DISK_LIMIT = 3_000_000_000


def records(zipped):
    images = {}
    for item in zipped.namelist():
        path = PurePosixPath(item)
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            images[path.stem] = item
    members = [name for name in zipped.namelist()
               if PurePosixPath(name).suffix == ".json" and "ann_train_val" in PurePosixPath(name).parts]
    for member in sorted(members):
        annotations = json.loads(zipped.read(member))
        for image_id in sorted(annotations.keys() & images.keys()):
            annotation = annotations[image_id]
            user = annotation.get("user_id")
            if not user:
                continue
            split = split_for(user)
            if split == "test":
                continue
            boxes = []
            for label, box in zip(annotation["labels"], annotation["bboxes"]):
                if label not in CLASS_NAMES or not np.isfinite(box).all():
                    continue
                x, y, w, h = box
                if w >= 0.02 and h >= 0.02:
                    boxes.append((CLASS_NAMES.index(label), (x, y, x + w, y + h)))
            if boxes:
                yield images[image_id], user, split, boxes


def prepare_crops():
    if CACHE.is_file():
        print(f"Using {CACHE} ({CACHE.stat().st_size:,} bytes)", flush=True)
        return
    occupied = sum(path.stat().st_size for path in ROOT.rglob("*") if path.is_file())
    if occupied + MAX_CACHE + 22_000_000 >= DISK_LIMIT:
        raise RuntimeError("Insufficient project space below the 3 GB cap")
    base_manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["samples"]
    excluded = {row["user_id"] for row in base_manifest if row["split"] == "test"}
    validation = {row["user_id"] for row in base_manifest if row["split"] == "val"}
    rng = random.Random(SEED)
    jpeg_data = bytearray()
    offsets, labels, splits = [0], [], []
    hashes = set()
    users_by_split = {"train": set(), "val": set()}
    counters = {"train": Counter(), "val": Counter()}
    with zipfile.ZipFile(ARCHIVE) as zipped:
        rows = list(records(zipped))
        rng.shuffle(rows)
        for filename, user, split, boxes in rows:
            if user in excluded or (split == "train" and user in validation):
                raise ValueError("Split hash conflicts with the original detector manifest")
            image = cv2.imdecode(np.frombuffer(zipped.read(filename), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            for label, coords in boxes:
                name = CLASS_NAMES[label]
                if name == "no_gesture" and counters[split][name] >= (2200 if split == "train" else 440):
                    continue
                x1, y1, x2, y2 = coords
                box = x1 * width, y1 * height, x2 * width, y2 * height
                hand = crop_rgb(image, box)
                digest = hashlib.sha256(hand).digest()
                if digest in hashes:
                    continue
                success, jpeg = cv2.imencode(".jpg", hand, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not success:
                    continue
                if len(jpeg_data) + jpeg.nbytes + 1_000_000 >= MAX_CACHE:
                    raise RuntimeError("Crop cache exceeded the storage allocation")
                hashes.add(digest)
                jpeg_data.extend(jpeg.tobytes())
                offsets.append(len(jpeg_data))
                labels.append(label)
                splits.append(split == "val")
                counters[split][name] += 1
                users_by_split[split].add(user)
            if len(labels) // 5000 > (len(labels) - len(boxes)) // 5000:
                print(f"Prepared {len(labels):,} hand crops", flush=True)
    assert not users_by_split["train"] & users_by_split["val"]
    assert not excluded & set.union(*users_by_split.values())
    if not all(set(counts) == set(CLASS_NAMES) for counts in counters.values()):
        raise RuntimeError("At least one gesture is missing from a classifier split")
    payload = {split: {"subjects": len(users_by_split[split]), "crops": sum(counts.values()),
                       "classes": dict(sorted(counts.items()))} for split, counts in counters.items()}
    payload["excluded_detector_test_subjects"] = len(excluded)
    payload["crop_size"] = CROP_SIZE
    pending = DATA / "crops_96.partial.npz"
    np.savez(pending, jpeg=np.frombuffer(jpeg_data, dtype=np.uint8), offsets=np.array(offsets, dtype=np.int32),
             labels=np.array(labels, dtype=np.uint8), is_val=np.array(splits, dtype=bool),
             summary=np.frombuffer(json.dumps(payload).encode("utf-8"), dtype=np.uint8))
    pending.replace(CACHE)
    print(json.dumps(payload, indent=2), flush=True)


def load_crops(device):
    with np.load(CACHE, allow_pickle=False) as archive:
        labels = archive["labels"]
        offset = archive["offsets"]
        jpeg = archive["jpeg"]
        is_val = archive["is_val"]
        summary = json.loads(archive["summary"].tobytes())
    pixels = np.empty((len(labels), CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    for i in range(len(labels)):
        image = cv2.imdecode(jpeg[offset[i]:offset[i + 1]], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Invalid JPEG at crop {i}")
        pixels[i] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return (torch.from_numpy(pixels).to(device), torch.from_numpy(labels).to(device=device, dtype=torch.long),
            torch.from_numpy(is_val).to(device), summary)


def augment(pixels):
    """Simulate hand box drift, mirror direction, camera exposure and color cast."""
    batch = len(pixels)
    device = pixels.device
    scale = torch.rand(batch, device=device) * 0.31 + 0.83
    angle = (torch.rand(batch, device=device) - 0.5) * 0.42
    mirror = torch.where(torch.rand(batch, device=device) < 0.5, -1.0, 1.0)
    tx, ty = (torch.rand((2, batch), device=device) - 0.5) * 0.30
    cos, sin = angle.cos() * scale, angle.sin() * scale
    transform = torch.stack((mirror * cos, -sin, tx, mirror * sin, cos, ty), dim=1).view(-1, 2, 3)
    image = pixels.permute(0, 3, 1, 2).float()
    grid = F.affine_grid(transform, image.shape, align_corners=False)
    image = F.grid_sample(image - 114, grid, align_corners=False) + 114
    exposure = 0.71 + 0.59 * torch.rand((batch, 1, 1, 1), device=device)
    channels = 0.86 + 0.28 * torch.rand((batch, 3, 1, 1), device=device)
    shift = (torch.rand((batch, 1, 1, 1), device=device) - 0.5) * 36
    return (image * exposure * channels + shift).clamp_(0, 255).permute(0, 2, 3, 1)


@torch.inference_mode()
def evaluate(model, pixels, labels, ids, batch, device):
    model.eval()
    predictions = []
    for index in ids.split(batch):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(pixels[index])
        predictions.append(logits.float().argmax(dim=1))
    pred = torch.cat(predictions)
    true = labels[ids]
    commands = torch.tensor([CLASS_NAMES.index(name) for name in GESTURES], device=device)
    command_true = torch.isin(true, commands)
    command_pred = torch.isin(pred, commands)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        mask = true == i
        per_class[name] = float((pred[mask] == true[mask]).float().mean())
    return {"accuracy": float((pred == true).float().mean()),
            "command_accuracy": float((pred[command_true] == true[command_true]).float().mean()),
            "negative_false_command_rate": float(command_pred[~command_true].float().mean()),
            "class_accuracy": per_class}


def train(epochs, batch, device):
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    prepare_crops()
    pixels, labels, is_val, summary = load_crops(device)
    train_ids = torch.where(~is_val)[0]
    validation_ids = torch.where(is_val)[0]
    model = GestureClassifier(pretrained=True).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 0.0011},
                                   {"params": model.classifier.parameters(), "lr": 0.003}],
                                  weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    RUN.mkdir(exist_ok=True, parents=True)
    (RUN / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    best_score = -1.0
    with (RUN / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "loss", "val_accuracy", "command_accuracy", "negative_false_command_rate", "seconds"))
        for epoch in range(1, epochs + 1):
            began = time.perf_counter()
            model.train()
            loss_total = torch.zeros((), device=device)
            shuffled = train_ids[torch.randperm(len(train_ids), device=device)]
            for ids in shuffled.split(batch):
                images = augment(pixels[ids])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    logits = model(images)
                    loss = F.cross_entropy(logits, labels[ids], label_smoothing=0.035)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_total += loss.detach() * len(ids)
            schedule.step()
            metrics = evaluate(model, pixels, labels, validation_ids, batch, device)
            score = (0.3 * metrics["accuracy"] + 0.4 * metrics["command_accuracy"]
                     + 0.3 * (1 - metrics["negative_false_command_rate"]))
            if score > best_score:
                best_score = score
                metrics["epoch"] = epoch
                metrics["selection_score"] = score
                pending = RUN / "best.partial.pt"
                torch.save({"model": model.state_dict(), "epoch": epoch, "classes": CLASS_NAMES}, pending)
                pending.replace(RUN / "best.pt")
                (RUN / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            values = (epoch, float(loss_total / len(train_ids)), metrics["accuracy"],
                      metrics["command_accuracy"], metrics["negative_false_command_rate"],
                      round(time.perf_counter() - began, 2))
            writer.writerow(values)
            stream.flush()
            print("epoch=%d loss=%.4f accuracy=%.4f command_accuracy=%.4f false_command=%.4f seconds=%.2f"
                  % values, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2:
        parser.error("epochs must be positive and batch at least 2")
    if args.prepare_only:
        prepare_crops()
    else:
        train(args.epochs, args.batch, torch.device(args.device))


if __name__ == "__main__":
    main()
