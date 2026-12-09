"""Train, select on validation, and evaluate once on the held-out people."""
import argparse
import csv
import json
from pathlib import Path
import random
import time

from settings import DATA, RESULTS, SEED

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from detector import GRID, GestureDetector, detector_loss, load_detector
from metrics import detection_metrics


class GestureDataset(Dataset):
    def __init__(self, split, augment=False, supplement=None):
        self.pixels = np.load(DATA / "images.npy", mmap_mode="r")
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        self.indices = [i for i, row in enumerate(manifest["samples"]) if row["split"] == split]
        self.samples = [manifest["samples"][i] for i in self.indices]
        self.extra_pixels = None
        if supplement is not None:
            if split != "train":
                raise ValueError("The supplement can only be used for training")
            with np.load(supplement, allow_pickle=False) as extra:
                self.extra_pixels = extra["pixels"]
                extra_rows = json.loads(extra["manifest"].tobytes())
            reserved_users = {row["user_id"] for row in manifest["samples"] if row["split"] != "train"}
            if len(self.extra_pixels) != len(extra_rows) or any(row["user_id"] in reserved_users for row in extra_rows):
                raise ValueError("Invalid supplement length or overlap with evaluation subjects")
            self.samples.extend(extra_rows)
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image = (self.pixels[self.indices[index]] if index < len(self.indices)
                 else self.extra_pixels[index - len(self.indices)])
        boxes = self.samples[index]["boxes"]
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1]
            boxes = [[c, 1 - x2, y1, 1 - x1, y2] for c, x1, y1, x2, y2 in boxes]
        target = torch.zeros((GRID, GRID, 6), dtype=torch.float32)
        if self.augment:
            # In the rare case of two centers in one cell, prefer the larger box.
            for cls, x1, y1, x2, y2 in sorted(boxes, key=lambda b: (b[3]-b[1]) * (b[4]-b[2])):
                gx = min(int((x1 + x2) * GRID / 2), GRID - 1)
                gy = min(int((y1 + y2) * GRID / 2), GRID - 1)
                target[gy, gx] = torch.tensor([1, x1, y1, x2, y2, cls])
        return torch.from_numpy(image.copy()), target, boxes


def collate(rows):
    images, targets, boxes = zip(*rows)
    return torch.stack(images), torch.stack(targets), boxes


def batches(data, batch, device, shuffle=False, sampler=None):
    return DataLoader(data, batch_size=batch, shuffle=shuffle, sampler=sampler, collate_fn=collate,
                      pin_memory=device.type == "cuda", num_workers=0)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions, truths = [], []
    for images, _, boxes in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            raw = model(images.to(device, non_blocking=True))
        predictions.extend(model.detections(raw))
        truths.extend(boxes)
    return predictions, truths


def evaluate(model, loader, device):
    predictions, truths = predict(model, loader, device)
    return detection_metrics(predictions, truths, (0.50, 0.75), confidence=0.25)


def save_checkpoint(target, model, epoch, metrics, optimizer=None):
    payload = {"model": model.state_dict(), "epoch": epoch, "metrics": metrics}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    staging = target.with_suffix(".partial")
    torch.save(payload, staging)
    staging.replace(target)


def train(args, device, out):
    training_data = GestureDataset("train", augment=True, supplement=args.supplement)
    sampler = (RandomSampler(training_data, num_samples=len(training_data.indices))
               if args.supplement else None)
    training = batches(training_data, args.batch, device, shuffle=sampler is None, sampler=sampler)
    validation = batches(GestureDataset("val"), args.batch, device)
    last = out / "last.pt"
    if last.exists() and not args.resume:
        raise ValueError("This run exists. Use --resume or give it a different --run name.")
    model = GestureDetector(pretrained=not args.resume).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": list(model.shallow.parameters()) + list(model.deep.parameters()), "lr": 0.001},
        {"params": list(model.project.parameters()) + list(model.head.parameters()), "lr": 0.0025},
    ], weight_decay=0.0003)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history_path = out / "history.csv"
    start, best = 1, -1.0
    if args.resume:
        checkpoint = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if (out / "best.pt").exists():
            best_record = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            best = best_record["metrics"]["map"]
        start = checkpoint["epoch"] + 1
    print(f"{len(training.dataset)} train / {len(validation.dataset)} val | {device} | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    with history_path.open("a" if args.resume else "w", newline="", encoding="utf-8") as stream:
        fields = ("epoch", "loss", "val_ap50", "val_ap50_75_mean", "seconds")
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        for epoch in range(start, args.epochs + 1):
            began = time.perf_counter()
            # Later epochs fine-tune at a lower learning rate.
            factor = 1.0 if epoch <= 10 else 0.4 if epoch <= 17 else 0.2
            optimizer.param_groups[0]["lr"] = 0.001 * factor
            optimizer.param_groups[1]["lr"] = 0.0025 * factor
            model.train()
            total_loss = 0.0
            for images, targets, _ in training:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                exposures = torch.rand((images.shape[0], 1, 1, 1), device=device) * 0.36 + 0.82
                images = (images * exposures).clamp_(0, 255)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    raw = model(images)
                loss = detector_loss(model, raw, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach()
            result = evaluate(model, validation, device)
            if result["map"] > best:
                best = result["map"]
                save_checkpoint(out / "best.pt", model, epoch, result)
            if epoch == 4:
                save_checkpoint(out / "epoch4.pt", model, epoch, result)
            save_checkpoint(last, model, epoch, result, optimizer)
            record = dict(epoch=epoch, loss=round(float(total_loss) / len(training), 5),
                          val_ap50=round(result["map50"], 5), val_ap50_75_mean=round(result["map"], 5),
                          seconds=round(time.perf_counter() - began, 2))
            writer.writerow(record)
            stream.flush()
            print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--run", default="main")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--supplement", type=Path)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("--run must be an identifier")
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(4)
    out = RESULTS / args.run
    out.mkdir(parents=True, exist_ok=True)
    if not args.evaluate:
        train(args, device, out)
        return
    test = batches(GestureDataset("test"), args.batch, device)
    val = batches(GestureDataset("val"), args.batch, device)
    results = {}
    for stem in ("best", "epoch4"):
        weight = out / f"{stem}.pt"
        if weight.exists():
            model = load_detector(weight, device)
            if stem == "best":
                predictions, truths = predict(model, val, device)
                operating_points = []
                for threshold in (0.12, 0.18, 0.25, 0.32, 0.40, 0.48, 0.55, 0.62):
                    metrics = detection_metrics(predictions, truths, confidence=threshold)["classes"]
                    p = float(np.mean([r["precision"] for r in metrics.values()]))
                    r = float(np.mean([r["recall"] for r in metrics.values()]))
                    operating_points.append(dict(confidence=threshold, val_precision=p, val_recall=r,
                                                 val_f1=2 * p * r / max(p + r, 1e-9)))
                config = max(operating_points, key=lambda row: row["val_f1"])
                (out / "deployment.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            test_predictions, test_truths = predict(model, test, device)
            levels = tuple(np.linspace(0.5, 0.95, 10))
            results[stem] = detection_metrics(test_predictions, test_truths, levels, confidence=0.25)
            results[stem]["epoch"] = torch.load(weight, map_location="cpu", weights_only=True)["epoch"]
            if stem == "best":
                results[stem]["deployment"] = config
                results[stem]["validation_threshold_sweep"] = operating_points
                results[stem]["test_at_deployment"] = detection_metrics(test_predictions, test_truths,
                                                                          confidence=config["confidence"])["classes"]
    if "best" not in results:
        raise FileNotFoundError(out / "best.pt")
    results["parameters"] = sum(p.numel() for p in model.parameters())
    results["device"] = str(device)
    results["torch"] = torch.__version__
    (out / "test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
