"""Fit a hand-presence gate to frozen features on public train/validation crops."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import time
import zipfile

from settings import SEED, SIZE
from classifier import CLASS_NAMES, VERIFIER_PATH, crop_rgb, load_classifier
from crop_data import CACHE, augment
from hand_locator import LOCATOR_PATH, load_locator
from hand_presence import PRESENCE_PATH, HandPresence
from metrics import iou_many
from prepare import ARCHIVE, letterbox
from train_locator import COMMANDS, pick_rows, position_strata

import cv2
import numpy as np
import torch
from torch.nn import functional as F


RUN = PRESENCE_PATH.parent
FEATURE_BATCH = 128


def sample_annotated_hands():
    """Read only sampled JPEGs from the already subject-disjoint crop archive."""
    rng = np.random.default_rng(SEED)
    selected = {"train": ([], []), "val": ([], [])}
    with np.load(CACHE, allow_pickle=False) as archive:
        labels, offsets, raw = archive["labels"], archive["offsets"], archive["jpeg"]
        is_val = archive["is_val"]
        for split, (images, classes) in selected.items():
            for label, name in enumerate(CLASS_NAMES):
                mask = (labels == label) & (is_val == (split == "val"))
                choice = np.flatnonzero(mask)
                if split == "train":
                    size = 425 if name in COMMANDS else 280
                else:
                    size = 175 if name in COMMANDS else 90
                for i in rng.choice(choice, size=min(size, len(choice)), replace=False):
                    image = cv2.imdecode(raw[offsets[i]:offsets[i + 1]], cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Invalid hand crop {i}")
                    images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    classes.append(name)
    return selected


@torch.inference_mode()
def features(model, images, device, jitter=False):
    all_features = []
    for start in range(0, len(images), FEATURE_BATCH):
        pixels = torch.from_numpy(np.stack(images[start:start + FEATURE_BATCH])).to(device)
        if jitter:
            pixels = augment(pixels)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            all_features.append(model.embedding(pixels).float().cpu())
    return torch.cat(all_features)


@torch.inference_mode()
def locate(model, images, device):
    """Use the deployment candidate floor and at most four classless proposals."""
    output = []
    for start in range(0, len(images), 48):
        frames = images[start:start + 48]
        canvas, geometry = zip(*(letterbox(frame) for frame in frames))
        pixels = torch.from_numpy(np.stack(canvas)).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(pixels)
        candidates = model.detections(logits, confidence=0.08)
        for image, (left, top, w, h), rows in zip(frames, geometry, candidates):
            height, width = image.shape[:2]
            xyxy = np.clip((rows[:, 2:] * SIZE - [left, top, left, top]) / [w, h, w, h], 0, 1)
            sizes = (xyxy[:, 2:] - xyxy[:, :2]) * [width, height]
            output.append(xyxy[(sizes.min(axis=1) >= 5)][:4].astype(np.float32))
    return output


def crop_normalized(image, boxes):
    height, width = image.shape[:2]
    pixel_boxes = np.asarray(boxes, dtype=np.float32) * [width, height, width, height]
    return [crop_rgb(image, xyxy) for xyxy in pixel_boxes]


def positive_proposals(locator, device):
    frames, meta = [], []
    rng = random.Random(SEED)
    with zipfile.ZipFile(ARCHIVE) as zipped:
        rows, _ = pick_rows(zipped)
        for pose in COMMANDS:
            suitable = [row for row in rows["val"] if row[2] == pose]
            rng.shuffle(suitable)
            central = [r for r in suitable if "large_box_inside_upper_center" in position_strata(r)][:36]
            central_files = {r[0] for r in central}
            other = [r for r in suitable if r[0] not in central_files][:38]
            for name, _, _, annotations in central + other:
                encoded = np.frombuffer(zipped.read(name), dtype=np.uint8)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Invalid image {name}")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                expected = np.asarray([box for label, box in annotations if CLASS_NAMES[label] == pose])
                meta.append((pose, name in central_files, np.clip(expected, 0, 1)))
    crops, names, central = [], [], []
    for image, candidates, (pose, is_central, expected) in zip(frames, locate(locator, frames, device), meta):
        for box in candidates:
            if iou_many(box, expected).max() >= 0.45:
                crops.extend(crop_normalized(image, [box]))
                names.append(pose)
                central.append(is_central)
                break
    return crops, names, central


def negatives(split, locator, device):
    from face_negative_samples import load_negative_samples

    face_count, scene_count = (224, 96) if split == "train" else (48, 48)
    rows = list(load_negative_samples(split, faces=face_count, scenes=scene_count))
    frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame, _ in rows]
    kinds = [str(kind) for _, kind in rows]
    candidate_lists = locate(locator, frames, device)
    crops, crop_groups, crop_kind, from_proposal = [], [], [], []
    for group, (image, detected, kind) in enumerate(zip(frames, candidate_lists, kinds)):
        whole_crop = crop_normalized(image, [[0.04, 0.04, 0.96, 0.96]])
        selected = crop_normalized(image, detected)
        for is_proposal, pixels in [(True, crop) for crop in selected] + [(False, whole_crop[0])]:
            crops.append(pixels)
            crop_groups.append(group)
            crop_kind.append(kind)
            from_proposal.append(is_proposal)
    summary = {"source_frames": dict(Counter(kinds)),
               "locators_with_candidates": sum(bool(len(rows)) for rows in candidate_lists),
               "locator_crops": sum(from_proposal), "total_crops": len(crops)}
    return crops, np.array(crop_groups), np.array(crop_kind), np.array(from_proposal), summary


def probability(model, embedded):
    model.eval()
    with torch.inference_mode():
        return model(embedded).sigmoid().cpu().numpy()


def validation_metrics(pos, neg, pos_class, pos_proposal, pos_central, neg_groups, neg_kind, neg_proposal):
    """Favor rejection while preserving nearly all annotated and detected real hands."""
    choices = []
    command_indices = [pos_class == label for label in COMMANDS]
    for threshold in np.linspace(0.025, 0.995, 98):
        accepted_pos, accepted_neg = pos >= threshold, neg >= threshold
        command_recall = {label: float(accepted_pos[mask].mean()) for label, mask in zip(COMMANDS, command_indices)}
        total_recall = float(accepted_pos.mean())
        prop_recall = float(accepted_pos[pos_proposal].mean())
        central_recall = float(accepted_pos[pos_central].mean())
        negative_frames = {
            kind: len(set(neg_groups[(neg_kind == kind) & neg_proposal & accepted_neg]))
            for kind in sorted(set(neg_kind))
        }
        negative_proposals = int((accepted_neg & neg_proposal).sum())
        minimum_command = min(command_recall.values())
        target = (total_recall >= 0.99 and prop_recall >= 0.985
                  and central_recall >= 0.99 and minimum_command >= 0.985)
        choices.append({
            "threshold": round(float(threshold), 5), "constraint_met": target,
            "annotated_and_proposal_hand_recall": total_recall,
            "locator_hand_crop_recall": prop_recall, "upper_center_larger_hand_crop_recall": central_recall,
            "per_command_hand_recall": command_recall, "false_proposal_frames": sum(negative_frames.values()),
            "false_proposal_frames_by_source": negative_frames,
            "accepted_negative_proposals": negative_proposals, "accepted_negative_crops": int(accepted_neg.sum()),
        })
    return min(choices, key=selection_key)


def selection_key(row):
    recall = row["annotated_and_proposal_hand_recall"]
    prop_recall = row["locator_hand_crop_recall"]
    central = row["upper_center_larger_hand_crop_recall"]
    command = min(row["per_command_hand_recall"].values())
    shortfall = (max(0.99 - recall, 0) + max(0.985 - prop_recall, 0)
                 + max(0.99 - central, 0) + max(0.985 - command, 0))
    return (not row["constraint_met"], shortfall, row["false_proposal_frames"],
            row["accepted_negative_proposals"], row["accepted_negative_crops"],
            -(recall + prop_recall + central + command), -row["threshold"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=56)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    model = load_classifier(VERIFIER_PATH, device)
    locator = load_locator(LOCATOR_PATH, device)
    split = sample_annotated_hands()
    train_crops, _ = split["train"]
    train_pos = torch.cat((features(model, train_crops, device), features(model, train_crops, device, jitter=True)))
    print(f"Embedded {len(train_pos):,} training hand crops (original + jittered)", flush=True)
    val_crops, names = split["val"]
    proposals, other_names, central = positive_proposals(locator, device)
    val_positive = features(model, val_crops + proposals, device).to(device)
    positive_names = np.array(names + other_names)
    positive_proposals_mask = np.array([False] * len(val_crops) + [True] * len(proposals))
    positive_central_mask = np.array([False] * len(val_crops) + central)
    crops, _, _, _, negative_train_summary = negatives("train", locator, device)
    train_neg = torch.cat((features(model, crops, device), features(model, crops, device, jitter=True)))
    print(f"Embedded {len(train_neg):,} non-hand crops (original + jittered)", flush=True)
    crops, groups, kind, proposal_mask, negative_val_summary = negatives("val", locator, device)
    val_negative = features(model, crops, device).to(device)
    if not positive_central_mask.any() or not positive_proposals_mask.any() or not proposal_mask.any():
        raise RuntimeError("Calibration requires real locator proposals from both hand strata and non-hand frames")
    counts = {"train_hand_crops": len(train_crops), "train_hand_embeddings_with_jitter": len(train_pos),
              "train_negative_embeddings_with_jitter": len(train_neg), "train_negative": negative_train_summary,
              "val_annotated_hand_crops": len(val_crops), "val_detected_positive_crops": len(proposals),
              "val_upper_center_larger_detected_positive_crops": sum(central), "val_negative": negative_val_summary}
    train_pos, train_neg = train_pos.to(device), train_neg.to(device)
    verifier = HandPresence().to(device)
    with torch.no_grad():
        mean = 0.5 * (train_pos.mean(0) + train_neg.mean(0))
        variance = 0.5 * ((train_pos - mean).square().mean(0) + (train_neg - mean).square().mean(0))
        verifier.mean.copy_(mean)
        verifier.scale.copy_(variance.sqrt().clamp_min(0.025))
    optimizer = torch.optim.AdamW(verifier.parameters(), lr=0.0015, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00035)
    RUN.mkdir(exist_ok=True, parents=True)
    (RUN / "data_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2), flush=True)
    best, began = None, time.perf_counter()
    with (RUN / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "loss", "threshold", "hand_recall", "locator_hand_recall",
                         "upper_center_recall", "negative_proposal_frames", "negative_proposal_crops"])
        for epoch in range(1, args.epochs + 1):
            verifier.train()
            all_pos = torch.randperm(len(train_pos), device=device)
            # Balance each batch's positive and negative counts without enlarging the disk cache.
            last_loss = torch.zeros((), device=device)
            for idx in all_pos.split(384):
                negative_idx = torch.randint(len(train_neg), (len(idx),), device=device)
                batch_pos, batch_neg = verifier(train_pos[idx]), verifier(train_neg[negative_idx])
                loss = (F.softplus(-batch_pos).mean() + F.softplus(batch_neg).mean()) / 2
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                last_loss += loss.detach() * len(idx)
            schedule.step()
            result = validation_metrics(probability(verifier, val_positive), probability(verifier, val_negative),
                                        positive_names, positive_proposals_mask, positive_central_mask,
                                        groups, kind, proposal_mask)
            if best is None or selection_key(result) < selection_key(best):
                best = dict(result, epoch=epoch)
                partial = RUN / "best.partial.pt"
                torch.save({"model": verifier.state_dict(), "epoch": epoch}, partial)
                partial.replace(PRESENCE_PATH)
                (RUN / "metrics.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
            entry = [epoch, float(last_loss / len(train_pos)), result["threshold"],
                     result["annotated_and_proposal_hand_recall"], result["locator_hand_crop_recall"],
                     result["upper_center_larger_hand_crop_recall"], result["false_proposal_frames"],
                     result["accepted_negative_proposals"]]
            writer.writerow(entry)
            stream.flush()
            if epoch in {1, args.epochs} or epoch % 5 == 0:
                print("epoch=%d loss=%.4f threshold=%.3f recall=%.4f locator=%.4f central=%.4f "
                      "negative_frames=%d negative_proposals=%d" % tuple(entry), flush=True)
    best["fit_seconds"] = round(time.perf_counter() - began, 2)
    best["classifier_sha256"] = hashlib.sha256(VERIFIER_PATH.read_bytes()).hexdigest()
    best["locator_sha256"] = hashlib.sha256(LOCATOR_PATH.read_bytes()).hexdigest()
    (RUN / "metrics.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2), flush=True)


if __name__ == "__main__":
    main()
