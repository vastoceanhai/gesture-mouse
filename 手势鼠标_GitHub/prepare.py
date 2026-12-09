"""Build a bounded, writer-disjoint four-gesture subset directly from the ZIP."""
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from settings import DATA, GESTURES, ROOT, SEED, SIZE
from download import DATA_URL

import cv2
import numpy as np

ARCHIVE = DATA / "hagrid.zip"
SPLITS = ("train", "val", "test")
LIMITS = {"train": (1050, 750), "val": (180, 180), "test": (200, 240)}
# At most 6,890 × 256 × 256 × 3 bytes, plus the 1.01 GB source archive.
DISK_LIMIT = 3_000_000_000
RESERVE = 160_000_000


def letterbox(rgb):
    height, width = rgb.shape[:2]
    scale = min(SIZE / width, SIZE / height)
    w, h = round(width * scale), round(height * scale)
    left, top = (SIZE - w) // 2, (SIZE - h) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[top:top + h, left:left + w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return canvas, (left, top, w, h)


def split_for(user_id):
    digest = hashlib.sha256(f"{SEED}:{user_id}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    return "train" if bucket < 72 else "val" if bucket < 86 else "test"


def sample_pools(zipped):
    images = {}
    files = zipped.namelist()
    for name in files:
        path = PurePosixPath(name)
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            images[path.stem] = name
    buckets = defaultdict(list)
    for name in sorted(files):
        path = PurePosixPath(name)
        if path.suffix != ".json" or "ann_train_val" not in path.parts:
            continue
        annotations = json.loads(zipped.read(name))
        for image_id, record in sorted(annotations.items()):
            user_id = record.get("user_id")
            if image_id not in images or not user_id:
                continue
            targets = []
            for box, label in zip(record["bboxes"], record["labels"]):
                if label not in GESTURES:
                    continue
                x, y, w, h = map(float, box)
                if w > 0.005 and h > 0.005:
                    targets.append([GESTURES.index(label), x, y, x + w, y + h])
            # Evaluate every labelled target box, including target classes on a second hand.
            category = path.stem if path.stem in GESTURES else "background"
            if category == "background" and targets:
                continue
            if category != "background" and all(row[0] != GESTURES.index(category) for row in targets):
                continue
            split = split_for(user_id)
            buckets[split, category].append({"file": images[image_id], "user_id": user_id,
                                             "category": category, "boxes": targets})
    return buckets


def select_samples(zipped):
    buckets = sample_pools(zipped)
    rng = random.Random(SEED)
    chosen = []
    counts = {}
    for split in SPLITS:
        counts[split] = {}
        for category in (*GESTURES, "background"):
            pool = buckets[split, category]
            if not pool:
                raise ValueError(f"No usable data for {split}/{category}; check the source ZIP")
            rng.shuffle(pool)
            limit = LIMITS[split][int(category == "background")]
            for sample in pool[:limit]:
                chosen.append(dict(sample, split=split))
            counts[split][category] = min(limit, len(pool))
    return chosen, counts


def main():
    manifest_path = DATA / "manifest.json"
    pixels_path = DATA / "images.npy"
    if manifest_path.exists() and pixels_path.exists():
        print("Using existing prepared data. Files: data/manifest.json, data/images.npy")
        return
    with zipfile.ZipFile(ARCHIVE) as zipped:
        samples, counts = select_samples(zipped)
        staging_path = DATA / "images.partial.npy"
        existing_bytes = sum(p.stat().st_size for p in ROOT.rglob("*")
                             if p.is_file() and p != staging_path and p != pixels_path)
        if existing_bytes + len(samples) * SIZE * SIZE * 3 + RESERVE > DISK_LIMIT:
            raise RuntimeError("Preparing the data would exceed the project disk budget")
        pixels = np.lib.format.open_memmap(staging_path, mode="w+", dtype=np.uint8,
                                           shape=(len(samples), SIZE, SIZE, 3))
        for index, sample in enumerate(samples):
            encoded = np.frombuffer(zipped.read(sample["file"]), dtype=np.uint8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode {sample['file']}")
            image, (left, top, width, height) = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pixels[index] = image
            for box in sample["boxes"]:
                box[1] = (np.clip(box[1], 0, 1) * width + left) / SIZE
                box[2] = (np.clip(box[2], 0, 1) * height + top) / SIZE
                box[3] = (np.clip(box[3], 0, 1) * width + left) / SIZE
                box[4] = (np.clip(box[4], 0, 1) * height + top) / SIZE
            sample["boxes"] = [box for box in sample["boxes"]
                               if box[3] > box[1] and box[4] > box[2]]
            if index % 1000 == 0:
                print(f"Prepared {index}/{len(samples)}", flush=True)
        pixels.flush()
        del pixels
    staging_path.replace(pixels_path)
    users = {split: {sample["user_id"] for sample in samples if sample["split"] == split}
             for split in SPLITS}
    assert len(set.union(*users.values())) == sum(map(len, users.values()))
    summary = {"source": DATA_URL, "size": SIZE, "seed": SEED, "images": counts,
               "subjects": {split: len(ids) for split, ids in users.items()},
               "boxes": {split: dict(Counter(GESTURES[box[0]] for sample in samples
                                             if sample["split"] == split for box in sample["boxes"]))
                         for split in SPLITS}}
    temporary_manifest = DATA / "manifest.partial.json"
    temporary_manifest.write_text(json.dumps({"summary": summary, "samples": samples}), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
