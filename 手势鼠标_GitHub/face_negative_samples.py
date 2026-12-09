"""Yield public face and scene crops that avoid every annotated hand in the source photo."""
import json
from pathlib import PurePosixPath
import random
import zipfile

from evaluate_actions import _detected_face, _face_detector
from prepare import ARCHIVE, split_for

import cv2
import numpy as np


DEFAULT_SEED = 90418
SCENE_REGIONS = ((.01, .01, .30, .32), (.70, .01, .99, .32), (.01, .68, .30, .99),
                 (.70, .68, .99, .99), (.35, .02, .65, .32))


def _annotation_box(raw):
    x, y, w, h = raw
    a, b, c, d = np.clip((x, y, x + w, y + h), 0, 1)
    return (float(a), float(b), float(c), float(d)) if c > a and d > b else None


def _annotation_rows(zipped, split):
    names = zipped.namelist()
    images = {PurePosixPath(name).stem: name for name in names
              if PurePosixPath(name).suffix.lower() in {".jpg", ".jpeg"}}
    rows = []
    for name in sorted(names):
        path = PurePosixPath(name)
        if path.suffix != ".json" or "ann_train_val" not in path.parts:
            continue
        records = json.loads(zipped.read(name))
        for image_id in sorted(records.keys() & images.keys()):
            record = records[image_id]
            user = record.get("user_id")
            if not user or split_for(user) != split:
                continue
            # Keep even tiny labeled hands when excluding pixels.
            boxes = [box for raw in record["bboxes"] if (box := _annotation_box(raw))]
            if boxes:
                rows.append((images[image_id], image_id, user, boxes))
    return rows


def _touches(rectangle, box, margin):
    return (min(rectangle[2] + margin, box[2]) > max(rectangle[0] - margin, box[0])
            and min(rectangle[3] + margin, box[3]) > max(rectangle[1] - margin, box[1]))


def _face_region(box):
    a, b, c, d = box
    dx, dy = (c - a) * .23, (d - b) * .23
    return max(0, a - dx), max(0, b - dy), min(1, c + dx), min(1, d + dy)


def _crop(image, region):
    height, width = image.shape[:2]
    scale = (width, height, width, height)
    x1, y1, x2, y2 = (round(value * size) for value, size in zip(region, scale))
    return np.ascontiguousarray(image[y1:y2, x1:x2])


def load_negative_samples(split, faces=48, scenes=48, seed=DEFAULT_SEED, *, with_metadata=False):
    """Yield (BGR crop, 'face' or 'scene') and optional source metadata without saving pixels."""
    if split not in {"train", "val", "test"}:
        raise ValueError("Expected a train, val or test subject split")
    if min(faces, scenes) < 0 or faces + scenes == 0:
        raise ValueError("Requested negative counts must be nonnegative and not both zero")
    rng = random.Random(seed + {"train": 1, "val": 0, "test": 2}[split])
    detector = _face_detector()
    counts = {"face": 0, "scene": 0}
    used_subjects = set()
    with zipfile.ZipFile(ARCHIVE) as zipped:
        rows = _annotation_rows(zipped, split)
        rng.shuffle(rows)
        for filename, image_id, user, hand_boxes in rows:
            if counts == {"face": faces, "scene": scenes}:
                return
            if user in used_subjects:
                continue
            image = cv2.imdecode(np.frombuffer(zipped.read(filename), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            # Use the largest face in this frame instead of favoring faces near the labelled gesture.
            face = _detected_face(image, detector, (0, 0, 1, 1))
            choices = []
            if face is not None and counts["face"] < faces:
                choices.append(("face", _face_region(face), .015))
            if counts["scene"] < scenes:
                for region in rng.sample(SCENE_REGIONS, len(SCENE_REGIONS)):
                    if face is None or not _touches(region, face, .02):
                        choices.append(("scene", region, .02))
            for kind, region, margin in choices:
                if any(_touches(region, box, margin) for box in hand_boxes):
                    continue
                crop = _crop(image, region)
                if min(crop.shape[:2]) < 48:
                    continue
                counts[kind] += 1
                used_subjects.add(user)
                if with_metadata:
                    yield crop, kind, {"image_id": image_id, "user_id": user, "region": region}
                else:
                    yield crop, kind
                break
    if counts != {"face": faces, "scene": scenes}:
        raise ValueError(f"Not enough subject-disjoint hand-free crops: {counts}")
