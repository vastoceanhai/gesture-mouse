"""Evaluate the optional six-gesture profile from the original public archive."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import random
import time
from urllib.request import urlopen
import zipfile

from settings import DATA, RESULTS

import cv2
import numpy as np
import torch

from prepare import ARCHIVE, split_for


COMMANDS = ("palm", "like", "ok", "rock", "fist", "peace")
LABELS = (*COMMANDS, "none")
CLICK_CLASSES = ("like", "ok", "rock")
SELECTION_SEED = 60482
FPS = 30
FACE_SOURCE = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
               "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
FACE_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


@dataclass(frozen=True)
class Sample:
    filename: str
    user: str
    source: str
    label: str
    box: tuple


def _normalized_box(raw):
    x, y, w, h = raw
    left, top, right, bottom = np.clip((x, y, x + w, y + h), 0, 1)
    if not (right - left >= 0.025 and bottom - top >= 0.025):
        return None
    return tuple(map(float, (left, top, right, bottom)))


def _source_pools(zipped, split):
    if split not in {"val", "test"}:
        raise ValueError("This evaluation uses only the val and test subject splits")
    names = zipped.namelist()
    images = {PurePosixPath(name).stem: name for name in names
              if PurePosixPath(name).suffix.lower() in {".jpg", ".jpeg"}}
    pools = defaultdict(list)
    for name in sorted(names):
        path = PurePosixPath(name)
        if path.suffix != ".json" or "ann_train_val" not in path.parts:
            continue
        source = path.stem
        annotations = json.loads(zipped.read(name))
        for image_id in sorted(annotations.keys() & images.keys()):
            raw = annotations[image_id]
            user = raw.get("user_id")
            if not user or split_for(user) != split:
                continue
            hand_labels = set(raw["labels"])
            if source in COMMANDS and hand_labels.intersection(COMMANDS) != {source}:
                continue
            if source not in COMMANDS and hand_labels.intersection(COMMANDS):
                continue
            boxes = [_normalized_box(box) for label, box in zip(raw["labels"], raw["bboxes"]) if label == source]
            boxes = [box for box in boxes if box]
            if not boxes:
                continue
            best = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            label = source if source in COMMANDS else "none"
            pools[source].append(Sample(images[image_id], user, source, label, best))
    return pools


def _take_unique(pool, used, predicate=None):
    for index, sample in enumerate(pool):
        if sample.user not in used and (predicate is None or predicate(sample)):
            used.add(sample.user)
            return pool.pop(index)
    raise ValueError("Selection ran out of distinct subjects")


def _select_static(zipped, split, per_class, negatives):
    if per_class <= 0 or negatives <= 0:
        raise ValueError("Sample counts must be positive")
    rng = random.Random(SELECTION_SEED + (split == "test"))
    pools = _source_pools(zipped, split)
    for samples in pools.values():
        rng.shuffle(samples)
    used = {gesture: set() for gesture in COMMANDS}
    selected = [_take_unique(pools[gesture], used[gesture]) for _ in range(per_class) for gesture in COMMANDS]
    distractors = sorted(set(pools) - set(COMMANDS))
    negative_users = set()
    for i in range(negatives):
        source = distractors[i % len(distractors)]
        selected.append(_take_unique(pools[source], negative_users))
    return selected


def _decode(zipped, row):
    image = cv2.imdecode(np.frombuffer(zipped.read(row.filename), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {row.filename}")
    return image


def load_points(split, per_class=96, negatives=144):
    """Yield original BGR frame, command name or 'none', and normalized xyxy box."""
    with zipfile.ZipFile(ARCHIVE) as zipped:
        for row in _select_static(zipped, split, per_class, negatives):
            yield _decode(zipped, row), row.label, row.box


def _iou(first, second):
    ax, ay, bx, by = first
    x1, y1, x2, y2 = second
    overlap = max(0.0, min(bx, x2) - max(ax, x1)) * max(0.0, min(by, y2) - max(ay, y1))
    union = (bx - ax) * (by - ay) + (x2 - x1) * (y2 - y1) - overlap
    return overlap / max(union, 1e-9)


def evaluate_static(recognize, split, per_class, negatives):
    """Measure top command accuracy and class-specific localization recall."""
    matrix = {label: Counter({prediction: 0 for prediction in LABELS}) for label in LABELS}
    overlaps = defaultdict(list)
    support = Counter()
    negative_types = Counter()
    background_errors = Counter()
    with zipfile.ZipFile(ARCHIVE) as zipped:
        cohort = _select_static(zipped, split, per_class, negatives)
        for example in cohort:
            frame = _decode(zipped, example)
            command, _, box, _ = recognize(frame)
            prediction = command or "none"
            matrix[example.label][prediction] += 1
            support[example.label] += 1
            if prediction == example.label and example.label != "none" and box is not None:
                overlaps[example.label].append(_iou(box, example.box))
            if example.label == "none":
                negative_types[example.source] += 1
                if prediction != "none":
                    background_errors[example.source] += 1
    per_label = {}
    for label in LABELS:
        correct = matrix[label][label]
        predicted = sum(row[label] for row in matrix.values())
        per_label[label] = {"support": support[label], "correct": correct,
                            "precision": correct / predicted if predicted else None,
                            "recall": correct / support[label]}
        if label != "none":
            per_label[label]["right_class_and_iou50_recall"] = (
                sum(value >= 0.5 for value in overlaps[label]) / support[label]
            )
    return {
        "images": len(cohort), "subjects": len({sample.user for sample in cohort}),
        "accuracy": sum(matrix[label][label] for label in LABELS) / len(cohort),
        "supported_gesture_accuracy": sum(matrix[k][k] for k in COMMANDS) / (per_class * len(COMMANDS)),
        "background_false_commands": negatives - matrix["none"]["none"],
        "frames_falsely_labeled_as_click_gesture": sum(row[clicked] for actual, row in matrix.items()
                                                        for clicked in CLICK_CLASSES if clicked != actual),
        "confusion": {label: dict(predictions) for label, predictions in matrix.items()},
        "per_label": per_label,
        "background_sources": {key: {"images": count, "false_commands": background_errors[key]}
                               for key, count in negative_types.items()},
        "sample_ids": [PurePosixPath(sample.filename).stem for sample in cohort],
    }


def _square_area(box):
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def _coverage(hand, face):
    x1, y1, x2, y2 = hand
    ax, ay, bx, by = face
    intersect = max(0.0, min(x2, bx) - max(x1, ax)) * max(0.0, min(y2, by) - max(y1, ay))
    return intersect / _square_area(hand)


def _face_detector():
    path = DATA / "face_detection_yunet_2023mar.onnx"
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(FACE_SOURCE, timeout=30) as response:
            payload = response.read(240_000)
    if sha256(payload).hexdigest() != FACE_SHA256:
        raise ValueError("OpenCV YuNet diagnostic weights do not have the expected SHA-256")
    if not path.exists():
        path.write_bytes(payload)
    return cv2.FaceDetectorYN.create("onnx", np.frombuffer(payload, np.uint8),
                                    np.empty(0, np.uint8), (320, 320), 0.82, 0.3, 100)


def _detected_face(frame, detector, hand):
    height, width = frame.shape[:2]
    shrink = min(1.0, 384 / max(height, width))
    width, height = round(width * shrink), round(height * shrink)
    reduced = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    detector.setInputSize((width, height))
    _, found = detector.detect(reduced)
    if found is None:
        return None
    faces = [_normalized_box((x / width, y / height, w / width, h / height))
             for x, y, w, h in found[:, :4]]
    faces = [box for box in faces if box]
    if not faces:
        return None
    return max(faces, key=lambda box: (_coverage(hand, box), _square_area(box)))


@dataclass(frozen=True)
class FaceSample:
    sample: Sample
    face_box: tuple
    hand_coverage: float
    condition: str


def face_cohort(split, per_class=12, scan_per_class=180):
    """Find real, in-frame hand boxes near detected frontal faces and matching controls."""
    if per_class <= 0 or scan_per_class <= 0:
        raise ValueError("Face cohort sample counts must be positive")
    detector = _face_detector()
    rng = random.Random(SELECTION_SEED + 91 + (split == "test"))
    cohort = []
    scan = {}
    with zipfile.ZipFile(ARCHIVE) as zipped:
        pools = _source_pools(zipped, split)
        for label in COMMANDS:
            candidates = [row for row in pools[label]
                          if min(row.box[:2]) > 0.025 and max(row.box[2:]) < 0.975]
            rng.shuffle(candidates)
            found_faces = Counter()
            marked, controls, subjects = [], [], set()
            for row in candidates:
                if row.user in subjects:
                    continue
                if len(subjects) == scan_per_class:
                    break
                subjects.add(row.user)
                face = _detected_face(_decode(zipped, row), detector, row.box)
                if face is None:
                    continue
                overlap = _coverage(row.box, face)
                if overlap >= 0.20:
                    found_faces["overlap"] += 1
                    marked.append(FaceSample(row, face, overlap, "overlap"))
                elif overlap <= 0.025:
                    found_faces["separated"] += 1
                    controls.append(FaceSample(row, face, overlap, "separated"))
                else:
                    found_faces["intermediate"] += 1
            scan[label] = {"scanned": len(subjects), **dict(found_faces)}
            for item in marked[:min(per_class, len(controls))]:
                # Compare gestures at similar hand sizes in both conditions.
                target = np.log(_square_area(item.sample.box))
                match = min(range(len(controls)), key=lambda i: abs(np.log(_square_area(controls[i].sample.box)) - target))
                cohort.extend((item, controls.pop(match)))
    return cohort, scan


def load_face_points(split, per_class=12, scan_per_class=180):
    """Yield original BGR frame and metadata with annotated hand and detected face boxes."""
    rows, _ = face_cohort(split, per_class, scan_per_class)
    with zipfile.ZipFile(ARCHIVE) as zipped:
        for row in rows:
            yield _decode(zipped, row.sample), row


def _evaluate_faces(recognizers, split, scan_per_class):
    cohort, counts = face_cohort(split, scan_per_class=scan_per_class)
    output = {}
    with zipfile.ZipFile(ARCHIVE) as zipped:
        for name, model in recognizers.items():
            by_class = {condition: defaultdict(Counter) for condition in ("overlap", "separated")}
            for row in cohort:
                stats = by_class[row.condition][row.sample.label]
                label, _, box, _ = model.classify(_decode(zipped, row.sample))
                stats["images"] += 1
                stats["correct"] += label == row.sample.label
                stats["correct_iou50"] += bool(label == row.sample.label and box is not None
                                                and _iou(box, row.sample.box) >= 0.5)
                stats["unrecognized"] += label is None
            summary = {}
            for k, classes in by_class.items():
                old_commands = {"palm", "like", "fist", "peace"}
                shared = sum((points for gesture, points in classes.items() if gesture in old_commands), Counter())
                all_commands = sum(classes.values(), Counter())
                summary[k] = {"by_class": {label: dict(values) for label, values in classes.items()},
                              "shared_four": dict(shared), "all_six": dict(all_commands)}
            output[name] = summary
    return {"protocol": "annotated in-frame hand boxes and OpenCV YuNet face boxes; controls matched by gesture and hand size",
            "face_detector": {"source": FACE_SOURCE, "sha256": FACE_SHA256, "score_threshold": 0.82,
                              "evaluation_only": True},
            "split": split, "face_overlap_threshold": 0.20, "separated_max_overlap": 0.025,
            "scanned": counts, "results": output,
            "cohort": [{"sample_id": PurePosixPath(row.sample.filename).stem, "label": row.sample.label,
                        "condition": row.condition, "coverage": row.hand_coverage,
                        "hand_box": row.sample.box, "face_box": row.face_box}
                       for row in cohort]}


@dataclass(frozen=True)
class Phase:
    name: str
    source: str
    length: int
    expected_event: str | None = None
    axis: int | None = None
    motion: float = 0.0


PHASES = (
    Phase("distractor", "none", 14),
    Phase("move_right", "palm", 20, "move", 0, 0.080),
    Phase("left_click", "like", 14, "click"),
    Phase("right_click", "ok", 14, "right_click"),
    Phase("double_click", "rock", 14, "double_click"),
    Phase("pause", "fist", 12),
    Phase("blocked_during_pause", "like", 14),
    Phase("resume", "palm", 15, "move", 0, 0.052),
    Phase("scroll_up", "peace", 24, "scroll", 1, -0.130),
    Phase("end", "none", 10),
)


def _space_for_motion(sample):
    x1, y1, x2, y2 = sample.box
    if sample.label == "palm":
        return 0.13 < x1 < x2 < 0.87
    if sample.label == "peace":
        return 0.17 < y1 < y2 < 0.83
    return True


def _sequence_rows(zipped, split, episodes):
    rng = random.Random(SELECTION_SEED + 19 + (split == "test"))
    pools = _source_pools(zipped, split)
    for samples in pools.values():
        rng.shuffle(samples)
    distractors = ("call", "dislike", "mute", "two_up", "four", "peace_inverted")
    used = set()
    for index in range(episodes):
        result = {gesture: _take_unique(pools[gesture], used, _space_for_motion) for gesture in COMMANDS}
        result["none"] = _take_unique(pools[distractors[index % len(distractors)]], used)
        yield result


def _frame(photo, phase, index, dim):
    frame = photo
    if phase.axis is not None:
        height, width = frame.shape[:2]
        matrix = np.float32(((1, 0, 0), (0, 1, 0)))
        fraction = (2 * index / (phase.length - 1) - 1) * phase.motion
        matrix[phase.axis, 2] = (width, height)[phase.axis] * fraction
        frame = cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    if dim:
        frame = cv2.convertScaleAbs(frame, alpha=0.62)
    return frame


def _score_sequence(recognize, controller, photos, dim, counts, delays):
    for phase in PHASES:
        outputs = []
        for index in range(phase.length):
            frame = _frame(photos[phase.source], phase, index, dim)
            label, center, _, _ = recognize(frame)
            counts["frame_labels_correct"] += (label or "none") == phase.source
            counts["frames"] += 1
            outputs.extend((index, action) for action in controller.update(label, center))
        expected = phase.expected_event
        matches = [(index, event.value) for index, event in outputs if event.kind == expected]
        counts["unintended_clicks"] += sum(event.kind in {"click", "right_click", "double_click"}
                                           and event.kind != expected for _, event in outputs)
        counts["unexpected_events"] += sum(event.kind != expected for _, event in outputs)
        if expected in {"click", "right_click", "double_click"}:
            counts[f"{phase.name}_windows"] += 1
            counts[f"{phase.name}_success"] += bool(matches)
            counts["duplicate_click_events"] += max(0, len(matches) - 1)
            if matches:
                delays[phase.name].append(1000 * matches[0][0] / FPS)
        elif phase.name in {"move_right", "resume"}:
            counts[f"{phase.name}_windows"] += 1
            counts[f"{phase.name}_success"] += int(
                len(matches) > 1 and matches[-1][1][0] - matches[0][1][0] > 0.05
            )
        elif expected == "scroll":
            counts["scroll_up_windows"] += 1
            counts["scroll_up_success"] += int(sum(value for _, value in matches) > 0)
        elif phase.name == "pause":
            counts["pause_windows"] += 1
            counts["pause_latched"] += int(controller.paused)
            counts["pause_no_output"] += not outputs
        elif phase.name == "blocked_during_pause":
            counts["post_pause_block_windows"] += 1
            counts["post_pause_no_output"] += not outputs


def evaluate_sequences(recognize, controller_factory, split, episodes=6):
    """Score held clicks, click switches, movement, pause/recovery and vertical scroll."""
    conditions = {"natural": Counter(), "dim_62pct": Counter()}
    math_delays = {condition: defaultdict(list) for condition in conditions}
    case_ids = []
    with zipfile.ZipFile(ARCHIVE) as zipped:
        for case in _sequence_rows(zipped, split, episodes):
            case_ids.append({key: PurePosixPath(row.filename).stem for key, row in case.items()})
            photos = {key: _decode(zipped, row) for key, row in case.items()}
            for condition, counts in conditions.items():
                _score_sequence(recognize, controller_factory(), photos, condition == "dim_62pct",
                                counts, math_delays[condition])
    results = {key: {"metrics": dict(counts),
                     "click_median_delay_ms": {action: float(np.median(delays))
                                               for action, delays in math_delays[key].items()}}
               for key, counts in conditions.items()}
    combined = Counter()
    for counts in conditions.values():
        combined.update(counts)
    total_delays = defaultdict(list)
    for actions in math_delays.values():
        for action, delays in actions.items():
            total_delays[action].extend(delays)
    return {"protocol": "scripted still-image replay with forward transitions and a 62% brightness variant",
            "fps": FPS, "episodes_per_condition": episodes, "conditions": results,
            "overall": {"metrics": dict(combined),
                        "click_median_delay_ms": {action: float(np.median(delays))
                                                  for action, delays in total_delays.items()}},
            "sample_ids": case_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true", help="Evaluate a frozen operating point")
    parser.add_argument("--config", type=Path, default=RESULTS / "extended" / "deployment.json")
    parser.add_argument("--weights", type=Path, default=RESULTS / "main" / "best.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--per-class", type=int, default=96)
    parser.add_argument("--negatives", type=int, default=144)
    parser.add_argument("--episodes", type=int, choices=(3, 6, 9), default=6)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--static-only", action="store_true")
    task.add_argument("--face-overlap", action="store_true")
    task.add_argument("--refresh-sequences", action="store_true",
                      help="Reuse image scores with the same frozen hashes and rerun controller replay")
    parser.add_argument("--face-scan-per-class", type=int, default=180)
    parser.add_argument("--compare-config", type=Path, help="Optional second config for the same face-overlap photos")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        parser.error("Freeze deployment thresholds before using --allow-test")
    suffix = "_face" if args.face_overlap else ""
    out = args.output or RESULTS / "actions" / f"{args.split}{suffix}.json"
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    from recognizer import load_recognizer

    start = time.perf_counter()
    model = load_recognizer(args.weights, torch.device(args.device), config_path=args.config)
    summary = {"split": args.split, "device": args.device, "selection_seed": SELECTION_SEED,
               "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
               "weights_sha256": sha256(args.weights.read_bytes()).hexdigest()}
    if args.face_overlap:
        recognizers = {"primary": model}
        if args.compare_config:
            recognizers["comparison"] = load_recognizer(args.weights, torch.device(args.device),
                                                        config_path=args.compare_config)
            summary["comparison_config_sha256"] = sha256(args.compare_config.read_bytes()).hexdigest()
        summary["face_overlap"] = _evaluate_faces(recognizers, args.split, args.face_scan_per_class)
        concise = {"diagnostic": summary["face_overlap"]["results"]}
    else:
        if args.refresh_sequences:
            old = json.loads(out.read_text(encoding="utf-8"))
            if any(old.get(key) != value for key, value in summary.items()):
                raise ValueError("Saved static evaluation does not match device, split or frozen hashes")
            summary["static"] = old["static"]
            summary["static_reused"] = True
        else:
            summary["static"] = evaluate_static(model.classify, args.split, args.per_class, args.negatives)
        if not args.static_only:
            summary["sequences"] = evaluate_sequences(model.classify, model.new_controller, args.split, args.episodes)
        concise = {"accuracy": summary["static"]["accuracy"], "images": summary["static"]["images"]}
    summary["wall_seconds"] = round(time.perf_counter() - start, 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), **concise, "wall_seconds": summary["wall_seconds"]}))


if __name__ == "__main__":
    main()
