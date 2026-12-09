"""Run the detector and gesture mouse on a camera or a video file."""
import argparse
from collections import Counter, deque
import ctypes
from ctypes.wintypes import POINT
import json
from pathlib import Path
import sys
import time

from settings import GESTURES, RESULTS, ROOT, SIZE

import cv2
import numpy as np
import torch

from controller import CLICK_ACTIONS, MIN_POINTER_GAIN, GestureController
from demo_ui import DISPLAY_SIZE, PracticeBoard, compose
from detector import load_detector
from prepare import letterbox


SENSITIVITY_RANGE = (MIN_POINTER_GAIN, 3.0)


class WindowsMouse:
    def __init__(self):
        self.user32 = ctypes.windll.user32
        self.user32.SetProcessDPIAware()
        self.width = self.user32.GetSystemMetrics(0)
        self.height = self.user32.GetSystemMetrics(1)
        self.user32.mouse_event.argtypes = [ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong,
                                             ctypes.c_ulong, ctypes.c_size_t]
        self.double_click_gap = min(0.05, self.user32.GetDoubleClickTime() / 2000)
        self.stop_requested = False

    def stop_key_down(self):
        self.stop_requested |= bool(self.user32.GetAsyncKeyState(0x1B) & 0x8001)
        return self.stop_requested

    def click(self, down, up):
        self.user32.mouse_event(down, 0, 0, 0, 0)
        self.user32.mouse_event(up, 0, 0, 0, 0)

    def primary_position(self):
        if self.width <= 1 or self.height <= 1:
            return None
        point = POINT()
        if not self.user32.GetCursorPos(ctypes.byref(point)):
            return None
        if not (0 <= point.x < self.width and 0 <= point.y < self.height):
            return None
        return point.x / (self.width - 1), point.y / (self.height - 1)

    def apply(self, event):
        if event.kind == "move":
            x, y = event.value
            self.user32.SetCursorPos(round(x * (self.width - 1)), round(y * (self.height - 1)))
        elif event.kind == "click":
            self.click(0x0002, 0x0004)
        elif event.kind == "right_click":
            self.click(0x0008, 0x0010)
        elif event.kind == "double_click":
            self.click(0x0002, 0x0004)
            time.sleep(self.double_click_gap)
            if not self.stop_key_down():
                self.click(0x0002, 0x0004)
        elif event.kind == "scroll":
            self.user32.mouse_event(0x0800, 0, 0, event.value * 120, 0)


@torch.inference_mode()
def classify(model, frame, device, confidence, *, border_retry=False):
    if border_retry:
        return model.classify(frame, confidence=confidence, border_retry=True)
    if hasattr(model, "classify"):
        return model.classify(frame, confidence=confidence)
    rgb, (left, top, width, height) = letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = torch.from_numpy(rgb).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        raw = model(image)
    proposals = model.detections(raw, confidence=confidence)[0]
    if not len(proposals):
        return None, None, None, 0.0
    label, score, x1, y1, x2, y2 = max(proposals, key=lambda row: row[1])
    coords = np.clip([(x1 * SIZE - left) / width, (y1 * SIZE - top) / height,
                      (x2 * SIZE - left) / width, (y2 * SIZE - top) / height], 0, 1)
    center = ((coords[0] + coords[2]) / 2, (coords[1] + coords[3]) / 2)
    return GESTURES[int(label)], center, coords, float(score)


def camera(index):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(2):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    return cap
        cap.release()
    raise RuntimeError(f"Camera {index} did not provide frames. Check camera privacy settings, close other camera apps, or try --camera 1.")


def pick_profile(args, device):
    primary = (RESULTS / "main" / "best.pt").resolve()
    extended = RESULTS / "extended" / "presence_deployment.json"
    if not extended.is_file():
        extended = RESULTS / "extended" / "deployment.json"
    configurations = {
        "extended": extended,
        "enhanced": RESULTS / "final" / "deployment.json",
    }
    profile = args.profile
    if profile == "auto":
        profile = "baseline"
        if args.weights.resolve() == primary:
            profile = next((name for name, path in configurations.items() if path.is_file()), "baseline")
    if profile in configurations:
        config_path = configurations[profile]
        if not config_path.is_file():
            raise SystemExit(f"{profile.capitalize()} deployment configuration is missing: {config_path}")
        from recognizer import load_recognizer

        model = load_recognizer(args.weights, device, config_path=config_path)
        confidence = model.rule.confidence if args.conf is None else args.conf
        extended_profile = profile == "extended"
        sensitivity = args.sensitivity
        if sensitivity is None and extended_profile:
            sensitivity = MIN_POINTER_GAIN
        controller = model.new_controller(sensitivity=sensitivity, fist_scroll=extended_profile,
                                          adaptive_pointer=extended_profile)
        return model, controller, confidence, profile

    if args.sensitivity is not None:
        raise SystemExit("Pointer gain requires the enhanced or extended profile.")
    model = load_detector(args.weights, device)
    config = args.weights.with_name("deployment.json")
    confidence = args.conf
    if confidence is None:
        confidence = json.loads(config.read_text(encoding="utf-8"))["confidence"] if config.is_file() else 0.25
    return model, GestureController(), confidence, "baseline"


def window_visible(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


class Recorder:
    def __init__(self, path, fps, now):
        disk_bytes = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        if disk_bytes > 2_850_000_000:
            raise RuntimeError("Less than 150 MB remains under the 3 GB project limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path = path.with_name(f"{path.stem}_{time.time_ns()}{path.suffix}")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, DISPLAY_SIZE)
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"MP4 recorder could not open {path}")
        self.path = path
        self.fps = fps
        self.max_frames = int(120 * fps)
        self.start = now
        self.frames = 0
        self.writer = writer
        self.last_frame = None
        print(f"Recording to {path}", flush=True)

    @property
    def duration(self):
        return self.frames / self.fps

    def write(self, frame, now, offline):
        target = self.frames + 1 if offline else int((now - self.start) * self.fps) + 1
        # Carry the previous image over missed output slots to keep wall-clock video time.
        due = max(0, min(self.max_frames, target) - self.frames)
        if due:
            for _ in range(due - 1):
                self.writer.write(self.last_frame if self.last_frame is not None else frame)
            self.writer.write(frame)
            self.frames += due
        self.last_frame = frame
        return self.frames >= self.max_frames or (self.path.exists() and self.path.stat().st_size >= 90_000_000)

    def close(self):
        self.writer.release()
        print(f"Saved {self.duration:.1f} s to {self.path}", flush=True)
        return {"seconds": round(self.duration, 2), "file": str(self.path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=RESULTS / "main" / "best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Frame cap, 0 reads until quit/end")
    parser.add_argument("--record", type=Path, help="Local MP4 destination; R toggles recording in the window")
    parser.add_argument("--log", type=Path, help="Optional JSON frame-count and timing summary")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--profile", choices=("auto", "baseline", "enhanced", "extended"), default="auto")
    parser.add_argument("--sensitivity", type=float, help="Pointer gain from 0.75 to 3.0 (enhanced or extended)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.headless and not args.video and (args.frames <= 0 or args.record):
        parser.error("A headless camera probe needs a positive --frames cap and keeps no recording")
    if args.video and args.record and not args.headless:
        parser.error("Video recording uses --video --headless --record")
    if args.frames < 0 or (args.conf is not None and not 0 < args.conf < 1):
        parser.error("Use --frames >= 0 and 0 < --conf < 1")
    if args.record and args.record.suffix.lower() != ".mp4":
        parser.error("--record must end in .mp4")
    if args.sensitivity is not None and not SENSITIVITY_RANGE[0] <= args.sensitivity <= SENSITIVITY_RANGE[1]:
        parser.error("--sensitivity must be between 0.75 and 3.0")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(4)
    model, controls, confidence, profile = pick_profile(args, device)
    cap = cv2.VideoCapture(str(args.video)) if args.video else camera(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open {args.video}")
    desktop = waiting = False
    neutral = 0
    mouse = WindowsMouse() if sys.platform == "win32" and not (args.video or args.headless) else None
    labels = Counter()
    board = PracticeBoard()
    durations = []
    recent_frames = deque(maxlen=35)
    frame_count = 0
    recorder = None
    recordings = []
    status, status_until = "", 0.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    source_fps = fps if 10 <= fps <= 120 else 25.0
    window = "Gesture Mouse"
    try:
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, *DISPLAY_SIZE)
            if sys.platform == "win32":
                cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
        previous_frame = time.perf_counter()
        while not args.frames or frame_count < args.frames:
            if desktop and mouse.stop_key_down():
                break
            ok, frame = cap.read()
            if not ok:
                if frame_count == 0:
                    raise RuntimeError("The input opened, but supplied no valid frames")
                if not args.video:
                    print("Camera stopped supplying frames. Desktop control was stopped.", file=sys.stderr)
                break
            if not args.video:
                frame = cv2.flip(frame, 1)
            infer_start = time.perf_counter()
            label, center, box, score = classify(model, frame, device, confidence,
                                                 border_retry=profile == "extended")
            now = time.perf_counter()
            durations.append((now - infer_start) * 1000)
            frame_count += 1
            labels[label or "none"] += 1
            if desktop and mouse.stop_key_down():
                break
            if desktop and now - previous_frame > 0.45:
                waiting, neutral = True, 0
                controls.reset()
            previous_frame = now
            if waiting:
                neutral = neutral + 1 if label in (None, controls.pause_gesture) else 0
                if neutral >= 3:
                    waiting = False
                    controls.reset()
                    if profile == "extended":
                        pointer = mouse.primary_position()
                        if pointer is not None:
                            controls.cursor = board.pointer = pointer
                    status, status_until = "Desktop is ready. Show an open palm to move.", now + 3
            else:
                event_clock = frame_count / source_fps if args.video else now
                for event in controls.update(label, center, now=event_clock, box=box):
                    board.apply(event, now)
                    if desktop:
                        mouse.apply(event)

            if args.headless and recorder is None and (not args.record or frame_count > 1):
                continue

            if args.headless and args.record and frame_count == 1:
                recorder = Recorder(args.record, source_fps, now)
            recent_frames.append(now)
            fps = source_fps if args.video else (len(recent_frames) - 1) / max(now - recent_frames[0], 0.001)
            note = status if now < status_until else ""
            paused = getattr(controls, "paused", False)
            if not note and paused:
                note = "Paused. Hold an open palm to resume."
            if not note and label not in (None, controls.pause_gesture) and controls.candidate_frames < controls.confirm:
                note = "Hold the gesture steady to confirm."
            if not note and profile == "extended" and label in CLICK_ACTIONS and not controls.click_armed:
                if CLICK_ACTIONS[label] in controls.used_clicks:
                    note = "Open your palm or lower your hand to repeat this click."
                else:
                    note = "Hold steady to switch click type."
            if not note and label is None:
                note = "Waiting for a supported gesture."
            display = compose(frame, label, box, score, desktop, waiting, board, fps, now, bool(args.video),
                              duration=recorder.duration if recorder else None,
                              record_available=bool(args.record), status=note, paused=paused,
                              extended=profile == "extended", sensitivity=getattr(controls, "sensitivity", None),
                              scroll_direction=getattr(controls, "scroll_direction", 0),
                              fist_scroll=getattr(controls, "fist_scroll", False),
                              control_zone=controls.control_zone if profile == "extended" else None)
            if recorder is not None and recorder.write(display, now, bool(args.video)):
                recordings.append(recorder.close())
                recorder = None
                status, status_until = "Recording saved.", now + 4
            if args.headless:
                continue
            cv2.imshow(window, display)
            key = chr(cv2.waitKey(round(1000 / source_fps) if args.video else 1) & 0xFF).lower()
            if key in ("q", "\x1b") or not window_visible(window):
                break
            if key in ("+", "=", "-", "_") and not args.video and hasattr(controls, "set_sensitivity"):
                delta = 0.15 if key in ("+", "=") else -0.15
                gain = round(min(SENSITIVITY_RANGE[1], max(SENSITIVITY_RANGE[0], controls.sensitivity + delta)), 2)
                if gain != controls.sensitivity:
                    controls.set_sensitivity(gain)
                    waiting, neutral = desktop, 0
                    controls.reset()
                    status, status_until = f"Pointer gain set to {gain:.2f}x.", now + 3
            if key == "t" and not args.video:
                if mouse:
                    desktop = waiting = not desktop
                    neutral = 0
                    controls.reset()
                else:
                    status, status_until = "Desktop control is available on Windows.", now + 4
            if key == "r" and args.record and not args.video:
                if recorder is None:
                    try:
                        recorder = Recorder(args.record, source_fps, time.perf_counter())
                    except (OSError, RuntimeError, cv2.error) as exc:
                        print(exc, file=sys.stderr)
                        status, status_until = "Could not start recording. See the PowerShell output.", now + 6
                else:
                    recordings.append(recorder.close())
                    status = "Recording saved." if recorder.duration >= 10 else "Saved. Course demo needs at least 10 seconds."
                    status_until = now + 4
                    recorder = None
    finally:
        cap.release()
        if recorder is not None:
            recordings.append(recorder.close())
        if not args.headless:
            cv2.destroyAllWindows()
    timing = durations[5:] or durations or [0]
    summary = {"frames": frame_count, "labels": dict(labels), "events": dict(board.events),
               "wheel_net_ticks": board.wheel_ticks, "median_inference_ms": float(np.median(timing)),
               "p95_inference_ms": float(np.percentile(timing, 95)), "device": str(device),
               "confidence": confidence, "input": "video" if args.video else "camera",
               "profile": profile, "sensitivity": getattr(controls, "sensitivity", 1.0),
               "practice_targets_hit": board.targets_hit, "recordings": recordings}
    if profile == "extended":
        summary["control_zone"] = [float(edge) for edge in controls.control_zone]
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
