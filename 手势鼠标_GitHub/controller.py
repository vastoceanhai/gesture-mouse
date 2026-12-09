"""Turn gesture detections into mouse events. This module never touches the OS."""
from collections import deque
from dataclasses import dataclass
import math
from statistics import median


CLICK_ACTIONS = {"like": "click", "ok": "right_click", "rock": "double_click"}
MIN_POINTER_GAIN = 0.75


@dataclass(frozen=True)
class Event:
    kind: str
    value: tuple | int = 0


class PalmStabilizer:
    """Ignore isolated box jumps, then smooth the positions that remain."""

    def __init__(self):
        self.samples = deque(maxlen=3)
        self.size = None
        self.pending = None
        self.pending_frames = 0

    def clear_pending(self):
        self.pending = None
        self.pending_frames = 0

    @staticmethod
    def scale_changed(previous, current, limit):
        if previous is None or current is None:
            return False
        return any(max(a / b, b / a) > limit for a, b in zip(previous, current))

    def update(self, center, box):
        size = None
        bottom = None
        if box is not None:
            width, height = box[2] - box[0], box[3] - box[1]
            if width > 0 and height > 0:
                size = width, height
                bottom = box[3]
        jump = bool(self.samples) and math.dist(center, self.samples[-1][0]) >= 0.085
        if jump or self.scale_changed(self.size, size, 1.28):
            previous = self.pending
            matches = (previous is not None and math.dist(previous[0], center) <= 0.055
                       and not self.scale_changed(previous[1], size, 1.20))
            self.pending_frames = self.pending_frames + 1 if matches else 1
            self.pending = center, size
            if self.pending_frames < 3:
                return None
            self.samples.clear()

        self.clear_pending()
        self.size = size if size is not None else self.size
        self.samples.append((center, bottom))
        point = tuple(median(values) for values in zip(*(sample[0] for sample in self.samples)))
        bottoms = [edge for _, edge in self.samples if edge is not None]
        return point, median(bottoms) if bottoms else None


class GestureController:
    pause_gesture = "fist"

    def __init__(self, mode="stable", confirm=3, release=3, alpha=0.35):
        if mode not in {"frame", "edge", "stable"} or min(confirm, release) < 1 or not 0 < alpha <= 1:
            raise ValueError("Invalid controller mode or parameters")
        self.mode = mode
        self.confirm = confirm if mode == "stable" else 1
        self.release = release if mode == "stable" else 1
        self.alpha = alpha if mode == "stable" else 1.0
        self.reset()

    def reset(self):
        self.candidate = None
        self.candidate_frames = 0
        self.click_armed = True
        self.release_frames = 0
        self.cursor = None
        self.scroll_y = None
        self.scroll_accumulator = 0.0

    def update(self, gesture, center=None, now=None, box=None):
        if gesture == self.candidate:
            self.candidate_frames += 1
        else:
            self.candidate = gesture
            self.candidate_frames = 1

        if gesture == "like":
            self.release_frames = 0
        else:
            self.release_frames += 1
            if self.release_frames >= self.release:
                self.click_armed = True

        if gesture != "palm":
            self.cursor = None
        if gesture != "peace":
            self.scroll_y = None
            self.scroll_accumulator = 0.0

        if gesture in (None, "fist") or self.candidate_frames < self.confirm:
            return []
        if gesture == "like" and (self.click_armed or self.mode == "frame"):
            self.click_armed = False
            return [Event("click")]
        if gesture == "palm" and center is not None:
            # Map the inner camera region to the full desktop, then smooth the target.
            target = tuple(min(1.0, max(0.0, (v - 0.16) / 0.68)) for v in center)
            if self.cursor is None:
                self.cursor = target
            else:
                self.cursor = tuple(a + self.alpha * (b - a) for a, b in zip(self.cursor, target))
            return [Event("move", self.cursor)]
        if gesture == "peace" and center is not None:
            y = center[1]
            if self.scroll_y is not None:
                previous = self.scroll_y
                y = previous + self.alpha * (y - previous)
                self.scroll_accumulator += previous - y
            self.scroll_y = y
            step = 0.055
            ticks = max(-3, min(3, math.trunc(self.scroll_accumulator / step)))
            if ticks:
                self.scroll_accumulator -= ticks * step
                return [Event("scroll", ticks)]
        return []


class PrecisionController(GestureController):
    """Latch pause, confirm each command, and smooth small pointer movements."""

    def __init__(self, confirm=3, release=3, missing_release=7, sensitivity=1.0, extended=False,
                 continuous_scroll=False, fist_scroll=False, adaptive_pointer=False):
        if missing_release < release:
            raise ValueError("Missing detections need at least the pose release window")
        if continuous_scroll and fist_scroll:
            raise ValueError("Choose either held V scroll or moving fist scroll")
        self.missing_release = missing_release
        self.extended = extended
        self.continuous_scroll = continuous_scroll
        self.fist_scroll = fist_scroll
        self.adaptive_pointer = adaptive_pointer
        self.scroll_gesture = "fist" if fist_scroll else "peace"
        self.pause_gesture = "peace" if fist_scroll else "fist"
        self.click_actions = CLICK_ACTIONS if extended else {"like": "click"}
        self.set_sensitivity(sensitivity)
        super().__init__(confirm=confirm, release=release)

    def set_sensitivity(self, value):
        if not MIN_POINTER_GAIN <= value <= 3.0:
            raise ValueError("Pointer sensitivity must be between 0.75 and 3.0")
        self.sensitivity = value

    @property
    def control_zone(self):
        if self.adaptive_pointer:
            scale = MIN_POINTER_GAIN / self.sensitivity
            return 0.75 - 0.25 * scale, 0.5 - 0.5 * scale, 0.75 + 0.25 * scale, 0.5 + 0.5 * scale
        half = 0.34 / self.sensitivity
        return 0.5 - half, 0.5 - half, 0.5 + half, 0.5 + half

    def reset(self):
        super().reset()
        self.paused = False
        self.missing_frames = 0
        self.candidate_center = None
        self.thumb_gap_used = False
        self.used_clicks = set()
        self.palm_filter = PalmStabilizer() if self.adaptive_pointer else None
        self._reset_scroll()

    def _reset_scroll(self, keep_anchor=False):
        if not keep_anchor:
            self.scroll_origin = None
            self.scroll_y = None
        self.scroll_direction = 0
        self.scroll_time = None
        self.scroll_accumulator = 0.0
        self.scroll_motion_frames = 0
        self.scroll_motion_direction = 0

    def _scroll_with_motion(self, y, now):
        if (self.scroll_y is None or abs(self.scroll_y - y) > 0.20
                or now is not None and self.scroll_time is not None and now - self.scroll_time > 0.18):
            self._reset_scroll()
            self.scroll_y, self.scroll_time = y, now
            return []

        delta = self.scroll_y - y
        self.scroll_y, self.scroll_time = y, now
        if abs(delta) < 0.0006:
            self.scroll_direction = 0
            return []

        direction = 1 if delta > 0 else -1
        if direction != self.scroll_motion_direction:
            self.scroll_motion_direction = direction
            self.scroll_motion_frames = 0
            self.scroll_accumulator = 0.0
        self.scroll_motion_frames += 1
        self.scroll_accumulator += abs(delta)
        if self.scroll_motion_frames < 2:
            self.scroll_direction = 0
            return []

        self.scroll_direction = direction
        step = 0.014
        ticks = int(self.scroll_accumulator / step)
        if not ticks:
            return []
        self.scroll_accumulator %= step
        return [Event("scroll", direction * min(3, ticks))]

    def _scroll_while_held(self, y, now):
        elapsed = 1 / 30 if now is None else 0.0
        if now is not None and self.scroll_time is not None:
            elapsed = max(0.0, now - self.scroll_time)

        if self.scroll_origin is None or abs(self.scroll_y - y) > 0.20 or elapsed > 0.18:
            # The first stable V pose, or a sudden tracking jump, defines a new neutral height.
            self._reset_scroll()
            self.scroll_origin = self.scroll_y = y
            self.scroll_time = now
            return []

        self.scroll_time = now
        raw_offset = self.scroll_origin - y
        if abs(raw_offset) <= 0.012 or raw_offset * self.scroll_direction < 0:
            self.scroll_y = y
            self.scroll_direction = 0
            self.scroll_accumulator = 0.0
            return []

        self.scroll_y += 0.5 * (y - self.scroll_y)
        offset = self.scroll_origin - self.scroll_y
        dead_zone = 0.012 if self.scroll_direction else 0.022
        if abs(offset) <= dead_zone:
            self.scroll_direction = 0
            self.scroll_accumulator = 0.0
            return []

        direction = 1 if offset > 0 else -1
        if self.scroll_direction != direction:
            self.scroll_direction = direction
            self.scroll_accumulator = 0.78
        rate = min(14.0, 3.0 + 100.0 * (abs(offset) - 0.022))
        self.scroll_accumulator += rate * min(elapsed, 0.10)
        ticks = min(2, int(self.scroll_accumulator))
        self.scroll_accumulator -= ticks
        return [Event("scroll", direction * ticks)] if ticks else []

    def _track_candidate(self, gesture, center):
        previous_missing = self.missing_frames
        self.missing_frames = previous_missing + 1 if gesture is None else 0
        # A missed frame can preserve evidence, but it never counts as a detection.
        if (self.adaptive_pointer and self.missing_frames == 1 and not self.paused
                and self.candidate_center is not None):
            if self.candidate == "palm" and self.candidate_frames >= self.confirm:
                return
            if (self.candidate == "like" and self.click_armed
                    and self.candidate_frames < self.confirm and not self.thumb_gap_used):
                self.thumb_gap_used = True
                return

        matches = gesture == self.candidate
        if matches and previous_missing == 1 and gesture in ("palm", "like"):
            matches = (center is not None and self.candidate_center is not None
                       and math.dist(center, self.candidate_center) <= 0.10)
        if matches:
            self.candidate_frames += 1
        else:
            self.candidate = gesture
            self.candidate_frames = 1
            self.thumb_gap_used = False
        self.candidate_center = center

    def update(self, gesture, center=None, now=None, box=None):
        self._track_candidate(gesture, center)
        click = self.click_actions.get(gesture)
        if (gesture is None and self.missing_frames >= self.missing_release
                or gesture is not None and click is None and self.candidate_frames >= self.release):
            self.click_armed = True
            self.used_clicks.clear()

        if gesture == self.pause_gesture:
            self.paused = True
            if not self.adaptive_pointer:
                self.cursor = None
        if self.palm_filter is not None and (gesture != "palm" or center is None):
            self.palm_filter.clear_pending()
        if gesture != self.scroll_gesture or (self.continuous_scroll or self.fist_scroll) and center is None:
            keep_anchor = self.continuous_scroll and gesture is None and self.missing_frames <= 2
            self._reset_scroll(keep_anchor=keep_anchor)

        if gesture is None or self.candidate_frames < self.confirm:
            return []
        if self.paused:
            if gesture != "palm":
                return []
            self.paused = False
        if click:
            # Changing directly to a different click needs a longer stable pose.
            switch = (self.extended and click not in self.used_clicks
                      and self.candidate_frames >= self.confirm + self.release)
            if self.click_armed or switch:
                self.click_armed = False
                self.used_clicks.add(click)
                return [Event(click)]
        if gesture == "palm" and center is not None:
            if self.adaptive_pointer:
                return self._move_stabilized(center, box)
            target = tuple(min(1.0, max(0.0, 0.5 + (v - 0.5) * self.sensitivity / 0.68)) for v in center)
            if self.cursor is None:
                self.cursor = target
                return [Event("move", self.cursor)]
            distance = math.dist(self.cursor, target)
            # Slow near a target, fast when deliberately traversing the display.
            if distance < 0.004:
                return []
            alpha = min(0.72, 0.21 + 4.0 * distance)
            self.cursor = tuple(a + alpha * (b - a) for a, b in zip(self.cursor, target))
            return [Event("move", self.cursor)]
        if gesture == self.scroll_gesture and center is not None:
            y = center[1]
            if self.fist_scroll:
                return self._scroll_with_motion(y, now)
            if self.continuous_scroll:
                return self._scroll_while_held(y, now)
            if self.scroll_y is None:
                self.scroll_y = y
                return []
            delta = self.scroll_y - y
            if abs(delta) > 0.20:
                # A large jump often means another hand has replaced the tracked one.
                self.scroll_y = y
                self.scroll_accumulator = 0.0
                return []
            self.scroll_accumulator += 0.5 * delta
            self.scroll_y -= 0.5 * delta
            step = 0.045
            ticks = max(-3, min(3, math.trunc(self.scroll_accumulator / step)))
            if ticks:
                self.scroll_accumulator -= ticks * step
                return [Event("scroll", ticks)]
        return []

    def _move_stabilized(self, center, box):
        sample = self.palm_filter.update(center, box)
        if sample is None:
            return []

        point, bottom = sample
        x0, y0, x1, y1 = self.control_zone
        # A visible palm's center cannot reach the camera border. Reach the screen edge earlier.
        y0, x1, y1 = max(y0, 0.12), min(x1, 0.92), min(y1, 0.88)
        target = tuple(min(1.0, max(0.0, (v - lo) / (hi - lo)))
                       for v, lo, hi in zip(point, (x0, y0), (x1, y1)))
        # A large palm can hit the camera bottom while its visible center is still high.
        reach = 0.0
        if bottom is not None:
            edge_contact = max(0.0, (bottom - 0.92) / 0.06)
            low_palm = max(0.0, (point[1] - 0.55) / 0.15)
            reach = min(1.0, edge_contact, low_palm)
            if reach > 0:
                target = target[0], target[1] + (1.0 - target[1]) * reach
        if self.cursor is None:
            self.cursor = target
            return [Event("move", target)]

        distance = math.dist(self.cursor, target)
        if distance < 0.004:
            # Reach the exact screen edges and otherwise leave a small dead zone.
            next_position = tuple(b if b in (0.0, 1.0) else a for a, b in zip(self.cursor, target))
        else:
            alpha = min(0.68, 0.20 + 2.4 * distance + 0.32 * reach, 0.12 / distance)
            next_position = tuple(a + alpha * (b - a) for a, b in zip(self.cursor, target))
        if next_position == self.cursor:
            return []
        self.cursor = next_position
        return [Event("move", self.cursor)]
