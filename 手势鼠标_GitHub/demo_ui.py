"""Draw the camera preview and a short practice exercise for the recorded demo."""

from collections import Counter

import cv2
import numpy as np


DISPLAY_SIZE = (1184, 672)
CAMERA_RECT = (32, 88, 730, 584)
BOARD_RECT = (772, 153, 1134, 352)
TARGETS = ((0.29, 0.38), (0.72, 0.65), (0.66, 0.27))

INK = (248, 246, 238)
MUTED = (185, 182, 171)
ACCENT = (188, 232, 119)
ZONE = (246, 188, 106)
LINE = (65, 58, 49)
BACKGROUND = (36, 31, 26)
PANEL = (47, 41, 34)
PRACTICE = (57, 49, 40)
WARNING = (101, 204, 253)
RECORD = (122, 126, 255)

GESTURE_TEXT = {
    "palm": ("Open palm", "Move pointer"),
    "like": ("Thumbs up", "Left click"),
    "ok": ("OK sign", "Right click"),
    "rock": ("Index + little finger", "Double-click"),
    "peace": ("V sign", "Scroll"),
    "fist": ("Closed fist", "Pause"),
}
FIST_SCROLL_ACTIONS = {"palm": "Move / resume", "peace": "Pause", "fist": "Scroll"}
CLICK_ACTIONS = {"click": "Left click", "right_click": "Right click", "double_click": "Double-click"}


class PracticeBoard:
    def __init__(self):
        self.events = Counter()
        self.pointer = (0.50, 0.50)
        self.wheel_ticks = 0
        self.scroll = 50
        self.targets_hit = 0
        self.feedback = ""
        self.feedback_until = 0.0

    def apply(self, event, now):
        self.events[event.kind] += 1
        if event.kind == "move":
            self.pointer = event.value
        elif event.kind in CLICK_ACTIONS:
            tx, ty = self.target
            px, py = self.pointer
            action = CLICK_ACTIONS[event.kind]
            if ((tx - px) * 322) ** 2 + ((ty - py) * 163) ** 2 <= 24 ** 2:
                self.targets_hit += 1
                self.feedback = f"Target hit with {action.lower()}."
            else:
                self.feedback = f"{action}. Aim for the ring."
            self.feedback_until = now + 1.25
        elif event.kind == "scroll":
            self.wheel_ticks += event.value
            self.scroll = min(100, max(0, self.scroll + event.value * 8))

    @property
    def target(self):
        return TARGETS[self.targets_hit % len(TARGETS)]


def draw_text(canvas, line, x, y, size=0.52, color=INK, thickness=1):
    cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def fill(canvas, xyxy, color):
    x1, y1, x2, y2 = xyxy
    canvas[y1:y2, x1:x2] = color


def draw_camera(canvas, frame, label, box, score, offline, sensitivity, control_zone=None):
    x1, y1, x2, y2 = CAMERA_RECT
    h, w = frame.shape[:2]
    scale = min((x2 - x1) / w, (y2 - y1) / h)
    width, height = round(w * scale), round(h * scale)
    left = x1 + (x2 - x1 - width) // 2
    top = y1 + (y2 - y1 - height) // 2
    fill(canvas, CAMERA_RECT, (27, 24, 21))
    filters = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas[top:top + height, left:left + width] = cv2.resize(frame, (width, height), interpolation=filters)
    if control_zone is None:
        margin = (1 - 0.68 / (sensitivity or 1.0)) / 2
        zone = (margin, margin, 1 - margin, 1 - margin)
    else:
        zone = control_zone
    if control_zone is not None or not offline:
        ax, ay, bx, by = zone
        xscale, yscale = (width, height) if control_zone is None else (width - 1, height - 1)
        roi = (left + round(xscale * ax), top + round(yscale * ay),
               left + round(xscale * bx), top + round(yscale * by))
        guide_color = ZONE if control_zone is not None else (201, 206, 205)
        guide_width = 2 if control_zone is not None else 1
        for x, dx in ((roi[0], 14), (roi[2], -14)):
            for y, dy in ((roi[1], 14), (roi[3], -14)):
                cv2.line(canvas, (x, y), (x + dx, y), guide_color, guide_width, cv2.LINE_AA)
                cv2.line(canvas, (x, y), (x, y + dy), guide_color, guide_width, cv2.LINE_AA)
        if control_zone is not None:
            zone_label = "Pointer zone"
            label_width = cv2.getTextSize(zone_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] + 12
            label_x, label_y = roi[0], roi[1] - 25
            if label_y < top:
                label_x, label_y = roi[0] + 18, roi[1] + 8
            label_x = min(label_x, left + width - label_width)
            fill(canvas, (label_x, label_y, label_x + label_width, label_y + 21), BACKGROUND)
            draw_text(canvas, zone_label, label_x + 6, label_y + 15, 0.45, ZONE)
    if box is None or label not in GESTURE_TEXT:
        return
    bx1, by1, bx2, by2 = np.clip(box, 0, 1)
    bx1, bx2 = (left + round(x * (width - 1)) for x in (bx1, bx2))
    by1, by2 = (top + round(y * (height - 1)) for y in (by1, by2))
    tag = f"{GESTURE_TEXT[label][0]}  {score:.2f}"
    tag_w = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0] + 15
    tag_x = min(bx1, left + width - tag_w)
    tag_y = by1 - 27 if by1 > top + 30 else by1 + 2
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), ACCENT, 2, cv2.LINE_AA)
    fill(canvas, (tag_x, tag_y, tag_x + tag_w, tag_y + 25), BACKGROUND)
    draw_text(canvas, tag, tag_x + 7, tag_y + 17, color=ACCENT)


def draw_practice(canvas, board, label, now, extended, scroll_direction=None, fist_scroll=False):
    fill(canvas, (750, 88, 1152, 584), PANEL)
    draw_text(canvas, "Practice board", 772, 118, 0.73, thickness=2)
    feedback = board.feedback if now < board.feedback_until else "Move onto the ring, then click."
    draw_text(canvas, feedback, 772, 140, 0.52, ACCENT if feedback.startswith("Target hit") else MUTED)
    if extended:
        draw_text(canvas, f"Targets hit  {board.targets_hit:02d}", 995, 116, 0.50, ACCENT)
    fill(canvas, BOARD_RECT, PRACTICE)
    x1, y1, x2, y2 = BOARD_RECT
    for x in range(x1 + 15, x2, 18):
        for y in range(y1 + 15, y2, 18):
            cv2.circle(canvas, (x, y), 1, LINE, -1)

    def board_position(position):
        x, y = position
        return round(x1 + 20 + x * 322), round(y1 + 18 + y * 163)

    target = board_position(board.target)
    cv2.circle(canvas, target, 22, ACCENT, 2, cv2.LINE_AA)
    cv2.circle(canvas, target, 5, ACCENT, -1, cv2.LINE_AA)
    pointer = board_position(board.pointer)
    cv2.circle(canvas, pointer, 8, BACKGROUND, -1, cv2.LINE_AA)
    cv2.drawMarker(canvas, pointer, INK, cv2.MARKER_CROSS, 15, 2, cv2.LINE_AA)
    draw_text(canvas, "Scroll position", 772, 376, 0.48, MUTED)
    if scroll_direction is not None:
        idle_status = "Stopped" if fist_scroll else "Neutral"
        scroll_status = {-1: "Scrolling down", 0: idle_status, 1: "Scrolling up"}[scroll_direction]
        draw_text(canvas, scroll_status, 924, 376, 0.48, ACCENT if scroll_direction else MUTED)
    draw_text(canvas, f"{board.scroll}%", 1085, 376, 0.48, MUTED)
    fill(canvas, (772, 388, 1134, 394), PRACTICE)
    fill(canvas, (772, 388, 772 + round(362 * board.scroll / 100), 394), ACCENT)
    if extended:
        for index, (event_kind, count_name) in enumerate(CLICK_ACTIONS.items()):
            x = 772 + index * 122
            draw_text(canvas, count_name, x, 416, 0.48, MUTED)
            draw_text(canvas, f"{board.events[event_kind]:02d}", x, 444, 0.81, INK, 2)
    else:
        draw_text(canvas, f"{board.targets_hit:02d}", 772, 433, 0.85, ACCENT, 2)
        draw_text(canvas, "Targets hit", 819, 431, 0.48, MUTED)
        draw_text(canvas, f"{board.events['click']:02d}", 976, 433, 0.85, INK, 2)
        draw_text(canvas, "Left clicks", 1022, 431, 0.48, MUTED)

    gestures = tuple(GESTURE_TEXT) if extended else ("palm", "like", "peace", "fist")
    for index, gesture in enumerate(gestures):
        name, action = GESTURE_TEXT[gesture]
        if fist_scroll:
            action = FIST_SCROLL_ACTIONS.get(gesture, action)
        x = 772 + (index % 2) * 184
        y = 455 + (index // 2) * 41 if extended else 460 + (index // 2) * 52
        height = 37 if extended else 45
        fill(canvas, (x, y, x + 178, y + height), PRACTICE)
        if label == gesture:
            fill(canvas, (x, y, x + 3, y + height), ACCENT)
        draw_text(canvas, action, x + 11, y + 16 if extended else y + 18, 0.52, INK)
        draw_text(canvas, name, x + 11, y + 32 if extended else y + 37, 0.46, MUTED)


def compose(frame, label, box, score, desktop, waiting, board, fps, now, offline,
            duration=None, record_available=False, status="", paused=False,
            extended=False, sensitivity=None, scroll_direction=0, fist_scroll=False, control_zone=None):
    canvas = np.full((DISPLAY_SIZE[1], DISPLAY_SIZE[0], 3), BACKGROUND, dtype=np.uint8)
    draw_text(canvas, "Gesture Mouse", 32, 53, 1.27, thickness=2)
    mode = "VIDEO REPLAY" if offline else "LIVE CAMERA"
    draw_text(canvas, mode, 381, 49, 0.54, MUTED)
    draw_text(canvas, f"{fps:.0f} FPS", 751, 49, 0.57, MUTED)
    if sensitivity is not None:
        draw_text(canvas, f"Gain {sensitivity:.2f}x", 837, 49, 0.46, MUTED)
    if offline:
        name, mode_color = "PREVIEW", INK
    elif waiting:
        name, mode_color = "ARMING", WARNING
    elif desktop and paused:
        name, mode_color = "DESKTOP PAUSED", WARNING
    elif desktop:
        name, mode_color = "DESKTOP ON", ACCENT
    else:
        name, mode_color = "PRACTICE", INK
    fill(canvas, (930, 26, 1152, 63), PANEL)
    draw_text(canvas, name, 951, 51, 0.60, mode_color, 2)
    draw_camera(canvas, frame, label, box, score, offline, sensitivity, control_zone)
    scroll_gesture = "fist" if fist_scroll else "peace"
    scrolling = extended and not (waiting or paused) and (label == scroll_gesture or scroll_direction != 0)
    draw_practice(canvas, board, label, now, extended, scroll_direction if scrolling else None, fist_scroll)
    if duration is not None:
        seconds = min(120, int(duration))
        fill(canvas, (48, 102, 193, 134), BACKGROUND)
        cv2.circle(canvas, (62, 118), 4, RECORD, -1, cv2.LINE_AA)
        draw_text(canvas, f"REC  {seconds // 60:02d}:{seconds % 60:02d}", 75, 123, 0.55, RECORD)
    if waiting:
        pause_prompt = "Show a V sign" if fist_scroll else "Close your fist"
        message = f"{pause_prompt} or move your hand away to arm desktop control."
        message_color = WARNING
    else:
        if offline:
            hint = "Desktop events are disabled during replay."
        elif scrolling:
            if fist_scroll:
                hint = "Move your fist up or down to scroll. Hold it still to stop."
            else:
                hint = "Hold V. Raise or lower your hand slightly. Return to the starting height to stop."
        elif control_zone is not None:
            hint = "Use the outlined zone to move the pointer."
        else:
            hint = "Use the practice board to check each gesture."
        message = status or hint
        message_color = MUTED
    draw_text(canvas, message, 32, 611, 0.52, message_color)
    if not offline:
        keys = "T   Toggle desktop"
        if record_available:
            keys += "      R   Record / stop"
        if sensitivity is not None:
            keys += "      +/-   Pointer gain"
        keys += "      Esc   Quit"
        draw_text(canvas, keys, 32, 644, 0.52, INK)
    return canvas
