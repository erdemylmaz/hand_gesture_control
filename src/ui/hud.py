"""Live OpenCV overlay: hand skeleton, pinch feedback ring and a translucent status panel.

With a backend manager the panel also carries the model menu (`src.ui.model_menu`), and
a second backend's output is drawn in `COLOR_COMPARE` with a table of both. Hershey
fonts only have ASCII, so every string is reduced to ASCII and shapes stand in for arrows.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache

import cv2
import numpy as np

from src.ui.model_menu import HEADER_HEIGHT, VERSUS_WIDTH, MenuLayout, ModelMenu, Rect, menu_layout
from src.vision.detector import DetectionResult, Hand, HandBox, HandLandmark, Landmark

HAND_CONNECTIONS: tuple[tuple[HandLandmark, HandLandmark], ...] = (
    (HandLandmark.WRIST, HandLandmark.THUMB_CMC),
    (HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP),
    (HandLandmark.THUMB_MCP, HandLandmark.THUMB_IP),
    (HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP),
    (HandLandmark.WRIST, HandLandmark.INDEX_FINGER_MCP),
    (HandLandmark.INDEX_FINGER_MCP, HandLandmark.INDEX_FINGER_PIP),
    (HandLandmark.INDEX_FINGER_PIP, HandLandmark.INDEX_FINGER_DIP),
    (HandLandmark.INDEX_FINGER_DIP, HandLandmark.INDEX_FINGER_TIP),
    (HandLandmark.INDEX_FINGER_MCP, HandLandmark.MIDDLE_FINGER_MCP),
    (HandLandmark.MIDDLE_FINGER_MCP, HandLandmark.MIDDLE_FINGER_PIP),
    (HandLandmark.MIDDLE_FINGER_PIP, HandLandmark.MIDDLE_FINGER_DIP),
    (HandLandmark.MIDDLE_FINGER_DIP, HandLandmark.MIDDLE_FINGER_TIP),
    (HandLandmark.MIDDLE_FINGER_MCP, HandLandmark.RING_FINGER_MCP),
    (HandLandmark.RING_FINGER_MCP, HandLandmark.RING_FINGER_PIP),
    (HandLandmark.RING_FINGER_PIP, HandLandmark.RING_FINGER_DIP),
    (HandLandmark.RING_FINGER_DIP, HandLandmark.RING_FINGER_TIP),
    (HandLandmark.RING_FINGER_MCP, HandLandmark.PINKY_MCP),
    (HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP),
    (HandLandmark.PINKY_PIP, HandLandmark.PINKY_DIP),
    (HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP),
    (HandLandmark.WRIST, HandLandmark.PINKY_MCP),
)

# Colors are BGR, as OpenCV draws them.
COLOR_BONE = (225, 225, 225)
COLOR_JOINT = (255, 190, 90)
COLOR_ANCHOR = (60, 220, 255)
COLOR_PANEL = (32, 26, 22)
COLOR_TEXT = (240, 240, 240)
COLOR_LABEL = (165, 165, 165)
COLOR_PILL_OFF = (75, 70, 65)
COLOR_CLUTCH = (70, 110, 255)
COLOR_FROZEN = (235, 190, 70)
COLOR_BOX = COLOR_JOINT  # The acting backend's boxes, in the color of its joints.
COLOR_COMPARE = (255, 0, 255)  # Magenta: everything from the compared backend.
COLOR_NOTE = (0, 190, 255)  # Amber: frames go to another model than the one selected.
COLOR_NOTICE = (90, 90, 255)  # Red: something that was asked for could not be done.
COLOR_BUTTON = (62, 54, 48)
COLOR_MENU = (44, 38, 34)
COLOR_MENU_ACTIVE = (78, 68, 60)
COLOR_DISABLED = (115, 110, 105)
COLOR_ACTIVE_MARK = (120, 220, 110)

MODE_COLORS = {
    "MOUSE": (120, 220, 110),
    "SCROLL": (235, 190, 70),
    "SWAP": (255, 128, 0),
    "MEDIA": (225, 120, 215),
    "FANTASY": (255, 229, 0),  # Chakra blue, #00E5FF.
}

PANEL_ORIGIN = (12, 12)
PANEL_SIZE = (320, 158)  # (width, height), without the model menu and info lines.
PANEL_RADIUS = 12
PANEL_OPACITY = 0.68
MODEL_BLOCK_HEIGHT = HEADER_HEIGHT + 4
INFO_LINE_HEIGHT = 16

TABLE_MARGIN = 12  # From the image's bottom left.
TABLE_WIDTH = 420
TABLE_ROW_HEIGHT = 18
TABLE_RADIUS = 8
# (title, x from the table's left)
TABLE_COLUMNS = (("COMPARE", 30), ("P50", 180), ("P95", 224), ("HANDS", 268), ("POSE", 318))

_FONT = cv2.FONT_HERSHEY_SIMPLEX


class PinchFeedback(Enum):
    NONE = auto()
    LEFT_CLICK = auto()
    DRAG = auto()
    RIGHT_CLICK = auto()


RING_COLORS = {
    PinchFeedback.LEFT_CLICK: (110, 230, 90),
    PinchFeedback.DRAG: (50, 165, 255),
    PinchFeedback.RIGHT_CLICK: (220, 90, 225),
}


@dataclass(frozen=True)
class HudStatus:
    mode: str  # A `MODE_COLORS` key.
    state: str
    pose: str
    fps: float = 0.0
    p50_ms: float | None = None  # None until the profiler has samples.
    p95_ms: float | None = None
    clutch: bool = False
    frozen: bool = False
    pinch: PinchFeedback = PinchFeedback.NONE
    last_action: str | None = None
    mode_progress: float = 0.0  # How far a mode switch hold has come, from 0 to 1.
    next_mode: str | None = None  # A `MODE_COLORS` key.
    model: ModelMenu | None = None  # None without a backend manager, as in replay: no menu.
    notices: tuple[str, ...] = ()  # Why something asked for did not happen.
    classifier: str | None = None  # Which pose classifier is in use.
    compare: tuple[CompareRow, ...] = ()  # The backend the app acts on, then the compared one.


@dataclass(frozen=True)
class CompareRow:
    label: str
    p50_ms: float | None
    p95_ms: float | None
    hands: int
    pose: str  # This frame's pose from that backend's result, before voting.


def model_menu_layout(row_count: int) -> MenuLayout:
    """The menu's layout as the HUD draws it, for hit-testing clicks in image pixels."""
    return menu_layout(PANEL_ORIGIN, PANEL_SIZE[0], row_count)


def panel_size(status: HudStatus) -> tuple[int, int]:
    """The panel's (width, height): taller by the model menu header and each info line."""
    return PANEL_SIZE[0], PANEL_SIZE[1] + _panel_shift(status, len(_info_lines(status)))


class HUDVisualizer:
    """Draws onto the frame it is given. Bad landmarks are skipped, so it cannot stop the loop."""

    def __init__(self) -> None:
        self._panel_mask = _rounded_mask(PANEL_SIZE, PANEL_RADIUS)
        self._masks: dict[tuple[int, int], np.ndarray] = {PANEL_SIZE: self._panel_mask}

    def draw(
        self,
        image: np.ndarray,
        result: DetectionResult | None,
        status: HudStatus,
        effects: Callable[[np.ndarray], None] | None = None,
        compare: DetectionResult | None = None,
    ) -> np.ndarray:
        """Render one frame in place and return it. `result` is None if nothing was detected.

        `effects` draws between the hand and the panel, so it covers one but not the other.
        `compare` is the second backend's result on the same frame, drawn under the first.
        """
        if compare is not None:
            for hand in compare.hands:
                self._draw_hand(image, hand, COLOR_COMPARE, COLOR_COMPARE, anchor=False)
            for box in compare.boxes:
                _draw_box(image, box, COLOR_COMPARE)
        hands = result.hands if result is not None else ()
        for hand in hands:
            self._draw_hand(image, hand)
        for box in result.boxes if result is not None else ():
            _draw_box(image, box, COLOR_BOX)
        # The state machine only follows the first hand, so that one gets the ring.
        if hands and status.pinch is not PinchFeedback.NONE:
            self._draw_pinch_ring(image, hands[0], status.pinch)
        if effects is not None:
            effects(image)
        self._draw_panel(image, status)
        if status.compare:
            self._draw_compare_table(image, status.compare)
        # Last, because the open list covers whatever is below it.
        if status.model is not None and status.model.is_open:
            self._draw_menu_list(image, status.model)
        return image

    def _draw_hand(
        self,
        image: np.ndarray,
        hand: Hand,
        bone: tuple[int, int, int] = COLOR_BONE,
        joint: tuple[int, int, int] = COLOR_JOINT,
        anchor: bool = True,
    ) -> None:
        points = _to_pixels(hand.landmarks, image)
        for start, end in HAND_CONNECTIONS:
            if points[start] is not None and points[end] is not None:
                cv2.line(image, points[start], points[end], bone, 2, cv2.LINE_AA)
        for point in points:
            if point is not None:
                cv2.circle(image, point, 3, joint, -1, cv2.LINE_AA)
        center = points[HandLandmark.INDEX_FINGER_MCP]
        if anchor and center is not None:
            cv2.circle(image, center, 7, COLOR_ANCHOR, -1, cv2.LINE_AA)
            cv2.circle(image, center, 10, COLOR_ANCHOR, 1, cv2.LINE_AA)

    def _draw_pinch_ring(self, image: np.ndarray, hand: Hand, pinch: PinchFeedback) -> None:
        points = _to_pixels(hand.landmarks, image)
        finger = (
            HandLandmark.MIDDLE_FINGER_TIP
            if pinch is PinchFeedback.RIGHT_CLICK
            else HandLandmark.INDEX_FINGER_TIP
        )
        thumb, tip = points[HandLandmark.THUMB_TIP], points[finger]
        if thumb is None or tip is None:
            return
        center = ((thumb[0] + tip[0]) // 2, (thumb[1] + tip[1]) // 2)
        radius = max(round(math.dist(thumb, tip) / 2) + 10, 14)
        cv2.circle(image, center, radius, RING_COLORS[pinch], 3, cv2.LINE_AA)

    def _draw_panel(self, image: np.ndarray, status: HudStatus) -> None:
        info = _info_lines(status)
        shift = _panel_shift(status, len(info))
        self._blend(image, PANEL_ORIGIN, self._mask((PANEL_SIZE[0], PANEL_SIZE[1] + shift)))
        x, y = PANEL_ORIGIN
        left = x + 14
        mode_color = MODE_COLORS.get(status.mode, COLOR_TEXT)
        cv2.circle(image, (left + 5, y + 21), 5, mode_color, -1, cv2.LINE_AA)
        _text(image, status.mode, (left + 18, y + 28), mode_color, 0.62, 2)
        _text(image, f"{status.fps:.1f} FPS", (x + PANEL_SIZE[0] - 90, y + 27), COLOR_TEXT, 0.45)

        top = y + 36
        if status.model is not None:
            self._draw_menu_header(image, status.model)
            top += MODEL_BLOCK_HEIGHT
        for text, color in info:
            _text(image, _fit(text, PANEL_SIZE[0] - 28, 0.4), (left, top + 12), color, 0.4)
            top += INFO_LINE_HEIGHT
        y += shift

        self._draw_row(image, "STATE", status.state, y + 54)
        if status.classifier is not None:
            right = x + PANEL_SIZE[0] - 14
            origin = (right - _width(status.classifier, 0.36), y + 76)
            _text(image, status.classifier, origin, COLOR_LABEL, 0.36)
        self._draw_row(image, "POSE", status.pose, y + 76)
        latency = f"p50 {_format_ms(status.p50_ms)}  p95 {_format_ms(status.p95_ms)} ms"
        self._draw_row(image, "LATENCY", latency, y + 98)
        self._draw_row(image, "ACTION", status.last_action or "-", y + 120)

        pill_y = y + 132
        next_x = _pill(image, "CLUTCH", (left, pill_y), COLOR_CLUTCH if status.clutch else None)
        next_x = _pill(image, "FREEZE", (next_x + 8, pill_y), COLOR_FROZEN if status.frozen else None)
        if status.mode_progress > 0:
            self._draw_mode_progress(image, status, next_x + 12, pill_y)

    def _draw_mode_progress(self, image: np.ndarray, status: HudStatus, left: int, y: int) -> None:
        color = MODE_COLORS.get(status.next_mode, COLOR_TEXT)
        _text(image, f"> {status.next_mode}", (left, y + 8), color, 0.38)
        width = PANEL_ORIGIN[0] + PANEL_SIZE[0] - 14 - left
        height = 6
        _capsule(image, (left, y + 12), width, height, COLOR_PILL_OFF)
        filled = round(width * min(status.mode_progress, 1.0))
        _capsule(image, (left, y + 12), max(filled, height), height, color)

    def _draw_row(self, image: np.ndarray, label: str, value: str, y: int) -> None:
        left = PANEL_ORIGIN[0] + 14
        _text(image, label, (left, y), COLOR_LABEL, 0.4)
        _text(image, value, (left + 74, y), COLOR_TEXT, 0.45)

    def _draw_menu_header(self, image: np.ndarray, menu: ModelMenu) -> None:
        rect = model_menu_layout(len(menu.items)).header
        cv2.rectangle(image, (rect.x, rect.y), (rect.right - 1, rect.bottom - 1), COLOR_BUTTON, -1)
        cv2.rectangle(image, (rect.x, rect.y), (rect.right - 1, rect.bottom - 1), COLOR_PILL_OFF, 1)
        baseline = rect.y + 15
        _text(image, "MODEL", (rect.x + 8, baseline), COLOR_LABEL, 0.36)
        right = rect.right - 24
        if any(item.compare for item in menu.items):
            # The same lit tag as the compared row's "VS" zone in the open list.
            tag = Rect(right - VERSUS_WIDTH + 8, rect.y, VERSUS_WIDTH - 8, rect.height)
            self._draw_versus(image, tag, lit=True, enabled=True)
            right = tag.x
        label_left = rect.x + 58
        label = _fit(menu.label, right - label_left - 4, 0.42)
        _text(image, label, (label_left, baseline), COLOR_TEXT, 0.42)
        _caret(image, (rect.right - 13, rect.y + rect.height // 2), up=menu.is_open)

    def _draw_menu_list(self, image: np.ndarray, menu: ModelMenu) -> None:
        layout = model_menu_layout(len(menu.items))
        if not layout.rows:
            return
        for item, row, versus in zip(menu.items, layout.rows, layout.versus, strict=True):
            fill = COLOR_MENU_ACTIVE if item.active else COLOR_MENU
            cv2.rectangle(image, (row.x, row.y), (row.right - 1, row.bottom - 1), fill, -1)
            bottom = row.bottom - 1
            cv2.line(image, (row.x, bottom), (row.right - 1, bottom), COLOR_PANEL, 1)
            middle, baseline = row.y + row.height // 2, row.y + 15
            if item.active:
                cv2.circle(image, (row.x + 10, middle), 4, COLOR_ACTIVE_MARK, -1, cv2.LINE_AA)
            else:
                cv2.circle(image, (row.x + 10, middle), 4, COLOR_DISABLED, 1, cv2.LINE_AA)
            tag = item.kind if item.available else "no model file"
            tag_x = versus.x - 6 - _width(tag, 0.35)
            tag_color = COLOR_LABEL if item.available else COLOR_NOTICE
            _text(image, tag, (tag_x, baseline), tag_color, 0.35)
            label_color = COLOR_TEXT if item.available else COLOR_DISABLED
            label = _fit(item.label, tag_x - row.x - 26, 0.4)
            _text(image, label, (row.x + 20, baseline), label_color, 0.4)
            self._draw_versus(image, versus, item.compare, item.available and not item.active)
        first, last = layout.rows[0], layout.rows[-1]
        outline = (last.right - 1, last.bottom - 1)
        cv2.rectangle(image, (first.x, first.y), outline, COLOR_PILL_OFF, 1)

    def _draw_versus(self, image: np.ndarray, zone: Rect, lit: bool, enabled: bool) -> None:
        x0, y0 = zone.x + 4, zone.y + 3
        x1, y1 = zone.right - 5, zone.bottom - 4
        text_x = x0 + (x1 - x0 - _width("VS", 0.36)) // 2
        if lit:
            cv2.rectangle(image, (x0, y0), (x1, y1), COLOR_COMPARE, -1)
            _text(image, "VS", (text_x, zone.y + 15), (20, 20, 20), 0.36)
        elif enabled:
            cv2.rectangle(image, (x0, y0), (x1, y1), COLOR_LABEL, 1)
            _text(image, "VS", (text_x, zone.y + 15), COLOR_LABEL, 0.36)
        else:
            _text(image, "VS", (text_x, zone.y + 15), COLOR_PILL_OFF, 0.36)

    def _draw_compare_table(self, image: np.ndarray, rows: Sequence[CompareRow]) -> None:
        height = 10 + TABLE_ROW_HEIGHT * (len(rows) + 1)
        x, y = TABLE_MARGIN, image.shape[0] - TABLE_MARGIN - height
        self._blend(image, (x, y), self._mask((TABLE_WIDTH, height), TABLE_RADIUS))
        baseline = y + 17
        for title, column in TABLE_COLUMNS:
            _text(image, title, (x + column, baseline), COLOR_LABEL, 0.36)
        # The swatch is the legend: the color each backend's joints and boxes are drawn in.
        for index, row in enumerate(rows):
            baseline += TABLE_ROW_HEIGHT
            color = COLOR_JOINT if index == 0 else COLOR_COMPARE
            cv2.line(image, (x + 10, baseline - 4), (x + 24, baseline - 4), color, 3, cv2.LINE_AA)
            cells = (
                (_fit(row.label, TABLE_COLUMNS[1][1] - TABLE_COLUMNS[0][1] - 8, 0.4), 0),
                (_format_ms(row.p50_ms), 1),
                (_format_ms(row.p95_ms), 2),
                (str(row.hands), 3),
                (_fit(row.pose, TABLE_WIDTH - TABLE_COLUMNS[4][1] - 8, 0.4), 4),
            )
            for text, column in cells:
                _text(image, text, (x + TABLE_COLUMNS[column][1], baseline), COLOR_TEXT, 0.4)

    def _mask(self, size: tuple[int, int], radius: int = PANEL_RADIUS) -> np.ndarray:
        # A handful of sizes occur, so each mask is built once.
        mask = self._masks.get(size)
        if mask is None:
            mask = self._masks[size] = _rounded_mask(size, radius)
        return mask

    def _blend(self, image: np.ndarray, origin: tuple[int, int], mask: np.ndarray) -> None:
        # Only the masked box's pixels are touched, which is what keeps this cheap per frame.
        x, y = origin
        height, width = mask.shape
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + width, image.shape[1]), min(y + height, image.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        roi = image[y0:y1, x0:x1]
        alpha = mask[y0 - y : y1 - y, x0 - x : x1 - x, np.newaxis] * PANEL_OPACITY
        roi[:] = (roi * (1.0 - alpha) + np.array(COLOR_PANEL) * alpha).astype(np.uint8)


def _to_pixels(
    landmarks: Sequence[Landmark], image: np.ndarray
) -> list[tuple[int, int] | None]:
    height, width = image.shape[:2]
    return [
        (round(p.x * width), round(p.y * height))
        if math.isfinite(p.x) and math.isfinite(p.y)
        else None
        for p in landmarks
    ]


def _rounded_mask(size: tuple[int, int], radius: int) -> np.ndarray:
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    for corner in (
        (radius, radius),
        (width - radius - 1, radius),
        (radius, height - radius - 1),
        (width - radius - 1, height - radius - 1),
    ):
        cv2.circle(mask, corner, radius, 255, -1, cv2.LINE_AA)
    return mask.astype(np.float32) / 255.0


def _info_lines(status: HudStatus) -> list[tuple[str, tuple[int, int, int]]]:
    lines = []
    if status.model is not None and status.model.note:
        lines.append((status.model.note, COLOR_NOTE))
    lines.extend((notice, COLOR_NOTICE) for notice in status.notices)
    return lines


def _panel_shift(status: HudStatus, info_lines: int) -> int:
    """How far the panel's rows move down for the model header and the info lines."""
    model = MODEL_BLOCK_HEIGHT if status.model is not None else 0
    return model + INFO_LINE_HEIGHT * info_lines


def _draw_box(image: np.ndarray, box: HandBox, color: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    left, top = box.x * width, box.y * height
    edges = (left, top, left + box.width * width, top + box.height * height)
    if not all(math.isfinite(edge) for edge in edges):
        return
    # Clamped, because OpenCV takes 32-bit coordinates and a wild box must not raise.
    limit = 4 * max(width, height)
    x0, y0, x1, y1 = (round(min(max(edge, -limit), limit)) for edge in edges)
    cv2.rectangle(image, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    caption = f"{box.score:.2f}" if box.label is None else f"{box.label} {box.score:.2f}"
    _text(image, caption, (x0 + 2, max(y0 - 5, 12)), color, 0.42)


def _caret(image: np.ndarray, center: tuple[int, int], up: bool) -> None:
    x, y = center
    tip = -3 if up else 3
    points = np.array([(x - 5, y - tip), (x + 5, y - tip), (x, y + tip)], np.int32)
    cv2.fillConvexPoly(image, points, COLOR_TEXT, cv2.LINE_AA)


def _ascii(text: str) -> str:
    return text if text.isascii() else text.encode("ascii", "replace").decode("ascii")


@lru_cache(maxsize=1024)
def _width(text: str, scale: float) -> int:
    (width, _), _ = cv2.getTextSize(_ascii(text), _FONT, scale, 1)
    return width


@lru_cache(maxsize=256)
def _fit(text: str, max_width: int, scale: float) -> str:
    """`text` in ASCII, cut short with "..." if it is wider than `max_width` pixels."""
    text = _ascii(text)
    if _width(text, scale) <= max_width:
        return text
    while text and _width(text + "...", scale) > max_width:
        text = text[:-1]
    return text + "..."


def _format_ms(value: float | None) -> str:
    return "--" if value is None else f"{value:.1f}"


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
    thickness: int = 1,
) -> None:
    cv2.putText(image, _ascii(text), origin, _FONT, scale, color, thickness, cv2.LINE_AA)


def _capsule(
    image: np.ndarray,
    origin: tuple[int, int],
    width: int,
    height: int,
    color: tuple[int, int, int],
) -> None:
    x, y = origin
    radius = height // 2
    cv2.rectangle(image, (x + radius, y), (x + width - radius, y + height), color, -1, cv2.LINE_AA)
    cv2.circle(image, (x + radius, y + radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(image, (x + width - radius, y + radius), radius, color, -1, cv2.LINE_AA)


def _pill(
    image: np.ndarray,
    label: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] | None,
) -> int:
    """Draw an indicator, lit if `color` is given, and return the x of its right edge."""
    x, y = origin
    (text_width, _), _ = cv2.getTextSize(label, _FONT, 0.38, 1)
    width = text_width + 20
    _capsule(image, origin, width, 18, COLOR_PILL_OFF if color is None else color)
    text_color = COLOR_LABEL if color is None else (20, 20, 20)
    _text(image, label, (x + 10, y + 13), text_color, 0.38)
    return x + width
