"""The recorder's window: the camera preview, a bilingual prompt panel and the key legend.

    +--------------------------+---------------------------+
    | camera preview           | 12/48  normal  s01  ...   |
    | (phase border, banner,   | GET READY / HAZIRLAN    3 |
    |  swipe arrow)            | NEXT / SIRADAKİ:          |
    |                          | PINCH                     |
    +--------------------------+ ÇİMDİK                    |
    | keys, English            | how (EN), how (TR)        |
    | keys, Turkish            | [progress bar]  next hint |
    +--------------------------+---------------------------+

OpenCV's Hershey fonts have no ç ş ğ ı İ, so text is drawn with Pillow. Everything static
is drawn once per screen state and cached as a BGR array; a frame only copies it and draws
the countdown, the progress bar and the info line (ASCII) with OpenCV.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks.clips.protocol import IDLE, SWIPE, PlannedSegment

PANEL_WIDTH = 600
PANEL_HEIGHT = 580  # Canvas height for a preview up to 480 px: fits a 13" MacBook screen.
LEGEND_HEIGHT = 84  # Below the preview.
MAX_PREVIEW_HEIGHT = 480  # Larger camera frames are shown scaled down.
MARGIN = 18
INFO_HEIGHT = 30
BAR_HEIGHT = 16

FONT_FILES = {  # (path, index in a collection), first usable wins.
    "regular": (
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
        ("/Library/Fonts/Arial Unicode.ttf", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ),
    "bold": (
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 1),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
    ),
}
TURKISH_LETTERS = "çşğıİöüÇŞĞÖÜ"

# BGR, as OpenCV draws; Pillow gets them reversed.
WHITE = (240, 240, 240)
GREY = (165, 165, 165)
DIM = (110, 110, 110)
TURKISH = (150, 230, 255)  # Warm yellow: every Turkish line, so the eye finds its language.
PANEL_BG = (28, 24, 22)
BOX_BG = (52, 44, 40)


class Phase(Enum):
    CUE = auto()
    ACTIVE = auto()
    RELEASE = auto()
    REVIEW = auto()
    PAUSED = auto()
    CONFIRM_ABORT = auto()
    DONE = auto()


PHASE_COLORS = {  # BGR
    Phase.CUE: (0, 190, 255),
    Phase.ACTIVE: (60, 210, 60),
    Phase.RELEASE: (170, 170, 170),
    Phase.REVIEW: (230, 170, 90),
    Phase.PAUSED: (230, 160, 60),
    Phase.CONFIRM_ABORT: (70, 70, 235),
    Phase.DONE: (200, 200, 200),
}
ARROWS = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}


@dataclass(frozen=True)
class View:
    """What the window shows for one frame."""

    phase: Phase
    segment: PlannedSegment | None  # Running, or under review.
    number: int  # 1-based position of the segment in the script.
    total: int
    phase_left_s: float
    progress: float  # Fraction of the current phase done.
    upcoming: PlannedSegment | None = None  # The segment after this one.
    reviewing: bool = False  # Paused or confirming from the review screen.
    keys_locked: bool = False  # Typing distractor: keys other than Esc are ignored.


@dataclass(frozen=True)
class _Text:
    text: str
    role: str  # "regular" or "bold".
    size: int
    color: tuple[int, int, int]
    gap: int = 4  # Space above, px at scale 1.


@dataclass(frozen=True)
class _Slot:
    name: str  # Where a dynamic element goes: "bar".
    height: int


@dataclass(frozen=True)
class _Rule:
    """A divider, with the next hint's background box below it until the end."""


@dataclass(frozen=True)
class Panel:
    image: np.ndarray  # BGR, PANEL_WIDTH wide.
    slots: dict[str, int]  # Slot name -> y.
    overflow: bool  # True if the text did not fit even at the smallest scale.


def canvas_size(width: int, height: int) -> tuple[int, int]:
    """(width, height) of the window for a camera frame of this size."""
    preview_w, preview_h = preview_size(width, height)
    return preview_w + PANEL_WIDTH, max(preview_h + LEGEND_HEIGHT, PANEL_HEIGHT)


def preview_size(width: int, height: int) -> tuple[int, int]:
    if height <= MAX_PREVIEW_HEIGHT:
        return width, height
    return round(width * MAX_PREVIEW_HEIGHT / height), MAX_PREVIEW_HEIGHT


def render(image: np.ndarray, view: View, info: str = "") -> np.ndarray:
    """The preview, the prompt panel and the key legend on a new canvas; `image` is untouched."""
    height, width = image.shape[:2]
    preview_w, preview_h = preview_size(width, height)
    canvas_w, canvas_h = canvas_size(width, height)
    canvas = np.zeros((canvas_h, canvas_w, 3), np.uint8)
    if (preview_w, preview_h) == (width, height):
        canvas[:height, :width] = image
    else:
        canvas[:preview_h, :preview_w] = cv2.resize(image, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
    color = PHASE_COLORS[view.phase]
    cv2.rectangle(canvas, (0, 0), (preview_w - 1, preview_h - 1), color, 6)
    segment = view.segment
    if segment is not None and segment.kind == SWIPE and view.phase in (Phase.CUE, Phase.ACTIVE):
        dx, dy = ARROWS[segment.target]
        center = (preview_w // 2, preview_h // 2)
        tip = (center[0] + dx * preview_w // 4, center[1] + dy * preview_h // 4)
        cv2.arrowedLine(canvas, center, tip, color, 8, tipLength=0.25)
    _paste(canvas, _banner(*_banner_text(view), color), 10, 10, preview_w - 10, preview_h - 10)
    legend = _legend(view.phase, view.keys_locked, preview_w)
    _paste(canvas, legend, 0, canvas_h - LEGEND_HEIGHT, preview_w, canvas_h)

    panel = build_panel(view, canvas_h)
    canvas[:, preview_w:] = panel.image
    left = preview_w + MARGIN
    right = canvas_w - MARGIN
    cv2.putText(canvas, info, (left, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1, cv2.LINE_AA)
    if view.phase in (Phase.CUE, Phase.ACTIVE, Phase.RELEASE, Phase.REVIEW):
        seconds = str(max(math.ceil(view.phase_left_s), 1))
        (text_w, _), _ = cv2.getTextSize(seconds, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
        cv2.putText(canvas, seconds, (right - text_w, INFO_HEIGHT + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4, cv2.LINE_AA)
    bar = panel.slots.get("bar")
    if bar is not None:
        cv2.rectangle(canvas, (left, bar), (right, bar + BAR_HEIGHT), (70, 70, 70), -1)
        filled = int((right - left) * min(max(view.progress, 0.0), 1.0))
        if filled > 0:
            cv2.rectangle(canvas, (left, bar), (left + filled, bar + BAR_HEIGHT), color, -1)
    return canvas


def build_panel(view: View, height: int) -> Panel:
    """The static part of the prompt panel for this screen state, cached."""
    return _panel(_panel_key(view), height)


def _panel_key(view: View) -> tuple:
    # Everything the static panel depends on; time-varying fields are left out.
    return (view.phase, view.segment, view.upcoming, view.reviewing, view.keys_locked)


@lru_cache(maxsize=64)
def _panel(key: tuple, height: int) -> Panel:
    phase, segment, upcoming, reviewing, keys_locked = key
    color = PHASE_COLORS[phase]
    items = _panel_items(phase, segment, upcoming, reviewing, keys_locked, color)
    return _draw_panel(items, PANEL_WIDTH, height)


def _panel_items(
    phase: Phase,
    segment: PlannedSegment | None,
    upcoming: PlannedSegment | None,
    reviewing: bool,
    keys_locked: bool,
    color: tuple[int, int, int],
) -> list[_Text | _Slot | _Rule]:
    if phase is Phase.DONE:
        return [
            _Text("ALL DONE", "bold", 44, color, 20),
            _Text("BİTTİ", "bold", 32, TURKISH),
            _Text("Saving the take...", "regular", 22, WHITE, 16),
            _Text("Kayıt kaydediliyor...", "regular", 22, TURKISH),
        ]
    prompt = segment.prompt
    if phase is Phase.CONFIRM_ABORT:
        return [
            _Text("DISCARD THIS TAKE?", "bold", 38, color, 20),
            _Text("KAYIT SİLİNSİN Mİ?", "bold", 30, TURKISH),
            _Text("q or Esc again: discard everything, nothing is saved.", "regular", 21, WHITE, 16),
            _Text("Tekrar q veya Esc: her şey silinir, hiçbir şey kaydedilmez.", "regular", 21, TURKISH),
            _Text("Any other key: go on.", "regular", 21, WHITE, 14),
            _Text("Başka bir tuş: devam.", "regular", 21, TURKISH),
        ]
    if phase is Phase.PAUSED:
        if reviewing:
            then, then_tr = f"Then the review of {prompt.title} again.", f"Sonra {prompt.title_tr} kontrolü yeniden."
        else:
            then, then_tr = f"{prompt.title} starts over.", f"{prompt.title_tr} baştan başlar."
        return [
            _Text("PAUSED", "bold", 40, color, 20),
            _Text("DURAKLATILDI", "bold", 30, TURKISH),
            _Text("p or space: continue.", "regular", 22, WHITE, 16),
            _Text("p veya boşluk: devam.", "regular", 22, TURKISH),
            _Text(then, "regular", 22, WHITE, 14),
            _Text(then_tr, "regular", 22, TURKISH),
        ]
    if phase is Phase.REVIEW:
        items: list[_Text | _Slot | _Rule] = [
            _Text("DONE - KEEP IT?", "bold", 26, color, 6),
            _Text("TAMAM - SAKLANSIN MI?", "bold", 22, TURKISH, 2),
            _Text(f"{prompt.title}  ·  {prompt.title_tr}", "bold", 28, WHITE, 10),
            _Text("r   Retry this one  ·  Tekrar", "bold", 21, WHITE, 10),
            _Text("b   Back: redo the previous one too  ·  Geri: öncekini de tekrarla", "bold", 21, WHITE),
            _Text("s   Skip it, not saved  ·  Atla, kaydedilmez", "bold", 21, WHITE),
            _Text("space   Continue now  ·  Hemen devam", "bold", 21, WHITE),
            _Text("p   Pause  ·  Duraklat", "bold", 21, WHITE),
            _Text("q   Quit  ·  Çık", "bold", 21, WHITE),
            _Text("Continues by itself when the bar is full.  ·  Çubuk dolunca kendiliğinden devam eder.", "regular", 18, GREY, 8),
            _Slot("bar", BAR_HEIGHT + 6),
        ]
        return items + _next_hint(upcoming)
    if phase is Phase.CUE:
        return [
            _Text("GET READY  ·  HAZIRLAN", "bold", 26, color, 6),
            _Text("NEXT / SIRADAKİ:", "regular", 19, GREY, 6),
            *_prompt_lines(prompt, 44, 32, 22),
            _Slot("bar", BAR_HEIGHT + 8),
            _Text("Hands down until GO.  ·  BAŞLA yazana kadar eller aşağıda.", "bold", 20, color, 4),
        ]
    idle = segment.kind in IDLE
    if phase is Phase.ACTIVE:
        header = ("RELAX  ·  RAHATLA" if segment.kind == "rest" else "NOW  ·  ŞİMDİ") if idle else "GO!  ·  BAŞLA!"
    else:
        header = "LOWER YOUR HANDS  ·  ELLERİNİ İNDİR"
    items = [_Text(header, "bold", 26 if idle or phase is Phase.RELEASE else 30, color, 6)]
    if phase is Phase.ACTIVE:
        items += _prompt_lines(prompt, 44 if not idle else 36, 32 if not idle else 26, 22 if not idle else 20)
    else:
        items += [_Text(f"{prompt.title}  ·  {prompt.title_tr}", "bold", 28, WHITE, 10)]
    items.append(_Slot("bar", BAR_HEIGHT + 8))
    if keys_locked:
        items.append(_Text("Keys are off while you type; Esc still works.  ·  Tuşlar kapalı; Esc çalışır.", "bold", 18, color))
    if idle:
        items += _next_hint(upcoming)
    return items


def _prompt_lines(prompt, title_size: int, title_tr_size: int, how_size: int) -> list[_Text]:
    return [
        _Text(prompt.title, "bold", title_size, WHITE, 2),
        _Text(prompt.title_tr, "bold", title_tr_size, TURKISH, 0),
        _Text(prompt.how, "regular", how_size, WHITE, 8),
        _Text(prompt.how_tr, "regular", how_size, TURKISH, 6),
    ]


def _next_hint(upcoming: PlannedSegment | None) -> list[_Text | _Rule]:
    if upcoming is None:
        return [_Rule(), _Text("NEXT / SIRADAKİ:  the end of the take  ·  kaydın sonu", "regular", 18, GREY, 10)]
    prompt = upcoming.prompt
    return [
        _Rule(),
        _Text("NEXT / SIRADAKİ:", "regular", 18, GREY, 10),
        _Text(f"{prompt.title}  ·  {prompt.title_tr}", "bold", 26, WHITE, 2),
        _Text(prompt.how, "regular", 18, WHITE, 4),
        _Text(prompt.how_tr, "regular", 18, TURKISH, 2),
    ]


SCALES = (1.0, 0.92, 0.85, 0.78, 0.72, 0.66, 0.6)


def _draw_panel(items: Sequence[_Text | _Slot | _Rule], width: int, height: int) -> Panel:
    top, bottom = INFO_HEIGHT + 6, height - 12
    usable = width - 2 * MARGIN
    for scale in SCALES:
        laid, end = _lay_out(items, usable, top, scale)
        if end <= bottom:
            break
    overflow = end > bottom
    image = Image.new("RGB", (width, height), _rgb(PANEL_BG))
    draw = ImageDraw.Draw(image)
    slots: dict[str, int] = {}
    for kind, y, payload in laid:
        if kind == "rule":
            draw.rectangle((MARGIN - 8, y, width - MARGIN + 8, height - 6), fill=_rgb(BOX_BG))
        elif kind == "slot":
            slots[payload] = y
        else:
            line, font, color = payload
            draw.text((MARGIN, y), line, font=font, fill=_rgb(color))
    return Panel(np.ascontiguousarray(np.asarray(image)[:, :, ::-1]), slots, overflow)


def _lay_out(items: Sequence[_Text | _Slot | _Rule], width: int, top: int, scale: float) -> tuple[list, int]:
    """Place `items` from `top` down at `scale`; return (placed items, y below the last)."""
    laid: list[tuple[str, int, object]] = []
    y = top
    for item in items:
        if isinstance(item, _Rule):
            y += round(6 * scale)
            laid.append(("rule", y, None))
            continue
        if isinstance(item, _Slot):
            y += round(6 * scale)
            laid.append(("slot", y, item.name))
            y += item.height
            continue
        font = _font(item.role, max(round(item.size * scale), 9))
        y += round(item.gap * scale)
        line_height = round(font.size * 1.22)
        for line in wrap(item.text, font, width):
            laid.append(("text", y, (line, font, item.color)))
            y += line_height
    return laid, y


def wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Greedy word wrap to `width` px. A word wider than `width` gets a line of its own."""
    lines: list[str] = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and font.getlength(candidate) <= width:
            lines[-1] = candidate
        else:
            lines.append(word)
    return lines


def _banner_text(view: View) -> tuple[str, str]:
    phase, segment = view.phase, view.segment
    if phase is Phase.ACTIVE and segment is not None and segment.kind in IDLE:
        return ("RELAX", "RAHATLA") if segment.kind == "rest" else ("NOW", "ŞİMDİ")
    return {
        Phase.CUE: ("GET READY", "HAZIRLAN"),
        Phase.ACTIVE: ("GO!", "BAŞLA!"),
        Phase.RELEASE: ("LOWER", "İNDİR"),
        Phase.REVIEW: ("REVIEW", "KONTROL"),
        Phase.PAUSED: ("PAUSED", "DURAKLATILDI"),
        Phase.CONFIRM_ABORT: ("DISCARD?", "SİLİNSİN Mİ?"),
        Phase.DONE: ("DONE", "BİTTİ"),
    }[phase]


@lru_cache(maxsize=32)
def _banner(text: str, text_tr: str, color: tuple[int, int, int]) -> np.ndarray:
    font = _font("bold", 26)
    label = f"{text}  ·  {text_tr}"
    width = round(font.getlength(label)) + 24
    image = Image.new("RGB", (width, 40), (0, 0, 0))
    ImageDraw.Draw(image).text((12, 5), label, font=font, fill=_rgb(color))
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


LEGENDS = {
    "segment": (
        "r restart   b back (redo previous)   s skip   p / space pause   q quit",
        "r baştan   b geri (öncekini de)   s atla   p / boşluk duraklat   q çık",
    ),
    "review": (
        "r retry   b back   s skip   space continue   p pause   q quit",
        "r tekrar   b geri   s atla   boşluk devam   p duraklat   q çık",
    ),
    "paused": ("p or space: continue   q quit", "p veya boşluk: devam   q çık"),
    "confirm": ("q or Esc: discard the take   any other key: go on", "q veya Esc: kaydı sil   başka tuş: devam"),
    "locked": ("Keys are off while you type. Esc twice: discard the take.", "Yazarken tuşlar kapalı. İki kez Esc: kaydı sil."),
    "done": ("Saving...", "Kaydediliyor..."),
}


def _legend_name(phase: Phase, keys_locked: bool) -> str:
    if phase is Phase.DONE:
        return "done"
    if phase is Phase.CONFIRM_ABORT:
        return "confirm"
    if phase is Phase.PAUSED:
        return "paused"
    if keys_locked:
        return "locked"
    return "review" if phase is Phase.REVIEW else "segment"


def _legend(phase: Phase, keys_locked: bool, width: int) -> np.ndarray:
    return _legend_image(_legend_name(phase, keys_locked), width)


@lru_cache(maxsize=32)
def _legend_image(name: str, width: int) -> np.ndarray:
    english, turkish = LEGENDS[name]
    image = Image.new("RGB", (max(width, 1), LEGEND_HEIGHT), _rgb(PANEL_BG))
    draw = ImageDraw.Draw(image)
    size = 19
    font = _font("regular", size)
    while size > 10 and max(font.getlength(english), font.getlength(turkish)) > width - 24:
        size -= 1
        font = _font("regular", size)
    draw.text((12, 12), english, font=font, fill=_rgb(WHITE))
    draw.text((12, 14 + round(size * 1.35)), turkish, font=font, fill=_rgb(TURKISH))
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def _paste(canvas: np.ndarray, patch: np.ndarray, x: int, y: int, max_x: int, max_y: int) -> None:
    """Copy `patch` to (x, y), clipped to the box up to (max_x, max_y)."""
    height = min(patch.shape[0], max_y - y)
    width = min(patch.shape[1], max_x - x)
    if height > 0 and width > 0:
        canvas[y : y + height, x : x + width] = patch[:height, :width]


@lru_cache(maxsize=None)
def font_path(role: str) -> tuple[str, int] | None:
    """The first installed font for `role` that draws every Turkish letter, or None."""
    for path, index in FONT_FILES[role]:
        if not Path(path).is_file():
            continue
        try:
            font = ImageFont.truetype(path, 24, index=index)
        except OSError:
            continue
        if draws_turkish(font):
            return path, index
    return None


def draws_turkish(font: ImageFont.FreeTypeFont) -> bool:
    """True if no Turkish letter comes out as the font's missing-glyph box."""
    missing = _glyph(font, "\ue000")  # A private-use code point: no font draws it.
    return all(_glyph(font, letter) != missing for letter in TURKISH_LETTERS)


def _glyph(font: ImageFont.FreeTypeFont, text: str) -> bytes:
    image = Image.new("L", (64, 64))
    ImageDraw.Draw(image).text((8, 8), text, font=font, fill=255)
    return image.tobytes()


@lru_cache(maxsize=None)
def _font(role: str, size: int) -> ImageFont.FreeTypeFont:
    found = font_path(role)
    if found is None:
        # Pillow's own font draws Latin only; Turkish letters will show as boxes.
        return ImageFont.load_default(size)
    return ImageFont.truetype(found[0], size, index=found[1])


def _rgb(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return bgr[2], bgr[1], bgr[0]
