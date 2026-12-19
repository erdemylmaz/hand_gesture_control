"""The HUD's model menu: what it shows, where its parts are, and what a click hits.

OpenCV has no widgets, so the HUD draws the menu and the app hit-tests clicks against
the same layout. Both come from `menu_layout`, a pure function of the panel's position
and the number of models, which keeps drawing and clicking in agreement.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

HEADER_INSET = (14, 36)  # The header's top left, from the panel's top left.
HEADER_HEIGHT = 22
ROW_HEIGHT = 22
VERSUS_WIDTH = 38


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    def contains(self, x: int, y: int) -> bool:
        # Half-open, so that neighbouring rows never both claim a pixel.
        return self.x <= x < self.right and self.y <= y < self.bottom


@dataclass(frozen=True)
class MenuItem:
    name: str
    label: str
    kind: str  # A `BackendKind` value.
    available: bool
    active: bool = False
    compare: bool = False


@dataclass(frozen=True)
class ModelMenu:
    label: str  # The active model, shown on the header.
    items: tuple[MenuItem, ...] = ()
    is_open: bool = False
    note: str | None = None  # Why frames go to another model, e.g. "-> MediaPipe in MOUSE".


@dataclass(frozen=True)
class MenuLayout:
    header: Rect
    rows: tuple[Rect, ...]
    versus: tuple[Rect, ...]  # The "VS" zone at the right end of each row.


class HitKind(Enum):
    HEADER = auto()  # Opens or closes the list.
    ROW = auto()  # Selects the row's model.
    VERSUS = auto()  # Toggles the row's model as the compare backend.


@dataclass(frozen=True)
class MenuHit:
    kind: HitKind
    index: int | None = None  # The row, for ROW and VERSUS.


def menu_layout(panel_origin: tuple[int, int], panel_width: int, row_count: int) -> MenuLayout:
    """Where the header sits inside the panel, and the list that drops down below it."""
    x = panel_origin[0] + HEADER_INSET[0]
    width = panel_width - 2 * HEADER_INSET[0]
    header = Rect(x, panel_origin[1] + HEADER_INSET[1], width, HEADER_HEIGHT)
    rows = tuple(
        Rect(x, header.bottom + index * ROW_HEIGHT, width, ROW_HEIGHT) for index in range(row_count)
    )
    versus = tuple(Rect(row.right - VERSUS_WIDTH, row.y, VERSUS_WIDTH, row.height) for row in rows)
    return MenuLayout(header, rows, versus)


def hit_test(layout: MenuLayout, x: int, y: int, is_open: bool) -> MenuHit | None:
    """What a click at image pixel (x, y) lands on. The rows only exist while the list is open."""
    if layout.header.contains(x, y):
        return MenuHit(HitKind.HEADER)
    if not is_open:
        return None
    for index, (row, versus) in enumerate(zip(layout.rows, layout.versus, strict=True)):
        if versus.contains(x, y):
            return MenuHit(HitKind.VERSUS, index)
        if row.contains(x, y):
            return MenuHit(HitKind.ROW, index)
    return None
