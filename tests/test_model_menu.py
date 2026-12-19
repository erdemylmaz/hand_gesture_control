import numpy as np
import pytest

from hand_factory import make_hand
from src.ui.hud import (
    COLOR_ACTIVE_MARK,
    COLOR_BOX,
    COLOR_BUTTON,
    COLOR_COMPARE,
    COLOR_JOINT,
    COLOR_NOTE,
    COLOR_NOTICE,
    PANEL_ORIGIN,
    PANEL_SIZE,
    TABLE_MARGIN,
    TABLE_WIDTH,
    CompareRow,
    HudStatus,
    HUDVisualizer,
    _fit,
    _width,
    model_menu_layout,
    panel_size,
)
from src.ui.model_menu import (
    HEADER_HEIGHT,
    ROW_HEIGHT,
    VERSUS_WIDTH,
    HitKind,
    MenuHit,
    MenuItem,
    ModelMenu,
    Rect,
    hit_test,
    menu_layout,
)
from src.vision.detector import DetectionResult, HandBox

WIDTH, HEIGHT = 640, 480
ITEMS = (
    MenuItem("mediapipe", "MediaPipe (API)", "api", True, active=True),
    MenuItem("joints", "Joints YOLO26n", "joints", True, compare=True),
    MenuItem("gestures", "Gestures YOLO26n", "gestures", True),
    MenuItem("missing", "Joints YOLO26s", "joints", False),
)
STATUS = HudStatus(mode="MOUSE", state="TRACKING", pose="POINTING", fps=30.0, p50_ms=20.0, p95_ms=30.0)


def with_(**fields):
    return HudStatus(**{**STATUS.__dict__, **fields})


def menu(is_open=False, note=None, items=ITEMS):
    return ModelMenu("MediaPipe (API)", items, is_open, note)


def blank(value=0):
    return np.full((HEIGHT, WIDTH, 3), value, np.uint8)


def draw(status, result=None, compare=None, image=None):
    return HUDVisualizer().draw(blank() if image is None else image, result, status, None, compare)


def has_color(image, color):
    return bool(np.any(np.all(image == np.array(color, np.uint8), axis=2)))


def near_color(image, color, tolerance=50):
    """For thin anti-aliased text, whose pixels never reach the exact color."""
    difference = np.abs(image.astype(int) - np.array(color))
    return bool(np.any(np.all(difference <= tolerance, axis=2)))


def region(image, rect):
    return image[rect.y : rect.bottom, rect.x : rect.right]


# Layout and hit-testing, pure


def test_rects_are_half_open():
    rect = Rect(10, 20, 30, 40)
    assert rect.contains(10, 20) and rect.contains(39, 59)
    assert not rect.contains(40, 20) and not rect.contains(10, 60) and not rect.contains(9, 20)


def test_header_sits_inside_the_panel_and_rows_drop_below_it():
    layout = menu_layout((12, 12), 320, 3)
    assert layout.header == Rect(26, 48, 292, HEADER_HEIGHT)
    assert [row.y for row in layout.rows] == [70, 70 + ROW_HEIGHT, 70 + 2 * ROW_HEIGHT]
    for row, versus in zip(layout.rows, layout.versus):
        assert (row.x, row.width) == (layout.header.x, layout.header.width)
        assert versus.right == row.right and versus.width == VERSUS_WIDTH
        assert (versus.y, versus.height) == (row.y, row.height)


def test_header_is_hit_whether_or_not_the_menu_is_open():
    layout = menu_layout((12, 12), 320, 3)
    for is_open in (False, True):
        assert hit_test(layout, 30, 50, is_open) == MenuHit(HitKind.HEADER)


def test_rows_only_exist_while_the_menu_is_open():
    layout = menu_layout((12, 12), 320, 3)
    x, y = layout.rows[1].x + 5, layout.rows[1].y + 5
    assert hit_test(layout, x, y, False) is None
    assert hit_test(layout, x, y, True) == MenuHit(HitKind.ROW, 1)


def test_the_versus_zone_is_its_own_target():
    layout = menu_layout((12, 12), 320, 3)
    zone = layout.versus[2]
    assert hit_test(layout, zone.x, zone.y, True) == MenuHit(HitKind.VERSUS, 2)
    assert hit_test(layout, zone.x - 1, zone.y, True) == MenuHit(HitKind.ROW, 2)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_row_boundaries_belong_to_exactly_one_row(index):
    layout = menu_layout((12, 12), 320, 3)
    row = layout.rows[index]
    assert hit_test(layout, row.x, row.y, True) == MenuHit(HitKind.ROW, index)
    assert hit_test(layout, row.x, row.bottom - 1, True) == MenuHit(HitKind.ROW, index)


def test_clicks_elsewhere_hit_nothing():
    layout = menu_layout((12, 12), 320, 3)
    for x, y in [(5, 5), (600, 400), (layout.header.right, layout.header.y), (30, layout.rows[-1].bottom)]:
        assert hit_test(layout, x, y, True) is None


def test_no_models_means_only_a_header():
    layout = menu_layout((12, 12), 320, 0)
    assert layout.rows == () and hit_test(layout, 30, 80, True) is None


def test_the_hud_and_hit_testing_share_one_layout():
    layout = model_menu_layout(len(ITEMS))
    assert layout == menu_layout(PANEL_ORIGIN, PANEL_SIZE[0], len(ITEMS))
    width, height = panel_size(with_(model=menu()))
    assert layout.header.x > PANEL_ORIGIN[0] and layout.header.right < PANEL_ORIGIN[0] + width
    assert layout.header.bottom < PANEL_ORIGIN[1] + height


# The panel with a model menu


def test_panel_grows_for_the_model_header_and_each_info_line():
    base = PANEL_SIZE[1]
    assert panel_size(STATUS) == PANEL_SIZE
    assert panel_size(with_(model=menu()))[1] == base + 26
    assert panel_size(with_(model=menu(note="-> MediaPipe in MOUSE")))[1] == base + 42
    assert panel_size(with_(model=menu(), notices=("a", "b")))[1] == base + 58
    assert panel_size(with_(notices=("a",)))[1] == base + 16  # Replay: no menu, still a notice.


def test_without_model_information_the_panel_is_unchanged():
    assert np.array_equal(draw(STATUS), draw(with_(model=None, notices=(), compare=())))


def outside(image, status):
    width, height = panel_size(status)
    masked = image.copy()
    masked[PANEL_ORIGIN[1] : PANEL_ORIGIN[1] + height, PANEL_ORIGIN[0] : PANEL_ORIGIN[0] + width] = 0
    return masked


@pytest.mark.parametrize(
    "status",
    [
        with_(model=menu()),
        with_(model=menu(note="-> MediaPipe (API) in MOUSE"), notices=("missing: no model file",)),
        with_(notices=("learned classifier: module missing",), classifier="rules"),
    ],
)
def test_a_closed_menu_and_its_lines_stay_inside_the_panel(status):
    image = draw(status)
    assert image.any() and not outside(image, status).any()


def test_header_shows_the_active_model_on_a_button():
    image = draw(with_(model=menu()))
    header = region(image, model_menu_layout(len(ITEMS)).header)
    assert has_color(header, COLOR_BUTTON)
    assert has_color(header, COLOR_COMPARE)  # "VS": a model is being compared.


def test_note_and_notices_have_their_colors():
    image = draw(with_(model=menu(note="-> MediaPipe (API) in MOUSE"), notices=("x: no model file",)))
    assert near_color(image, COLOR_NOTE) and near_color(image, COLOR_NOTICE)
    assert not near_color(draw(with_(model=menu())), COLOR_NOTICE)


def test_classifier_name_is_shown():
    assert not np.array_equal(draw(STATUS), draw(with_(classifier="learned")))
    assert not np.array_equal(draw(with_(classifier="rules")), draw(with_(classifier="learned")))


def test_open_menu_lists_every_model():
    closed = draw(with_(model=menu()))
    image = draw(with_(model=menu(is_open=True)))
    layout = model_menu_layout(len(ITEMS))
    for row in layout.rows:
        assert not np.array_equal(region(image, row), region(closed, row))
    assert has_color(region(image, layout.rows[0]), COLOR_ACTIVE_MARK)
    assert has_color(region(image, layout.versus[1]), COLOR_COMPARE)
    assert not has_color(region(image, layout.versus[2]), COLOR_COMPARE)
    # The unavailable model says "no model file" in the notice color.
    assert near_color(region(image, layout.rows[3]), COLOR_NOTICE)
    assert not near_color(region(image, layout.rows[2]), COLOR_NOTICE)


def test_open_menu_is_drawn_over_the_compare_table_and_boxes():
    calls = []
    hud = HUDVisualizer()
    for name in ("_draw_panel", "_draw_compare_table", "_draw_menu_list"):
        original = getattr(hud, name)
        setattr(hud, name, lambda *args, _o=original, _n=name: (calls.append(_n), _o(*args)))
    rows = (CompareRow("A", 1.0, 2.0, 1, "FIST"), CompareRow("B", None, None, 0, "-"))
    hud.draw(blank(), None, with_(model=menu(is_open=True), compare=rows))
    assert calls == ["_draw_panel", "_draw_compare_table", "_draw_menu_list"]


# Text is ASCII and fits


def test_text_is_reduced_to_ascii():
    assert _fit("gestures \u2192 MediaPipe", 1000, 0.4) == "gestures ? MediaPipe"


def test_long_text_is_cut_to_fit_with_dots():
    text = "an extremely long model name that cannot possibly fit"
    fitted = _fit(text, 120, 0.4)
    assert fitted.endswith("...") and _width(fitted, 0.4) <= 120
    assert _fit("short", 120, 0.4) == "short"


def test_non_ascii_and_long_labels_draw():
    item = MenuItem("x", "\u00fcber-long label \u2192 " * 5, "joints", True, active=True)
    draw(with_(model=ModelMenu(item.label, (item,), True, "-> \u2192" * 30), notices=("\u00e9" * 80,)))


# Boxes and the compare view


def box_result(*boxes):
    return DetectionResult(0, WIDTH, HEIGHT, (), tuple(boxes))


def test_boxes_are_drawn_with_their_label():
    box = HandBox(0.5, 0.5, 0.2, 0.25, 0.87, "palm")
    image = draw(STATUS, box_result(box))
    assert has_color(image, COLOR_BOX)
    x0, y0 = round(0.5 * WIDTH), round(0.5 * HEIGHT)
    assert image[y0, x0 + 40].any() and image[y0 + 40, x0].any()
    assert not image[y0 + 40, x0 + 40].any()  # The inside is left alone.


@pytest.mark.parametrize(
    "box",
    [
        HandBox(float("nan"), 0.5, 0.2, 0.2),
        HandBox(0.5, 0.5, float("inf"), 0.2),
        HandBox(1e12, -1e12, 1e13, 1e13),
        HandBox(-0.5, -0.5, 0.2, 0.2),
    ],
)
def test_bad_boxes_do_not_raise(box):
    draw(STATUS, box_result(box))


def test_compare_result_is_drawn_in_its_own_color_under_the_primary():
    primary = DetectionResult(0, WIDTH, HEIGHT, (make_hand(x=0.6, y=0.8),))
    compare = DetectionResult(0, WIDTH, HEIGHT, (make_hand(x=0.4, y=0.8),), (HandBox(0.3, 0.3, 0.2, 0.2),))
    image = draw(STATUS, primary, compare)
    assert has_color(outside(image, STATUS), COLOR_COMPARE)
    assert not has_color(outside(draw(STATUS, primary), STATUS), COLOR_COMPARE)


def table_rect(rows=2):
    height = 10 + 18 * (rows + 1)
    return Rect(TABLE_MARGIN, HEIGHT - TABLE_MARGIN - height, TABLE_WIDTH, height)


def test_compare_table_has_a_swatch_per_backend_in_the_bottom_left():
    rows = (CompareRow("MediaPipe (API)", 12.3, 20.1, 1, "POINTING"), CompareRow("Gestures", 8.0, 9.5, 2, "OPEN_PALM"))
    image = draw(with_(compare=rows))
    table = region(image, table_rect())
    assert has_color(table, COLOR_JOINT) and has_color(table, COLOR_COMPARE)
    masked = outside(image, STATUS)
    rect = table_rect()
    masked[rect.y : rect.bottom, rect.x : rect.right] = 0
    assert not masked.any()


def test_no_table_without_compare_rows():
    assert not region(draw(STATUS), table_rect()).any()


@pytest.mark.parametrize("size", [(4, 4), (48, 64), (100, 100)])
def test_small_images_take_the_whole_hud(size):
    rows = (CompareRow("A", 1.0, 2.0, 1, "FIST"), CompareRow("B", None, None, 0, "-"))
    status = with_(model=menu(is_open=True, note="n"), notices=("x",), classifier="rules", compare=rows)
    image = np.zeros((*size, 3), np.uint8)
    box = box_result(HandBox(0.1, 0.1, 0.5, 0.5, 0.5, "palm"))
    assert HUDVisualizer().draw(image, box, status, None, box).shape == (*size, 3)
