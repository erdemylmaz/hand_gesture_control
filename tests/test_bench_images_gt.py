import struct

import cv2
import numpy as np
import pytest

from benchmarks.images import gt as gt_mod
from benchmarks.images.jpeg import NeedMoreData, jpeg_size


def encoded(width, height, progressive=False, app1_bytes=0):
    flags = [cv2.IMWRITE_JPEG_PROGRESSIVE, 1] if progressive else []
    ok, buf = cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8), flags)
    assert ok
    data = buf.tobytes()
    if app1_bytes:  # An EXIF-sized APP1 segment right after SOI, as cameras write.
        segment = b"\xff\xe1" + struct.pack(">H", app1_bytes + 2) + b"\0" * app1_bytes
        data = data[:2] + segment + data[2:]
    return data


@pytest.mark.parametrize("progressive", [False, True])
def test_jpeg_size_reads_the_frame_header(progressive):
    assert jpeg_size(encoded(53, 37, progressive)) == (53, 37)
    assert jpeg_size(encoded(910, 512, progressive, app1_bytes=6000)) == (910, 512)


def test_jpeg_size_asks_for_more_bytes_then_succeeds():
    data = encoded(512, 683, app1_bytes=9000)
    with pytest.raises(NeedMoreData) as short:
        jpeg_size(data[:4096])
    assert short.value.needed > 9000
    prefix = short.value.needed
    while True:  # How a caller uses it: grow the prefix until the frame header is in it.
        try:
            assert jpeg_size(data[:prefix]) == (512, 683)
            break
        except NeedMoreData as more:
            assert more.needed > prefix
            prefix = more.needed + 16
    with pytest.raises(ValueError):
        jpeg_size(b"\x89PNG\r\n\x1a\n")


def hand_points(x0, y0, size=0.1):
    t = np.linspace(0, 1, 21)
    return np.stack([x0 + size * t, y0 + size * t[::-1]], axis=1)


def test_realign_swaps_only_a_clear_mismatch():
    boxes = [[0.1, 0.1, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2]]
    a, b = hand_points(0.15, 0.15), hand_points(0.65, 0.65)
    same, changed = gt_mod.realign_landmarks(boxes, [a, b])
    assert not changed and np.array_equal(same[0], a)
    swapped, changed = gt_mod.realign_landmarks(boxes, [b, a])
    assert changed and np.array_equal(swapped[0], a) and np.array_equal(swapped[1], b)
    # One annotated hand listed under the wrong box moves to the box that contains it.
    moved, changed = gt_mod.realign_landmarks(boxes, [b, []])
    assert changed and moved[0] is None and np.array_equal(moved[1], b)
    # Overlapping boxes where both orders fit about equally: keep the given order.
    overlap = [[0.1, 0.1, 0.3, 0.3], [0.15, 0.1, 0.3, 0.3]]
    kept, changed = gt_mod.realign_landmarks(overlap, [hand_points(0.2, 0.15), hand_points(0.22, 0.15)])
    assert not changed


def test_image_gt_arrays_and_summary():
    annotation = {
        "bboxes": [[0.6, 0.6, 0.2, 0.2], [0.1, 0.1, 0.2, 0.95]],
        "labels": ["like", "no_gesture"],
        "user_id": "u1",
        "hand_landmarks": [hand_points(0.15, 0.15).tolist(), []],
    }
    g = gt_mod.image_gt("img", "like", annotation, 910, 512)
    assert g.realigned  # The joints listed first lie in the second box.
    assert g.boxes.tolist()[1] == pytest.approx([0.1, 0.1, 0.3, 1.0])  # clipped at the bottom
    assert g.has_landmarks.tolist() == [False, True]
    assert (g.width, g.height) == (910, 512)
    s = gt_mod.summary([g])
    assert s == {
        "images": 1, "hands": 2, "hands_with_landmarks": 1, "no_gesture_hands": 1, "users": 1,
        "images_with_realigned_landmarks": 1,
    }
    built = gt_mod.build([{"id": "img", "gesture": "like"}], {"img": annotation}, {"img": (910, 512)})
    assert built[0].id == "img" and built[0].width == 910
    with pytest.raises(KeyError):
        gt_mod.build([{"id": "missing", "gesture": "like"}], {})


def test_united_view_replaces_the_two_hands_of_a_two_handed_gesture():
    annotation = {
        "bboxes": [[0.1, 0.1, 0.2, 0.2], [0.4, 0.1, 0.2, 0.2], [0.7, 0.7, 0.1, 0.1]],
        "labels": ["xsign", "xsign", "no_gesture"],
        "united_bbox": [[0.1, 0.1, 0.5, 0.2]],
        "united_label": ["xsign"],
        "user_id": "u",
        "hand_landmarks": [[], [], []],
    }
    g = gt_mod.image_gt("x", "xsign", annotation, 683, 512)
    u = gt_mod.united_view(g)
    assert u.labels == ("no_gesture", "xsign")
    assert u.boxes.tolist()[1] == pytest.approx([0.1, 0.1, 0.6, 0.3])
    assert u.landmarks.shape == (2, 21, 2) and len(g.labels) == 3
    single = gt_mod.image_gt("y", "like", {"bboxes": [[0.1, 0.1, 0.2, 0.2]], "labels": ["like"],
                                           "united_bbox": None, "united_label": None, "user_id": "u"})
    assert gt_mod.united_view(single) is single
