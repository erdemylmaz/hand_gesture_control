import numpy as np
import pytest

from src.vision.backends.yolo_decode import (
    PAD_VALUE,
    Letterbox,
    OutputLayout,
    YoloInfo,
    YoloModel,
    classic_anchor_count,
    decode,
    detect_layout,
    letterbox,
    nms,
    parse_metadata,
)

# As onnxruntime reads them from Ultralytics 8.4 exports (models/dev/README.txt).
POSE_METADATA = {
    "task": "pose",
    "names": "{0: 'person'}",
    "kpt_shape": "[17, 3]",
    "imgsz": "[640, 640]",
    "stride": "32",
    "end2end": "True",
    "args": "{'batch': 1, 'nms': False, 'dynamic': True}",
}
GESTURE_METADATA = {
    "task": "detect",
    "names": "{0: 'grabbing', 1: 'grip', 2: 'palm', 3: 'fist'}",
    "imgsz": "[640, 640]",
    "stride": "32",
}
HAND = YoloInfo(("hand",), (21, 3), (640, 640))
GESTURES = YoloInfo(("palm", "fist", "like"), None, (640, 640))


class FakeModel:
    def __init__(self, metadata, output, input_shape=(1, 3, None, None)):
        self.metadata = metadata
        self.input_shape = input_shape
        self.output = output  # Callable from the blob to the first output.
        self.blob_shapes = []
        self.closed = False

    def run(self, blob):
        self.blob_shapes.append(blob.shape)
        return [self.output(blob)]

    def close(self):
        self.closed = True


def end_to_end(rows, columns):
    output = np.zeros((1, 300, columns), np.float32)
    if len(rows):
        output[0, : len(rows)] = rows
    return output


def test_metadata_of_a_real_export():
    info = parse_metadata(POSE_METADATA)
    assert info == YoloInfo(("person",), (17, 3), (640, 640), 32, "pose", True)
    assert info.num_classes == 1 and info.keypoint_values == 51


def test_metadata_names_follow_the_index_not_the_text_order():
    info = parse_metadata({"names": "{1: 'b', 0: 'a', 2: 'c'}", "imgsz": "320"})
    assert info.names == ("a", "b", "c") and info.imgsz == (320, 320)
    assert info.kpt_shape is None and info.stride == 32 and info.end2end is None


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"names": "{}"},
        {"names": "{0: 'a', 2: 'c'}"},
        {"names": "not a literal"},
        {"names": "{0: 'a'}", "kpt_shape": "[21, 4]"},
        {"names": "{0: 'a'}", "imgsz": "[640]"},
        {"names": "{0: 'a'}", "stride": "0"},
        {"names": "{0: 'a'}", "end2end": "1"},
    ],
)
def test_metadata_that_cannot_be_decoded_with_is_an_error(metadata):
    with pytest.raises(ValueError):
        parse_metadata(metadata)


def test_layouts_are_told_apart_by_shape():
    pose = parse_metadata(POSE_METADATA)
    assert detect_layout((1, 1000, 57), pose, (640, 640)) is OutputLayout.END_TO_END
    assert detect_layout((1, 56, 8400), pose, (640, 640)) is OutputLayout.CLASSIC
    gestures = parse_metadata(GESTURE_METADATA)
    assert detect_layout((1, 1000, 6), gestures, (640, 640)) is OutputLayout.END_TO_END
    assert detect_layout((1, 8, 8400), gestures, (640, 640)) is OutputLayout.CLASSIC
    for shape in [(1, 116, 8400), (1, 300, 7), (2, 1000, 57), (1000, 57)]:
        with pytest.raises(ValueError):
            detect_layout(shape, pose, (640, 640))


def test_layout_tie_is_broken_by_metadata_then_anchor_count():
    info = YoloInfo(("hand",), (5, 3), None)  # 4 + 1 + 15 = 20 channels; 6 + 15 = 21 per row.
    assert classic_anchor_count(32, 32) == 21
    assert detect_layout((1, 20, 21), info, (32, 32)) is OutputLayout.CLASSIC
    assert detect_layout((1, 20, 21), info, (64, 64)) is OutputLayout.END_TO_END
    flagged = YoloInfo(("hand",), (5, 3), None, end2end=True)
    assert detect_layout((1, 20, 21), flagged, (32, 32)) is OutputLayout.END_TO_END


def test_classic_decode_takes_the_best_class_and_suppresses_overlaps():
    # Columns: cx, cy, w, h, scores for palm, fist, like.
    anchors = np.array(
        [
            [100, 100, 40, 60, 0.9, 0.1, 0.0],
            [102, 101, 40, 60, 0.2, 0.8, 0.0],  # Same hand, other class: suppressed.
            [300, 200, 20, 20, 0.0, 0.0, 0.7],
            [500, 400, 20, 20, 0.1, 0.0, 0.0],  # Below the threshold.
        ],
        np.float32,
    )
    found = decode(anchors.T[None], OutputLayout.CLASSIC, GESTURES, conf=0.25)
    assert len(found) == 2
    assert found.boxes.tolist() == [[80, 70, 120, 130], [290, 190, 310, 210]]
    assert found.classes.tolist() == [0, 2] and found.scores == pytest.approx([0.9, 0.7])
    assert found.keypoints.shape == (2, 0, 3)


def test_classic_decode_carries_each_anchors_keypoints():
    keypoints = np.arange(63, dtype=np.float32)
    anchor = np.concatenate([[50, 60, 10, 20, 0.6], keypoints])
    noise = np.zeros_like(anchor)
    found = decode(np.stack([noise, anchor], axis=1)[None], OutputLayout.CLASSIC, HAND, conf=0.5)
    assert found.keypoints.shape == (1, 21, 3)
    assert np.array_equal(found.keypoints[0].ravel(), keypoints)


def test_end_to_end_decode_drops_low_scores_bad_classes_and_second_labels():
    rows = [
        [10, 20, 50, 80, 0.95, 1],
        [10, 20, 50, 80, 0.40, 0],  # The same anchor again under another class.
        [200, 200, 260, 280, 0.50, 2],
        [300, 300, 340, 340, 0.90, 7],  # No such class.
        [400, 400, 440, 440, 0.10, 0],
    ]
    found = decode(end_to_end(rows, 6), OutputLayout.END_TO_END, GESTURES, conf=0.25)
    assert found.boxes.tolist() == [[10, 20, 50, 80], [200, 200, 260, 280]]
    assert found.classes.tolist() == [1, 2] and found.scores == pytest.approx([0.95, 0.5])


def test_end_to_end_keypoints_keep_their_three_values():
    row = np.concatenate([[1, 2, 3, 4, 0.9, 0], np.tile([7.0, 8.0, 0.25], 21)])
    found = decode(end_to_end([row], 69), OutputLayout.END_TO_END, HAND, conf=0.5)
    assert found.keypoints.shape == (1, 21, 3)
    assert np.allclose(found.keypoints[0], [7, 8, 0.25])


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 0, 0]], np.float32)
    scores = np.array([0.5, 0.9, 0.8, 0.7], np.float32)
    assert nms(boxes, scores, iou=0.5).tolist() == [1, 2, 3]
    assert nms(boxes, scores, iou=0.9).tolist() == [1, 2, 3, 0]
    assert nms(boxes, scores, iou=0.5, max_det=1).tolist() == [1]
    assert nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), 0.5).tolist() == []


def test_letterbox_blob_is_rgb_nchw_in_unit_range_with_grey_padding():
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[..., 0] = 255  # Blue in BGR.
    blob, fit = letterbox(frame, (64, 64))
    assert blob.shape == (1, 3, 64, 64) and blob.dtype == np.float32 and blob.flags.c_contiguous
    assert fit == Letterbox(64, 48, 64, 48, 0, 8)
    content = blob[0, :, 8:56]
    assert np.allclose(content[2], 1) and np.allclose(content[:2], 0)
    padding = np.concatenate([blob[0, :, :8], blob[0, :, 56:]], axis=1)
    assert np.allclose(padding, PAD_VALUE / 255)


def test_letterbox_point_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        height, width = rng.integers(16, 2000, size=2)
        input_hw = tuple(int(side) * 32 for side in rng.integers(2, 41, size=2))
        _, fit = letterbox(np.zeros((height, width, 3), np.uint8), input_hw)
        points = rng.uniform(-0.1, 1.1, size=(21, 2)).astype(np.float32)
        atol = 1e-3 / min(fit.resized_width, fit.resized_height)  # A thousandth of an input pixel.
        assert np.allclose(fit.to_normalized(fit.to_input(points)), points, atol=atol)
        inside = fit.to_input(np.array([[0, 0], [1, 1]], np.float32))
        assert inside.min() >= 0 and inside[1, 0] <= input_hw[1] and inside[1, 1] <= input_hw[0]


def test_letterbox_maps_a_drawn_box_back_onto_itself():
    rng = np.random.default_rng(2)
    for _ in range(50):
        height, width = (int(v) for v in rng.integers(64, 1200, size=2))
        input_hw = tuple(int(side) * 32 for side in rng.integers(4, 21, size=2))
        x1, y1 = int(rng.integers(0, width - 32)), int(rng.integers(0, height - 32))
        x2, y2 = int(rng.integers(x1 + 24, width)), int(rng.integers(y1 + 24, height))
        frame = np.zeros((height, width, 3), np.uint8)
        frame[y1:y2, x1:x2] = 255
        blob, fit = letterbox(frame, input_hw)
        rows, columns = np.nonzero(blob[0, 0] > 0.5)
        found = np.array(
            [[columns.min(), rows.min()], [columns.max() + 1, rows.max() + 1]], np.float32
        )
        back = fit.to_normalized(found) * [width, height]
        tolerance = 1.5 * width / fit.resized_width + 0.5
        assert np.allclose(back, [[x1, y1], [x2, y2]], atol=tolerance)


def pose_row(box, score, keypoints):
    return np.concatenate([box, [score, 0], np.asarray(keypoints, np.float32).ravel()])


def test_model_with_a_static_input_maps_through_the_padding():
    keypoints = np.tile([320.0, 240.0, 1.0], (21, 1))
    row = pose_row([160, 200, 480, 440], 0.9, keypoints)
    model = FakeModel(
        {"names": "{0: 'hand'}", "kpt_shape": "[21, 3]"},
        lambda blob: end_to_end([row], 69),
        input_shape=(1, 3, 640, 640),
    )
    yolo = YoloModel(model, conf=0.5)
    assert yolo.layout is OutputLayout.END_TO_END and yolo.input_size(480, 640) == (640, 640)
    found = yolo.predict(np.zeros((480, 640, 3), np.uint8))
    assert np.allclose(found.boxes, [[0.25, 120 / 480, 0.75, 360 / 480]])
    assert np.allclose(found.keypoints[0], [0.5, 160 / 480, 1.0])
    assert model.blob_shapes == [(1, 3, 640, 640), (1, 3, 640, 640)]  # Warm-up, then the frame.


def test_model_with_a_dynamic_input_pads_only_to_the_stride():
    metadata = {"names": "{0: 'person'}", "imgsz": "[640, 640]"}
    model = FakeModel(metadata, lambda blob: end_to_end([], 6))
    yolo = YoloModel(model)
    assert yolo.input_size(480, 640) == (480, 640)
    assert yolo.input_size(600, 512) == (640, 576)
    assert yolo.input_size(1080, 1920) == (384, 640)
    small = YoloModel(model, imgsz=300)  # Rounded up to a stride multiple, as Ultralytics does.
    assert small.input_size(480, 640) == (256, 320)


def test_model_classic_output_follows_the_input_size():
    def output(blob):
        anchors = classic_anchor_count(*blob.shape[2:])
        columns = np.zeros((4 + 1, anchors), np.float32)
        columns[:, 0] = [320, 240, 64, 48, 0.8]
        return columns[None]

    yolo = YoloModel(FakeModel({"names": "{0: 'hand'}"}, output))
    assert yolo.layout is OutputLayout.CLASSIC
    found = yolo.predict(np.zeros((480, 640, 3), np.uint8))
    assert np.allclose(found.boxes, [[0.45, 0.45, 0.55, 0.55]])


def test_model_that_cannot_be_decoded_fails_at_load():
    names = {"names": "{0: 'hand'}"}
    with pytest.raises(ValueError, match="neither"):
        YoloModel(FakeModel(names, lambda blob: np.zeros((1, 300, 7), np.float32)))
    with pytest.raises(ValueError, match="fixed"):
        YoloModel(FakeModel(names, lambda blob: end_to_end([], 6), (1, 3, 640, 640)), imgsz=320)
    with pytest.raises(ValueError, match="NCHW"):
        YoloModel(FakeModel(names, lambda blob: end_to_end([], 6), (1, 640, 640, 3)))


def test_model_rejects_frames_that_are_not_bgr_uint8():
    yolo = YoloModel(FakeModel({"names": "{0: 'a'}"}, lambda blob: end_to_end([], 6)))
    with pytest.raises(ValueError):
        yolo.predict(np.zeros((48, 64), np.uint8))
    with pytest.raises(ValueError):
        yolo.predict(np.zeros((48, 64, 3), np.float32))
