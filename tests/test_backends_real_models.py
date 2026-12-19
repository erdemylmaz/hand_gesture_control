"""Checks against real Ultralytics exports in `models/dev` and `models/weights` (never committed).

Each test skips when its file or onnxruntime is missing. Without Ultralytics on this
machine there is no reference decoder, so the end-to-end and classic heads are checked
against each other on a real photo of a person (matplotlib's sample portrait).
"""

import importlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.backends.gestures_onnx import GesturesOnnxBackend
from src.vision.backends.joints_onnx import JointsOnnxBackend
from src.vision.backends.onnx_session import COREML_PROVIDER, OnnxModel
from src.vision.backends.registry import MODELS_DIR
from src.vision.backends.yolo_decode import OutputLayout, YoloModel, letterbox
from src.vision.gesture_map import HAGRID_CLASSES

YOLO26_POSE = MODELS_DIR / "dev" / "yolo26n-pose-coco.onnx"
YOLO11_POSE = MODELS_DIR / "dev" / "yolo11n-pose-coco.onnx"
HAGRID_GESTURES = MODELS_DIR / "weights" / "gestures-hagrid-yolov10n.onnx"
HAGRID_HANDS = MODELS_DIR / "weights" / "hands-hagrid-yolov10n.onnx"
NOSE, LEFT_EYE, RIGHT_EYE = 0, 1, 2


def present(path):
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnxruntime is not installed")
    if not path.is_file():
        pytest.skip(f"{path.name} is not on this machine")
    return path


def portrait():
    spec = importlib.util.find_spec("matplotlib")
    path = spec and Path(spec.origin).parent / "mpl-data" / "sample_data" / "grace_hopper.jpg"
    if not path or not path.is_file():
        pytest.skip("matplotlib's sample portrait is not installed")
    return cv2.imread(str(path))


def iou(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


@pytest.mark.parametrize(
    ("path", "layout", "names", "kpt_shape"),
    [
        (YOLO26_POSE, OutputLayout.END_TO_END, ("person",), (17, 3)),
        (YOLO11_POSE, OutputLayout.CLASSIC, ("person",), (17, 3)),
        (HAGRID_GESTURES, OutputLayout.END_TO_END, None, None),
        (HAGRID_HANDS, OutputLayout.END_TO_END, None, None),
    ],
)
def test_layout_and_metadata_of_the_real_exports(path, layout, names, kpt_shape):
    yolo = YoloModel(OnnxModel(present(path)))
    assert yolo.layout is layout and yolo.info.kpt_shape == kpt_shape
    assert yolo.info.imgsz == (640, 640) and yolo.info.stride == 32
    assert yolo.info.end2end is (layout is OutputLayout.END_TO_END)
    if names is not None:
        assert yolo.info.names == names


def test_hagrid_models_list_our_classes_in_their_own_order():
    for path in (HAGRID_GESTURES, HAGRID_HANDS):
        names = YoloModel(OnnxModel(present(path))).info.names
        assert set(names) == set(HAGRID_CLASSES) and names != HAGRID_CLASSES


def test_a_17_keypoint_body_model_is_refused_as_a_hand_model():
    with pytest.raises(ValueError, match="21 keypoints"):
        JointsOnnxBackend(present(YOLO26_POSE))


def test_both_pose_layouts_find_the_same_person_and_face():
    image = portrait()
    found = [
        YoloModel(OnnxModel(present(path)), conf=0.5).predict(image)
        for path in (YOLO26_POSE, YOLO11_POSE)
    ]
    assert [len(f) for f in found] == [1, 1]
    end_to_end, classic = found
    assert iou(end_to_end.boxes[0], classic.boxes[0]) > 0.85
    face = [NOSE, LEFT_EYE, RIGHT_EYE]
    for keypoints in (end_to_end.keypoints[0], classic.keypoints[0]):
        assert (keypoints[face, 2] > 0.9).all()
        # She faces the camera, so her left eye is on the image's right.
        assert keypoints[LEFT_EYE, 0] > keypoints[NOSE, 0] > keypoints[RIGHT_EYE, 0]
    gap = end_to_end.keypoints[0, face, :2] - classic.keypoints[0, face, :2]
    gap = np.abs(gap) * image.shape[1::-1]
    assert gap.max() < 6  # Pixels in a 512x600 photo.


@pytest.mark.parametrize("path", [YOLO26_POSE, YOLO11_POSE])
def test_keypoints_map_back_through_any_letterbox(path):
    image = portrait()
    height, width = image.shape[:2]
    padded = cv2.copyMakeBorder(image, 120, 0, 300, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    yolo = YoloModel(OnnxModel(present(path)), conf=0.5)
    small = YoloModel(OnnxModel(path), conf=0.5, imgsz=320)
    face = [NOSE, LEFT_EYE, RIGHT_EYE]
    reference = yolo.predict(image).keypoints[0, face, :2] * [width, height]
    shifted = yolo.predict(padded).keypoints[0, face, :2] * padded.shape[1::-1] - [300, 120]
    assert np.abs(shifted - reference).max() < 8
    assert small.input_size(height, width) == (320, 288)
    coarse = small.predict(image).keypoints[0, face, :2] * [width, height]
    assert np.abs(coarse - reference).max() < 12


@pytest.mark.parametrize("path", [YOLO26_POSE, YOLO11_POSE])
def test_pinned_input_and_coreml_give_the_same_detections(path):
    frame = cv2.resize(portrait(), (410, 480))
    frame = cv2.copyMakeBorder(frame, 0, 0, 115, 115, cv2.BORDER_CONSTANT)  # 640x480.
    reference = YoloModel(OnnxModel(present(path)), conf=0.5).predict(frame)
    variants = [OnnxModel(path, input_hw=(480, 640))]
    if COREML_PROVIDER in importlib.import_module("onnxruntime").get_available_providers():
        variants.append(OnnxModel(path, provider="coreml", input_hw=(480, 640)))
    for model in variants:
        found = YoloModel(model, conf=0.5).predict(frame)
        assert model.input_shape == (1, 3, 480, 640) and len(found) == len(reference) == 1
        assert np.allclose(found.boxes, reference.boxes, atol=1e-3)
        assert np.allclose(found.keypoints[..., :2], reference.keypoints[..., :2], atol=1e-3)


@pytest.mark.parametrize("path", [HAGRID_GESTURES, HAGRID_HANDS])
def test_hagrid_rows_hold_a_box_a_score_and_a_class_index(path):
    model = OnnxModel(present(path))
    blob, _ = letterbox(portrait(), (640, 576))
    rows = model.run(blob)[0][0]
    assert rows.shape == (1000, 6)
    assert np.all(rows[:, 5] == np.rint(rows[:, 5])) and 0 <= rows[:, 5].min() <= rows[:, 5].max() <= 33
    assert np.all((rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1]))
    assert np.all(np.diff(rows[:, 4]) <= 0)  # Sorted by score.


def test_hagrid_detectors_run_as_backends():
    image = portrait()  # No gesture in it, so only near-zero scores: conf 0 keeps some boxes.
    with GesturesOnnxBackend(present(HAGRID_GESTURES), conf=0.0, max_hands=3) as gestures:
        result = gestures.detect(image, 0)
        names = gestures.names
    assert result.hands == () and len(result.boxes) == 3
    assert all(box.label in names and box.width > 0 and box.height > 0 for box in result.boxes)
    with GesturesOnnxBackend(present(HAGRID_HANDS), conf=0.0, class_labels=False) as hands:
        (box,) = hands.detect(image, 0).boxes
    assert box.label is None and box.width > 0 and box.height > 0
