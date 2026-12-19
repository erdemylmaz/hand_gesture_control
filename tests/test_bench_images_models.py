from pathlib import Path

import numpy as np
import pytest

from benchmarks.images import models

REPO = Path(__file__).resolve().parents[1]
TASK = REPO / "models" / "hand_landmarker.task"


def test_role_comes_from_the_file_name():
    assert models.model_name("mediapipe") == "mediapipe"
    assert models.model_name("models/weights/joints-yolo26n.onnx") == "joints-yolo26n"
    with pytest.raises(ValueError, match="gestures-\\*, hands-\\* or joints-\\*"):
        models.open_model("models/weights/yolo26n.onnx")
    with pytest.raises(ValueError):
        models.open_model("mediapipe")


@pytest.mark.skipif(not TASK.is_file(), reason="hand_landmarker.task missing")
def test_mediapipe_still_finds_nothing_on_a_blank_image_and_reports_settings():
    model = models.MediaPipeStill(TASK, min_detection_confidence=0.5)
    try:
        pred = model.predict(np.full((512, 683, 3), 127, np.uint8))
    finally:
        model.close()
    assert pred.boxes.shape == (0, 4) and pred.keypoints.shape == (0, 21, 2) and pred.scores is None
    assert model.settings["running_mode"] == "IMAGE" and model.settings["num_hands"] == 2
    assert model.settings["min_hand_presence_confidence"] == 0.5


@pytest.mark.skipif(not (REPO / "models/weights/hands-hagrid-yolov10n.onnx").is_file(), reason="ONNX file missing")
def test_onnx_hand_detector_runs_through_the_app_backend():
    pytest.importorskip("onnxruntime")
    model = models.open_model(str(REPO / "models/weights/hands-hagrid-yolov10n.onnx"))
    try:
        pred = model.predict(np.full((512, 683, 3), 127, np.uint8))
    finally:
        model.close()
    assert model.kind == "hands" and model.names == ["hand"]
    assert pred.boxes.shape[1] == 4 and len(pred.scores) == len(pred.boxes)
    assert (pred.classes == 0).all() and (pred.scores >= models.LOW_CONF).all()


class FakeJointsModel:
    """An end-to-end pose ONNX stand-in: one hand, 640x640 input, fed a 640x480 frame (80 rows of padding)."""

    metadata = {"names": "{0: 'hand'}", "kpt_shape": "[21, 3]", "imgsz": "[640, 640]"}
    input_shape = (1, 3, 640, 640)

    def __init__(self, output):
        self.output = output
        self.closed = False

    def run(self, blob):
        return [self.output]

    def close(self):
        self.closed = True


def test_joints_adapter_turns_the_app_backend_output_into_a_prediction(monkeypatch):
    """`open_model("joints-*.onnx")` -> `OnnxJoints` -> the app's `JointsOnnxBackend` -> `Prediction`."""
    import src.vision.backends.joints_onnx as J

    rng = np.random.default_rng(0)
    xy = np.column_stack([rng.uniform(0.3, 0.5, 21), rng.uniform(0.4, 0.7, 21)])  # normalized frame coords
    pixels = xy * [640, 480] + [0, 80]
    (x1, y1), (x2, y2) = pixels.min(axis=0) - 5, pixels.max(axis=0) + 5
    output = np.zeros((1, 300, 6 + 63), np.float32)
    output[0, 0] = np.concatenate([[x1, y1, x2, y2, 0.8, 0], np.column_stack([pixels, np.ones(21)]).ravel()])
    fake = FakeJointsModel(output)
    real = J.JointsOnnxBackend
    seen = {}

    def backend(path, **options):
        seen.update(options)
        return real(path, open_model=lambda p, **_: fake, **options)

    monkeypatch.setattr(J, "JointsOnnxBackend", backend)
    model = models.open_model("models/weights/joints-test.onnx")
    try:
        pred = model.predict(np.zeros((480, 640, 3), np.uint8))
    finally:
        model.close()
    assert fake.closed and model.kind == "joints" and model.names == ["hand"]
    assert seen["conf"] == models.LOW_CONF and seen["max_hands"] == models.MAX_DET
    assert pred.boxes.shape == (1, 4) and pred.scores.tolist() == pytest.approx([0.8])
    assert pred.keypoints.shape == (1, 21, 2) and np.allclose(pred.keypoints[0], xy, atol=1e-4)
    assert pred.world.shape == (1, 21, 3) and not pred.world[0, :, 2].any()  # flat world joints
    assert np.allclose(pred.boxes[0], [x1 / 640, (y1 - 80) / 480, x2 / 640, (y2 - 80) / 480], atol=1e-4)
    assert len(pred.handedness) == 1 and pred.handedness[0] in ("Left", "Right")
