import numpy as np
import pytest

from src.vision.joint_features import joint_features
from training.joint_classifier import mlp
from training.joint_classifier import train as jc


def test_backward_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    weights, biases = mlp.init_params([6, 5, 4, 3], rng)
    weights = [w.astype(np.float64) for w in weights]
    biases = [b.astype(np.float64) + rng.normal(0, 0.1, b.shape) for b in biases]
    x = rng.normal(size=(7, 6))
    y = rng.integers(0, 3, 7)

    def loss_of():
        return mlp.cross_entropy(mlp.forward(weights, biases, x)[0], y, 0.1)[0]

    logits, inputs = mlp.forward(weights, biases, x)
    _, grad = mlp.cross_entropy(logits, y, 0.1)
    gw, gb = mlp.backward(weights, inputs, grad.astype(np.float64))
    eps = 1e-6
    for params, grads in ((weights, gw), (biases, gb)):
        for p, g in zip(params, grads):
            for index in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(5)]:
                old = p[index]
                p[index] = old + eps
                up = loss_of()
                p[index] = old - eps
                down = loss_of()
                p[index] = old
                assert g[index] == pytest.approx((up - down) / (2 * eps), rel=1e-4, abs=1e-7)


def test_cross_entropy_by_hand():
    loss, grad = mlp.cross_entropy(np.array([[0.0, np.log(3.0)]]), np.array([1]))
    # softmax = (1/4, 3/4); loss = -log(3/4); gradient = p - onehot.
    assert loss == pytest.approx(-np.log(0.75))
    assert grad[0].tolist() == pytest.approx([0.25, -0.25])


def test_training_learns_a_separable_toy_problem():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 42)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(np.int64) + 2 * (x[:, 2] > 0)
    weights, biases = mlp.init_params([42, 32, 4], rng)
    params = [*weights, *biases]
    opt = mlp.AdamW(params, lr=1e-2, weight_decay=0.0)
    for _ in range(300):
        logits, inputs = mlp.forward(params[:2], params[2:], x)
        _, grad = mlp.cross_entropy(logits, y)
        gw, gb = mlp.backward(params[:2], inputs, grad)
        opt.step(params, [*gw, *gb], [True, True, False, False])
    accuracy = (mlp.predict_proba(params[:2], params[2:], x).argmax(1) == y).mean()
    assert accuracy > 0.95


def test_npz_export_follows_the_app_contract(tmp_path):
    rng = np.random.default_rng(2)
    weights, biases = mlp.init_params([42, 16, 8, 3], rng)
    path = tmp_path / "jc.npz"
    mlp.save_npz(str(path), weights, biases, ["like", "fist", "no_gesture"])
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == ["bias_0", "bias_1", "bias_2", "classes", "weights_0", "weights_1", "weights_2"]
        assert data["weights_0"].shape == (42, 16) and data["weights_0"].dtype == np.float32
        assert data["classes"].dtype.kind == "U"
    w2, b2, classes = mlp.load_npz(str(path))
    assert classes == ["like", "fist", "no_gesture"]
    x = rng.normal(size=(5, 42)).astype(np.float32)
    ours = mlp.predict_proba(w2, b2, x)
    assert np.allclose(ours.sum(1), 1)
    # The app's loader reads the same file and gives the same probabilities.
    app = pytest.importorskip("src.vision.joint_classifier")
    loaded = app.JointMlp.load(path)
    assert loaded.classes == ("like", "fist", "no_gesture")
    assert np.allclose(loaded.probabilities(x), ours, atol=1e-6)


def hand(rng):
    pts = np.zeros((21, 2))
    pts[1:] = rng.uniform(-0.1, 0.1, (20, 2))
    pts[12] = (0.0, -0.15)  # middle tip straight up from the wrist
    return pts + 0.5


def test_augment_keeps_wrist_and_small_rotation():
    rng = np.random.default_rng(3)
    points = np.stack([hand(rng) for _ in range(400)]).astype(np.float32)
    aspect = np.full(400, 4 / 3, np.float32)
    out = jc.augment(points, aspect, rng, noise=0.0, scale_jitter=0.0)
    assert np.allclose(out[:, 0], 0)
    before = joint_features(points, aspect).reshape(-1, 21, 2)
    after = joint_features(out, np.ones(400, np.float32)).reshape(-1, 21, 2)
    # Up stays up: the middle tip's angle moves by at most the rotation limit (mirror keeps y).
    angle_before = np.degrees(np.arctan2(before[:, 12, 1], np.abs(before[:, 12, 0])))
    angle_after = np.degrees(np.arctan2(after[:, 12, 1], np.abs(after[:, 12, 0])))
    assert np.abs(angle_after - angle_before).max() <= jc.ROTATION_DEG + 1e-3
    mirrored = np.sign(after[:, 5, 0]) != np.sign(before[:, 5, 0])
    assert 0.35 < mirrored.mean() < 0.65


def test_collect_keeps_hands_with_joints_and_counts_the_rest():
    t = np.linspace(0, 1, 21)
    joints = np.stack([0.15 + 0.1 * t, 0.15 + 0.1 * t], 1).tolist()
    annotations = {
        "a": {"bboxes": [[0.1, 0.1, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2]], "labels": ["like", "no_gesture"],
              "user_id": "u", "hand_landmarks": [joints, []]},
    }
    records = [{"id": "a", "gesture": "like", "user_id": "u"}]
    samples, counts = jc.collect(records, annotations, {"a": (683, 512)}, ["like", "no_gesture"])
    assert len(samples) == 1 and samples.labels.tolist() == [0]
    assert samples.aspect[0] == pytest.approx(683 / 512)
    assert counts["hands"] == 2 and counts["hands_without_joints_by_class"] == {"no_gesture": 1}
