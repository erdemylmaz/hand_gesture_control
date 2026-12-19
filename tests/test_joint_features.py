import numpy as np

from src.vision.joint_features import NUM_FEATURES, joint_features


def hand(scale=1.0, shift=(0.0, 0.0)):
    rng = np.random.default_rng(0)
    points = rng.uniform(0.2, 0.4, (21, 2)).astype(np.float32)
    return points * scale + np.asarray(shift, np.float32)


def test_features_ignore_position_and_size():
    base = joint_features(hand())
    assert base.shape == (NUM_FEATURES,) and base.dtype == np.float32
    assert np.allclose(base[:2], 0) and np.isclose(np.linalg.norm(base.reshape(21, 2), axis=1).max(), 1)
    assert np.allclose(joint_features(hand(scale=2.5, shift=(0.1, -0.2))), base, atol=1e-5)


def test_aspect_ratio_rescales_x_only():
    wide = hand()
    squeezed = wide.copy()
    squeezed[:, 0] /= 16 / 9
    assert np.allclose(joint_features(squeezed, 16 / 9), joint_features(wide), atol=1e-5)


def test_batch_matches_single_and_bad_hands_are_zero():
    batch = np.stack([hand(), hand(scale=3), np.zeros((21, 2)), np.full((21, 2), np.nan)])
    features = joint_features(batch, np.array([1.0, 1.0, 1.0, 1.0]))
    assert features.shape == (4, NUM_FEATURES)
    assert np.allclose(features[0], joint_features(batch[0]))
    assert not features[2].any() and not features[3].any()
