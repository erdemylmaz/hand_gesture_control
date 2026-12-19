"""The input of the joint-to-gesture classifier: 21 image joints as 42 scale-free numbers.

Training and the app must compute exactly the same features, so both import this module.
"""

from __future__ import annotations

import numpy as np

NUM_JOINTS = 21
NUM_FEATURES = NUM_JOINTS * 2


def joint_features(points: np.ndarray, aspect_ratio: float | np.ndarray = 1.0) -> np.ndarray:
    """Features for one hand, shape (21, 2), or a batch, shape (N, 21, 2).

    `points` are joints normalized to image width and height, wrist first. Multiplying
    x by `aspect_ratio` (width / height; one value per hand for a batch) gives both axes
    the same scale. The wrist becomes the origin and the farthest joint has length 1.
    Rotation is kept, because it tells a thumbs-up from a thumbs-down.

    A hand with no extent or with non-finite joints yields zeros.
    """
    array = np.asarray(points, dtype=np.float32)
    single = array.ndim == 2
    batch = array.reshape(-1, NUM_JOINTS, 2).copy()
    aspect = np.asarray(aspect_ratio, dtype=np.float32).reshape(-1, 1)
    batch[:, :, 0] *= aspect
    batch -= batch[:, :1, :]
    scale = np.linalg.norm(batch, axis=2).max(axis=1)
    valid = np.isfinite(scale) & (scale > 0)
    features = np.zeros((batch.shape[0], NUM_FEATURES), dtype=np.float32)
    features[valid] = (batch[valid] / scale[valid, None, None]).reshape(-1, NUM_FEATURES)
    return features[0] if single else features
