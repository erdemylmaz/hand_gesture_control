"""A small multilayer perceptron in numpy: forward, backward, AdamW, and the `.npz` export.

Pure numpy so that training runs anywhere and the exported file is read with exactly the
forward pass the app uses (`src/vision/joint_classifier.py`).

Export contract (fixed; the app's loader depends on it): `weights_0, bias_0, ...,
weights_{L-1}, bias_{L-1}` as float32 with `weights_i` shaped (in, out), ReLU between layers,
softmax at the end, and `classes`, a 1-D unicode array of class names in output order.
Nothing else is stored, so the network has no normalisation layers to fold in.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def init_params(sizes: Sequence[int], rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """He-initialised weights (in, out) and zero biases for layer widths `sizes`."""
    weights, biases = [], []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
        weights.append((rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32))
        biases.append(np.zeros(fan_out, np.float32))
    return weights, biases


def forward(weights, biases, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Logits and the activations needed by `backward` (the input of every layer)."""
    inputs = []
    h = np.asarray(x, dtype=np.float32)
    last = len(weights) - 1
    for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
        inputs.append(h)
        h = h @ w + b
        if i < last:
            h = np.maximum(h, 0)
    return h, inputs


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def predict_proba(weights, biases, x: np.ndarray) -> np.ndarray:
    return softmax(forward(weights, biases, x)[0])


def cross_entropy(logits: np.ndarray, y: np.ndarray, label_smoothing: float = 0.0) -> tuple[float, np.ndarray]:
    """Mean cross-entropy over the batch and its gradient with respect to the logits."""
    n, k = logits.shape
    p = softmax(logits.astype(np.float64))
    target = np.full((n, k), label_smoothing / k)
    target[np.arange(n), y] += 1.0 - label_smoothing
    loss = float(-(target * np.log(np.clip(p, 1e-12, None))).sum(axis=1).mean())
    return loss, ((p - target) / n).astype(np.float32)


def backward(weights, inputs: list[np.ndarray], grad_logits: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Gradients of weights and biases, given dLoss/dLogits."""
    gw: list[np.ndarray] = [None] * len(weights)  # type: ignore[list-item]
    gb: list[np.ndarray] = [None] * len(weights)  # type: ignore[list-item]
    g = grad_logits
    for i in range(len(weights) - 1, -1, -1):
        gw[i] = inputs[i].T @ g
        gb[i] = g.sum(axis=0)
        if i > 0:
            g = (g @ weights[i].T) * (inputs[i] > 0)  # inputs[i] is the ReLU output of layer i - 1
    return gw, gb


class AdamW:
    """Adam with decoupled weight decay on the weight matrices only."""

    def __init__(self, params: Sequence[np.ndarray], lr: float = 1e-3, weight_decay: float = 1e-4,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        self.lr, self.weight_decay, self.betas, self.eps = lr, weight_decay, betas, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params: list[np.ndarray], grads: Sequence[np.ndarray], decay: Sequence[bool]) -> None:
        self.t += 1
        b1, b2 = self.betas
        for i, (p, g) in enumerate(zip(params, grads, strict=True)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1**self.t)
            v_hat = self.v[i] / (1 - b2**self.t)
            if decay[i]:
                p -= self.lr * self.weight_decay * p
            p -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(p.dtype)


def save_npz(path: str, weights: Sequence[np.ndarray], biases: Sequence[np.ndarray], classes: Sequence[str]) -> None:
    arrays = {}
    for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
        arrays[f"weights_{i}"] = np.ascontiguousarray(w, dtype=np.float32)
        arrays[f"bias_{i}"] = np.ascontiguousarray(b, dtype=np.float32)
    arrays["classes"] = np.array(list(classes), dtype=np.str_)
    np.savez(path, **arrays)


def load_npz(path: str) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    with np.load(path, allow_pickle=False) as data:
        layers = sum(1 for k in data.files if k.startswith("weights_"))
        weights = [data[f"weights_{i}"] for i in range(layers)]
        biases = [data[f"bias_{i}"] for i in range(layers)]
        classes = data["classes"].tolist()
    return weights, biases, classes
