"""Speed of ONNX models per onnxruntime provider, with the input dynamic or pinned.

    .venv/bin/python -m src.vision.backends.session_speed MODEL.onnx [MODEL.onnx ...]
        [--providers cpu coreml] [--pin 480x640] [--image FRAME.jpg] [--rounds 4]

Each model is opened once per provider, both with its input left dynamic and pinned to
`--pin`, and all of them are measured in alternating rounds so they share the machine's
load. Prints one JSON line per model and setup: cold start (session plus warm-up run),
and p50/p95 of a bare session run and of a full `YoloModel.predict` on a 640x480 frame.
The machine's load average is printed before and after, since it moves the numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from src.utils.profiler import percentile
from src.vision.backends.onnx_session import COREML, CPU, OnnxModel
from src.vision.backends.yolo_decode import YoloModel, letterbox

FRAME_SIZE = (640, 480)  # Width, height: the app's camera frames.


def parse_hw(text: str) -> tuple[int, int]:
    """'480x640' as (height, width)."""
    try:
        height, width = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected HEIGHTxWIDTH, got {text!r}") from None
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError(f"expected positive sizes, got {text!r}")
    return height, width


def load_frame(path: Path | None) -> np.ndarray:
    """The frame every setup predicts on; seeded noise without `path`."""
    if path is None:
        rng = np.random.default_rng(0)
        return rng.integers(0, 256, (FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return np.ascontiguousarray(cv2.resize(image, FRAME_SIZE))


def measure(
    models: Sequence[Path],
    providers: Sequence[str],
    pin: tuple[int, int],
    frame: np.ndarray,
    rounds: int = 4,
    per_round: int = 50,
    warmup: int = 20,
    open_model: Callable[..., OnnxModel] = OnnxModel,
) -> list[dict[str, object]]:
    """One row per model and setup, in that order. A setup that cannot open gets an error."""
    rows = []
    for path in models:
        setups = {}
        for provider in providers:
            for pinned in (None, pin):
                label = f"{provider} {'pinned' if pinned else 'dynamic'}"
                start = time.perf_counter()
                try:
                    model = open_model(path, provider=provider, input_hw=pinned)
                except ValueError as error:  # A static input that differs cannot be pinned.
                    rows.append({"model": path.name, "setup": label, "error": str(error)})
                    continue
                yolo = YoloModel(model)
                cold_ms = (time.perf_counter() - start) * 1000
                blob, _ = letterbox(frame, yolo.input_size(*frame.shape[:2]))
                for _ in range(warmup):
                    yolo.predict(frame)
                setups[label] = (model, yolo, blob, cold_ms, [], [])
        for _ in range(rounds):
            for model, yolo, blob, _, runs, predicts in setups.values():
                runs.extend(_timed(lambda: model.run(blob)) for _ in range(per_round))
                predicts.extend(_timed(lambda: yolo.predict(frame)) for _ in range(per_round))
        for label, (model, yolo, blob, cold_ms, runs, predicts) in setups.items():
            rows.append(
                {
                    "model": path.name,
                    "setup": label,
                    "input": list(blob.shape[2:]),
                    "providers": list(model.providers),
                    "cold_ms": round(cold_ms),
                    "run_p50": round(percentile(runs, 50), 2),
                    "run_p95": round(percentile(runs, 95), 2),
                    "predict_p50": round(percentile(predicts, 50), 2),
                    "predict_p95": round(percentile(predicts, 95), 2),
                }
            )
            yolo.close()
    return rows


def _timed(call: Callable[[], object]) -> float:
    start = time.perf_counter()
    call()
    return (time.perf_counter() - start) * 1000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.vision.backends.session_speed", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("models", nargs="+", type=Path, metavar="MODEL.onnx")
    parser.add_argument("--providers", nargs="+", choices=(CPU, COREML), default=[CPU, COREML])
    parser.add_argument("--pin", type=parse_hw, default=(480, 640), metavar="HxW")
    parser.add_argument("--image", type=Path, help="frame to predict on (default: noise)")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--per-round", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    frame = load_frame(args.image)
    print(json.dumps({"load_before": os.getloadavg()}), flush=True)
    rows = measure(
        args.models, args.providers, args.pin, frame, args.rounds, args.per_round, args.warmup
    )
    for row in rows:
        print(json.dumps(row), flush=True)
    print(json.dumps({"load_after": os.getloadavg()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
