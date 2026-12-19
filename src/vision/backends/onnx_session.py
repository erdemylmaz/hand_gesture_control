"""Opens ONNX models with onnxruntime, which is imported only when a model is opened.

onnxruntime is optional (`requirements-models.txt`): without it the app and its tests
still run, and only creating an ONNX backend fails, with an ImportError that says so.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np

logger = logging.getLogger(__name__)

CPU = "cpu"
COREML = "coreml"
CPU_PROVIDER = "CPUExecutionProvider"
COREML_PROVIDER = "CoreMLExecutionProvider"
# MLProgram runs more operators than CoreML's older NeuralNetwork format; ALL lets CoreML
# pick the Neural Engine or the GPU. Nodes CoreML cannot run stay on the CPU provider.
COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}
_INPUT_TYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16}


def import_onnxruntime() -> ModuleType:
    try:
        import onnxruntime
    except ImportError as error:
        raise ImportError(
            "onnxruntime is not installed; install requirements-models.txt to run ONNX models"
        ) from error
    return onnxruntime


def execution_providers(
    provider: str, available: Sequence[str]
) -> list[str | tuple[str, dict[str, str]]]:
    """onnxruntime's provider list for `provider` ("cpu" or "coreml"); CPU if CoreML is missing."""
    if provider == CPU:
        return [CPU_PROVIDER]
    if provider == COREML:
        if COREML_PROVIDER in available:
            return [(COREML_PROVIDER, dict(COREML_OPTIONS)), CPU_PROVIDER]
        logger.warning("CoreML is not available in this onnxruntime; using the CPU")
        return [CPU_PROVIDER]
    raise ValueError(f"unknown provider {provider!r}; expected {CPU!r} or {COREML!r}")


class OnnxModel:
    """An onnxruntime session with one image input. Implements `yolo_decode.InferenceModel`.

    `threads` sets onnxruntime's intra-op thread count; 0 lets it decide. `input_hw`
    pins a dynamic input to one (height, width) and batch 1, so the model becomes
    static; frames of any size are then letterboxed into it. CoreML needs this: with
    dynamic shapes it splits a YOLO graph into many partitions and runs slower than
    the CPU.
    """

    def __init__(
        self,
        path: str | Path,
        provider: str = CPU,
        threads: int = 0,
        input_hw: Sequence[int] | None = None,
    ) -> None:
        if threads < 0:
            raise ValueError(f"threads must be 0 (automatic) or more, got {threads}")
        if input_hw is not None and not (
            len(input_hw) == 2 and all(isinstance(v, int) and v > 0 for v in input_hw)
        ):
            raise ValueError(f"input_hw must be two positive integers, got {input_hw!r}")
        ort = import_onnxruntime()
        if not Path(path).is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3  # Errors only; CoreML logs every partition otherwise.
        if input_hw is not None:
            _pin_input(ort, path, options, input_hw)
        self._session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=execution_providers(provider, ort.get_available_providers()),
        )
        inputs = self._session.get_inputs()
        if len(inputs) != 1 or inputs[0].type not in _INPUT_TYPES:
            raise ValueError(
                f"{path}: expected one float image input, got {[(i.name, i.type) for i in inputs]}"
            )
        self.input_name: str = inputs[0].name
        self.input_shape: tuple[int | None, ...] = tuple(
            dim if isinstance(dim, int) and dim > 0 else None for dim in inputs[0].shape
        )
        self._input_type = _INPUT_TYPES[inputs[0].type]
        self.output_names: list[str] = [output.name for output in self._session.get_outputs()]
        self.metadata: dict[str, str] = dict(self._session.get_modelmeta().custom_metadata_map)
        self.providers: tuple[str, ...] = tuple(self._session.get_providers())

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        if self._session is None:
            raise RuntimeError("model is closed")
        if blob.dtype != self._input_type:
            blob = blob.astype(self._input_type)
        return self._session.run(self.output_names, {self.input_name: blob})

    def close(self) -> None:
        self._session = None


def _pin_input(ort: ModuleType, path: str | Path, options: object, input_hw: Sequence[int]) -> None:
    """Fix batch, height and width through the names the file gives its dynamic dimensions."""
    shape = ort.InferenceSession(str(path), providers=[CPU_PROVIDER]).get_inputs()[0].shape
    if len(shape) != 4:
        raise ValueError(f"{path}: expected an NCHW input, got {shape}")
    for position, value in ((0, 1), (2, input_hw[0]), (3, input_hw[1])):
        dim = shape[position]
        if isinstance(dim, str) and dim:
            options.add_free_dimension_override_by_name(dim, value)
        elif dim != value:
            raise ValueError(
                f"{path}: input dimension {position} is {dim!r} and cannot be set to {value}"
            )
