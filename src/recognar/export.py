"""Export models for the robot: ONNX (any ONNX Runtime provider, including TensorRT and
CUDA on Jetson) and, through Ultralytics, TensorRT engines for the detector.

* ``export_timm``: a timm backbone (e.g. DINOv2 for pets / objects) with local weights ->
  ONNX with input ``images`` (N, 3, H, W) and output ``features``; checked against PyTorch
  on random input (minimum cosine similarity per sample).
* ``export_yolo``: an Ultralytics detector -> ``onnx`` / ``engine`` (TensorRT, must run on
  the target device) / ``openvino`` ... (``YOLO.export``).

Heavy libraries are imported lazily; nothing is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ExportReport:
    path: Path
    min_cosine: float | None
    """Worst per-sample cosine between ONNX Runtime and PyTorch outputs (None = unchecked)."""
    torch_ms: float | None = None
    onnx_ms: float | None = None
    """Mean CPU latency per image of each runtime on the check batch."""


def export_timm(
    arch: str,
    weights_path: str | Path,
    out: str | Path,
    *,
    img_size: int = 224,
    opset: int = 17,
    check: bool = True,
    check_batch: int = 4,
) -> ExportReport:
    from recognar.embed._pet_backends import OnnxBackend, TorchBackend, export_onnx  # noqa: PLC0415

    backend = TorchBackend.from_timm(arch, weights_path, img_size=img_size, device="cpu")
    path = export_onnx(backend.module, out, (img_size, img_size), opset=opset)
    if not check:
        return ExportReport(path, None)
    rng = np.random.default_rng(0)
    batch = rng.standard_normal((check_batch, 3, img_size, img_size)).astype(np.float32)
    onnx = OnnxBackend(path, providers=["CPUExecutionProvider"])
    ref, torch_ms = _timed(backend, batch)
    got, onnx_ms = _timed(onnx, batch)
    cos = np.sum(ref * got, axis=1) / (
        np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-12
    )
    return ExportReport(path, float(cos.min()), torch_ms, onnx_ms)


def export_yolo(
    model: str | Path, fmt: str = "onnx", *, imgsz: int = 640, half: bool = False
) -> Path:
    """``YOLO(model).export(format=fmt)``; returns the exported file. ``engine`` (TensorRT)
    must be built on the device that will run it (e.g. on the Jetson itself)."""
    from ultralytics import YOLO  # noqa: PLC0415

    out = YOLO(str(model)).export(format=fmt, imgsz=imgsz, half=half)
    return Path(str(out))


def _timed(fn: Any, batch: np.ndarray, repeats: int = 3) -> tuple[np.ndarray, float]:
    import time  # noqa: PLC0415

    out = np.asarray(fn(batch))  # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        out = np.asarray(fn(batch))
    ms = (time.perf_counter() - start) * 1000.0 / repeats / batch.shape[0]
    return out, ms
