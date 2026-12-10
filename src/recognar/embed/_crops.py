"""Private helpers shared by the person embedders (WP-C).

* box clipping / cropping,
* the 5-point similarity alignment used by ArcFace-style face recognisers,
* image -> NCHW tensor preprocessing,
* ONNX Runtime device / provider selection, session creation and batched execution.

``cv2`` and ``onnxruntime`` are imported lazily so importing this module stays light.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from recognar.core.types import FloatArray, ImageArray
from recognar.weights import missing_weight_message

F32Array = npt.NDArray[np.float32]

# ArcFace / InsightFace canonical 5-point template for a 112x112 aligned face, in image
# order: eye on the image left, eye on the image right, nose tip, mouth corner on the image
# left, mouth corner on the image right. SCRFD, YuNet and RetinaFace all emit this order.
ARCFACE_TEMPLATE_112: FloatArray = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)
ARCFACE_SIZE = 112

IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB = (0.229, 0.224, 0.225)


# --- boxes and crops ------------------------------------------------------------------


def clip_box(bbox: FloatArray, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Round ``[x1, y1, x2, y2]`` outward to integers and clip to the image.

    Returns None if the clipped box is empty.
    """
    x1 = max(0, int(np.floor(float(bbox[0]))))
    y1 = max(0, int(np.floor(float(bbox[1]))))
    x2 = min(width, int(np.ceil(float(bbox[2]))))
    y2 = min(height, int(np.ceil(float(bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop(image: ImageArray, box: tuple[int, int, int, int]) -> ImageArray:
    """View of ``image`` inside an integer box (already clipped)."""
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


def _cv2() -> Any:
    try:
        import cv2  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "opencv is required for the person embedders: pip install 'recognar[person]'"
        ) from exc
    return cv2


def resize(image: ImageArray, width: int, height: int) -> ImageArray:
    """Bilinear resize (area interpolation when shrinking a lot)."""
    cv2 = _cv2()
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if (w > 2 * width and h > 2 * height) else cv2.INTER_LINEAR
    out: ImageArray = cv2.resize(image, (width, height), interpolation=interp)
    return out


def letterbox(image: ImageArray, width: int, height: int) -> tuple[ImageArray, float]:
    """Resize keeping aspect ratio into the top-left corner of a black canvas.

    Returns the canvas and the scale factor (``canvas_px = image_px * scale``).
    """
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resize(image, new_w, new_h)
    return canvas, scale


def to_nchw(
    images: Sequence[ImageArray],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    swap_rb: bool = True,
) -> F32Array:
    """Stack same-size BGR ``uint8`` images into a normalised ``float32`` NCHW batch.

    ``mean`` / ``std`` are in the units of the raw pixel values (0..255) and in the
    channel order *after* the optional BGR->RGB swap.
    """
    batch: F32Array = np.stack(images).astype(np.float32)
    if swap_rb:
        batch = batch[..., ::-1]
    m = np.asarray(mean, dtype=np.float32)
    sd = np.asarray(std, dtype=np.float32)
    normed: F32Array = ((batch - m) / sd).astype(np.float32, copy=False)
    return np.ascontiguousarray(normed.transpose(0, 3, 1, 2))


def l2_normalize_rows(x: FloatArray) -> F32Array:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


# --- 5-point alignment ----------------------------------------------------------------


def estimate_similarity(src: FloatArray, dst: FloatArray) -> FloatArray:
    """Least-squares 2-D similarity transform (rotation, uniform scale, translation)
    mapping ``src`` points onto ``dst`` points (Umeyama, 1991), without reflection.

    Args:
        src: ``(N, 2)`` source points, e.g. detected face landmarks in the frame.
        dst: ``(N, 2)`` destination points, e.g. ``ARCFACE_TEMPLATE_112``.

    Returns:
        ``(2, 3)`` affine matrix ``M`` with ``dst ~= M @ [x, y, 1]``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError(f"need matching (N>=2, 2) point sets, got {src.shape} and {dst.shape}")
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    src_var = float((src_c**2).sum() / n)
    if src_var <= 1e-12:
        raise ValueError("degenerate source points (all identical)")

    cov = dst_c.T @ src_c / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[1] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float((S * d).sum() / src_var)
    t = dst_mean - scale * R @ src_mean

    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def apply_affine(M: FloatArray, points: FloatArray) -> FloatArray:
    """Apply a ``(2, 3)`` affine matrix to ``(N, 2)`` points."""
    pts = np.asarray(points, dtype=np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def align_face(
    image: ImageArray, landmarks: FloatArray, size: int = ARCFACE_SIZE
) -> tuple[ImageArray, FloatArray]:
    """Warp the face described by 5 landmarks onto the ArcFace template.

    Args:
        image: BGR frame the landmarks refer to.
        landmarks: ``(5, 2)`` points in ``image`` pixel coordinates.
        size: output side; the template is scaled from 112.

    Returns:
        The ``size x size`` aligned BGR crop and the ``(2, 3)`` transform used.
    """
    dst = ARCFACE_TEMPLATE_112 * (size / ARCFACE_SIZE)
    M = estimate_similarity(np.asarray(landmarks, dtype=np.float64).reshape(5, 2), dst)
    cv2 = _cv2()
    aligned: ImageArray = cv2.warpAffine(
        image, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    return aligned, M


# --- ONNX Runtime ---------------------------------------------------------------------

ProviderSpec = str | tuple[str, dict[str, Any]]

_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"
_TRT = "TensorrtExecutionProvider"
_COREML = "CoreMLExecutionProvider"


def _device_index(device: str) -> int:
    _, _, idx = device.partition(":")
    return int(idx) if idx else 0


def select_providers(
    device: str | None,
    available: Sequence[str],
    trt_cache_dir: str | None = None,
) -> list[ProviderSpec]:
    """Map a Recognar device string to an ordered ONNX Runtime provider list.

    Devices: ``None`` / ``"auto"`` (CUDA, then CoreML, then CPU, whichever is available),
    ``"cpu"``, ``"cuda"`` / ``"cuda:N"``, ``"tensorrt"`` / ``"tensorrt:N"`` (Jetson / dGPU,
    FP16 with an engine cache), ``"coreml"`` or ``"mps"`` (Apple; ORT has no MPS provider,
    CoreML is its Apple-GPU/ANE path). CPU is always appended as the fallback.

    Raises:
        ValueError: unknown device string, or the requested provider is not available.
    """
    dev = (device or "auto").lower()
    avail = set(available)

    def need(name: str) -> None:
        if name not in avail:
            raise ValueError(
                f"device {device!r} needs {name}, available providers: {sorted(avail)}"
            )

    if dev == "auto":
        for name in (_CUDA, _COREML):
            if name in avail:
                return [name, _CPU]
        return [_CPU]
    if dev == "cpu":
        return [_CPU]
    if dev == "cuda" or dev.startswith("cuda:"):
        need(_CUDA)
        return [(_CUDA, {"device_id": _device_index(dev)}), _CPU]
    if dev == "tensorrt" or dev.startswith("tensorrt:"):
        need(_TRT)
        idx = _device_index(dev)
        trt_opts: dict[str, Any] = {"device_id": idx, "trt_fp16_enable": True}
        if trt_cache_dir:
            trt_opts["trt_engine_cache_enable"] = True
            trt_opts["trt_engine_cache_path"] = trt_cache_dir
        providers: list[ProviderSpec] = [(_TRT, trt_opts)]
        if _CUDA in avail:
            providers.append((_CUDA, {"device_id": idx}))
        providers.append(_CPU)
        return providers
    if dev in ("coreml", "mps"):
        need(_COREML)
        return [_COREML, _CPU]
    raise ValueError(f"unknown device {device!r}")


def create_session(
    path: str | Path, device: str | None = None, trt_cache_dir: str | None = None
) -> Any:
    """Create an ``onnxruntime.InferenceSession`` on the requested device."""
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "onnxruntime is required for ONNX backends: pip install 'recognar[person]' "
            "(or onnxruntime-gpu / the JetPack wheel on CUDA devices)"
        ) from exc
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(missing_weight_message(p, "model"))
    providers = select_providers(device, ort.get_available_providers(), trt_cache_dir)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(p), sess_options=opts, providers=providers)


def fixed_batch_size(session: Any) -> int | None:
    """The model's static batch dimension, or None if it is dynamic."""
    dim = session.get_inputs()[0].shape[0]
    return dim if isinstance(dim, int) and dim > 0 else None


def run_batched(session: Any, batch: F32Array, max_batch: int = 32) -> list[F32Array]:
    """Run a single-input model on an NCHW batch, chunking to the model's static batch
    size (often 1 for exported models) or ``max_batch``. Returns every model output,
    concatenated along the batch axis."""
    input_name = session.get_inputs()[0].name
    fixed = fixed_batch_size(session)
    step = fixed if fixed is not None else max(1, max_batch)
    chunks: list[list[F32Array]] = []
    for start in range(0, len(batch), step):
        part = batch[start : start + step]
        n = len(part)
        if fixed is not None and n < fixed:
            pad = np.zeros((fixed - n, *part.shape[1:]), dtype=part.dtype)
            part = np.concatenate([part, pad])
        outs = session.run(None, {input_name: part})
        chunks.append([np.asarray(o, dtype=np.float32)[:n] for o in outs])
    if not chunks:
        return []
    return [np.concatenate([c[i] for c in chunks]) for i in range(len(chunks[0]))]


def file_fingerprint(path: str | Path, length: int = 8) -> str:
    """Short SHA-256 of a weights file, used to version ``model_name`` by content so
    embeddings from different weights are never compared."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def default_model_name(path: str | Path) -> str:
    """``<file stem>@<sha256 prefix>``, e.g. ``w600k_r50@1a2b3c4d``."""
    return f"{Path(path).stem}@{file_fingerprint(path)}"
