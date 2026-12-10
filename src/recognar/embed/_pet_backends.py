"""Inference backends for the pet embedders: ONNX Runtime and PyTorch/timm.

A backend maps a normalised ``(N, 3, H, W)`` float32 batch to raw ``(N, D)`` features. The
heavy libraries (``onnxruntime``, ``torch``, ``timm``) are imported lazily inside the
backends. Weights are always given as a local path: nothing is ever downloaded.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from recognar.weights import missing_weight_message

F32 = npt.NDArray[np.float32]


@runtime_checkable
class FeatureBackend(Protocol):
    """Runs a feature extractor on a preprocessed batch."""

    def __call__(self, batch: F32) -> F32:
        """``(N, 3, H, W)`` float32 -> ``(N, D)`` float32 (not normalised)."""
        ...


def _as_features(out: Any, n: int) -> F32:
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[2:] == (1, 1):  # (N, D, 1, 1) pooled conv output
        arr = arr[:, :, 0, 0]
    if arr.ndim == 3:  # (N, tokens, D) -> CLS token
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ValueError(f"backend output must be (N, D) with N={n}, got {arr.shape}")
    return arr


class OnnxBackend:
    """ONNX Runtime backend. Supports models with a dynamic or a fixed batch dimension.

    Args:
        model_path: local ``.onnx`` file (required, never downloaded).
        providers: ORT execution providers, e.g. ``["CUDAExecutionProvider",
            "CPUExecutionProvider"]``. None = ``["CPUExecutionProvider"]``.
        output_name: which graph output holds the embedding (default: the first one).
        intra_op_threads: ORT intra-op thread count (0 = ORT default).
    """

    def __init__(
        self,
        model_path: str | Path,
        providers: Sequence[str] | None = None,
        output_name: str | None = None,
        intra_op_threads: int = 0,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(missing_weight_message(path, "ONNX model"))
        import onnxruntime as ort  # noqa: PLC0415

        opts = ort.SessionOptions()
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        self._session = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        self._input_name: str = inp.name
        batch_dim = inp.shape[0]
        self._fixed_batch: int | None = batch_dim if isinstance(batch_dim, int) else None
        outputs = [o.name for o in self._session.get_outputs()]
        if output_name is not None and output_name not in outputs:
            raise ValueError(f"output {output_name!r} not in model outputs {outputs}")
        self._output_name: str = output_name or outputs[0]
        self._input_hw: tuple[int | None, int | None] = (
            inp.shape[2] if isinstance(inp.shape[2], int) else None,
            inp.shape[3] if isinstance(inp.shape[3], int) else None,
        )

    @property
    def input_hw(self) -> tuple[int | None, int | None]:
        """Static ``(H, W)`` of the model input (None for dynamic axes)."""
        return self._input_hw

    def _run(self, batch: F32) -> F32:
        out = self._session.run([self._output_name], {self._input_name: batch})[0]
        return _as_features(out, batch.shape[0])

    def __call__(self, batch: F32) -> F32:
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        fb = self._fixed_batch
        if fb is None or fb == batch.shape[0]:
            return self._run(batch)
        # Fixed-batch model: run in chunks of ``fb`` and zero-pad the last one.
        feats: list[F32] = []
        for start in range(0, batch.shape[0], fb):
            chunk = batch[start : start + fb]
            n = chunk.shape[0]
            if n < fb:
                pad = np.zeros((fb - n, *chunk.shape[1:]), dtype=np.float32)
                chunk = np.concatenate([chunk, pad])
            feats.append(self._run(chunk)[:n])
        return np.concatenate(feats)


class TorchBackend:
    """PyTorch backend around any ``nn.Module`` returning ``(N, D)`` (or CLS-first tokens).

    Use :meth:`from_timm` to build a timm architecture and load local weights.
    """

    def __init__(self, module: Any, device: str | None = None, half: bool = False) -> None:
        import torch  # noqa: PLC0415

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._device = torch.device(device)
        self._half = half and self._device.type == "cuda"
        module = module.to(self._device).eval()
        self.module: Any = module.half() if self._half else module

    @classmethod
    def from_timm(
        cls,
        arch: str,
        weights_path: str | Path,
        img_size: int | None = None,
        device: str | None = None,
        half: bool = False,
        strict: bool = True,
        model_kwargs: dict[str, Any] | None = None,
    ) -> TorchBackend:
        """Build ``timm.create_model(arch, pretrained=False, num_classes=0)`` and load
        ``weights_path`` (``.safetensors`` or a torch checkpoint).

        ``img_size`` (ViTs only) changes the input resolution; absolute position
        embeddings in the checkpoint are resampled with timm's own checkpoint filter.
        ``model_kwargs`` are passed to ``timm.create_model`` (e.g. ``depth`` for tests).
        """
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(missing_weight_message(path))
        import timm  # noqa: PLC0415

        kwargs: dict[str, Any] = dict(model_kwargs or {})
        kwargs.update(pretrained=False, num_classes=0)
        if img_size is not None:
            kwargs["img_size"] = img_size
        model = timm.create_model(arch, **kwargs)
        state = load_state_dict(path)
        filter_fn = getattr(sys.modules[type(model).__module__], "checkpoint_filter_fn", None)
        if filter_fn is not None:
            state = filter_fn(state, model)
        # Drop any classifier head left in the checkpoint (we use num_classes=0).
        state = {
            k: v for k, v in state.items() if not k.startswith(("head.", "fc.", "classifier."))
        }
        model.load_state_dict(state, strict=strict)
        return cls(model, device=device, half=half)

    def __call__(self, batch: F32) -> F32:
        torch = self._torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self._device)
            if self._half:
                x = x.half()
            out = self.module(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            arr = out.float().cpu().numpy()
        return _as_features(arr, batch.shape[0])


def load_state_dict(path: Path) -> dict[str, Any]:
    """Load a state dict from ``.safetensors`` or a torch checkpoint (weights only)."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file  # noqa: PLC0415

        return dict(load_file(str(path)))
    import torch  # noqa: PLC0415

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "teacher"):
        if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
            ckpt = ckpt[key]
            break
    return {str(k).removeprefix("module."): v for k, v in ckpt.items()}


def export_onnx(
    module: Any,
    path: str | Path,
    input_hw: tuple[int, int] = (224, 224),
    opset: int = 17,
    dynamic_batch: bool = True,
    dynamo: bool = False,
) -> Path:
    """Export a feature extractor to ONNX with input ``images`` and output ``features``.

    Uses the TorchScript exporter by default (``dynamo=False``): it is deprecated in
    recent PyTorch but needs no ``onnxscript`` and handles timm ViTs/Swins reliably.
    """
    import torch  # noqa: PLC0415

    out = Path(path)
    module = module.eval().cpu()
    dummy = torch.zeros(1, 3, *input_hw, dtype=torch.float32)
    dynamic_axes = {"images": {0: "batch"}, "features": {0: "batch"}} if dynamic_batch else None
    torch.onnx.export(
        module,
        (dummy,),
        str(out),
        input_names=["images"],
        output_names=["features"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        dynamo=dynamo,
    )
    return out
