"""Neural backbones for the generic embedder: PyTorch, ONNX Runtime and ONNX export.

Everything heavy (``torch``, ``timm``, ``open_clip``, ``onnx``, ``onnxruntime``) is imported
lazily inside functions, so importing this module is cheap. No function here downloads
anything: weights paths are mandatory and must exist on disk.

Install with ``pip install 'recognar[generic]'`` (``open_clip_torch`` only for CLIP).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from recognar.embed.generic import (
    CLIP_SETTINGS,
    DINOV2_SETTINGS,
    F32Array,
    NeuralSettings,
    ObjectCrop,
    pool_features,
    preprocess_batch,
)

_META_KEY = "recognar.generic"
_META_ID_KEY = "recognar.model_id"


def _require(module: str, pip_spec: str = "'recognar[generic]'") -> Any:
    import importlib  # noqa: PLC0415

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(f"{module} is required: pip install {pip_spec}") from exc


def _existing(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(
            f"weights file {p} not found (Recognar never downloads weights; see "
            "docs/modules/generic.md for where to get them)"
        )
    return p


def _backbone_name(model_id: str, settings: NeuralSettings) -> str:
    h, w = settings.input_size
    return f"{model_id}:{settings.pooling}{h}x{w}"


class TorchBackbone:
    """Runs a PyTorch module on letterboxed crops.

    Args:
        forward: callable ``(B, 3, H, W) tensor -> (B, D) | (B, T, D) | (B, C, h, w)``,
            e.g. ``vit.forward_features`` (tokens) or ``clip.encode_image`` (global).
        module: the ``nn.Module`` owning ``forward`` (moved to ``device``, set to eval).
        model_id: identifier *with version* of the weights, e.g. ``"dinov2_vits14@1"``.
            The backbone ``name`` adds the pooling and input size.
        settings: preprocessing and pooling.
        device: torch device string (``"cpu"``, ``"cuda:0"``, ``"mps"``).
        half: run in float16 (CUDA only).
    """

    def __init__(
        self,
        forward: Callable[[Any], Any],
        module: Any,
        model_id: str,
        settings: NeuralSettings = DINOV2_SETTINGS,
        device: str = "cpu",
        half: bool = False,
    ) -> None:
        torch = _require("torch")
        self._torch = torch
        self._device = torch.device(device)
        self._half = half
        module.eval()
        module.to(self._device)
        if half:
            module.half()
        self._module = module
        self._forward = forward
        self._settings = settings
        self._model_id = model_id
        self._name = _backbone_name(model_id, settings)

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def settings(self) -> NeuralSettings:
        return self._settings

    @property
    def device(self) -> Any:
        return self._device

    @property
    def half(self) -> bool:
        return self._half

    @property
    def module(self) -> Any:
        return self._module

    @property
    def forward(self) -> Callable[[Any], Any]:
        return self._forward

    def raw(self, batch: F32Array) -> F32Array:
        """Backbone output (before pooling) for a preprocessed ``(N, 3, H, W)`` batch."""
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(batch)).to(self._device)
        if self._half:
            x = x.half()
        with torch.inference_mode():
            y = self._forward(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        return np.asarray(y.float().cpu().numpy(), dtype=np.float32)

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        return pool_features(self.raw(preprocess_batch(crops, self._settings)), self._settings)


class OnnxBackbone:
    """Runs an ONNX model (exported with :func:`export_onnx` or any compatible model).

    Settings and ``model_id`` are read from the model metadata written by
    :func:`export_onnx` unless given explicitly.

    Args:
        path: ``.onnx`` file.
        settings: preprocessing / pooling; default = from metadata, else DINOv2 defaults.
        model_id: identifier with version; default = from metadata, else the file stem.
        providers: ONNX Runtime execution providers (default: CPU).
    """

    def __init__(
        self,
        path: str | Path,
        settings: NeuralSettings | None = None,
        model_id: str | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        ort = _require("onnxruntime")
        p = _existing(path)
        self._session = ort.InferenceSession(
            str(p), providers=list(providers or ["CPUExecutionProvider"])
        )
        meta: dict[str, str] = dict(self._session.get_modelmeta().custom_metadata_map)
        if settings is None:
            settings = (
                NeuralSettings.model_validate(json.loads(meta[_META_KEY]))
                if _META_KEY in meta
                else DINOV2_SETTINGS
            )
        self._settings = settings
        self._model_id = model_id or meta.get(_META_ID_KEY) or p.stem
        self._name = _backbone_name(self._model_id, settings)
        self._input = str(self._session.get_inputs()[0].name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def settings(self) -> NeuralSettings:
        return self._settings

    def raw(self, batch: F32Array) -> F32Array:
        outputs = self._session.run(None, {self._input: np.ascontiguousarray(batch)})
        return np.asarray(outputs[0], dtype=np.float32)

    def extract(self, crops: Sequence[ObjectCrop]) -> F32Array:
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        return pool_features(self.raw(preprocess_batch(crops, self._settings)), self._settings)


def export_onnx(backbone: TorchBackbone, path: str | Path, opset: int = 17) -> Path:
    """Export ``backbone`` (its forward, *before* pooling) to ONNX with a dynamic batch axis.

    Pooling stays outside the graph (shared NumPy code), so one export serves every
    pooling mode. Preprocessing settings and ``model_id`` are stored as model metadata.
    """
    torch = _require("torch")
    onnx = _require("onnx")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    forward = backbone.forward

    class _Wrapper(torch.nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self, owner: Any) -> None:
            super().__init__()
            self.owner = owner

        def forward(self, x: Any) -> Any:
            y = forward(x)
            return y[0] if isinstance(y, (tuple, list)) else y

    module = backbone.module.float().cpu().eval()
    h, w = backbone.settings.input_size
    dummy = torch.zeros(2, 3, h, w, dtype=torch.float32)
    torch.onnx.export(
        _Wrapper(module),
        (dummy,),
        str(out),
        input_names=["images"],
        output_names=["features"],
        dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    model = onnx.load(str(out))
    for key, value in (
        (_META_KEY, backbone.settings.model_dump_json()),
        (_META_ID_KEY, backbone.model_id),
    ):
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, str(out))
    # Move the module back where the backbone runs it.
    backbone.module.to(backbone.device)
    if backbone.half:
        backbone.module.half()
    return out


# --- Loaders for known models ---------------------------------------------------------


def build_vit_backbone(
    vit: Any,
    model_id: str,
    settings: NeuralSettings = DINOV2_SETTINGS,
    device: str = "cpu",
    half: bool = False,
) -> TorchBackbone:
    """Wrap a timm ``VisionTransformer`` (tokens from ``forward_features``)."""
    prefix = int(getattr(vit, "num_prefix_tokens", settings.num_prefix_tokens))
    if prefix != settings.num_prefix_tokens:
        settings = settings.model_copy(update={"num_prefix_tokens": prefix})
    return TorchBackbone(vit.forward_features, vit, model_id, settings, device, half)


def load_dinov2_torch(
    weights_path: str | Path,
    arch: str = "vit_small_patch14_dinov2",
    model_id: str = "dinov2_vits14@1",
    settings: NeuralSettings = DINOV2_SETTINGS,
    device: str = "cpu",
    half: bool = False,
) -> TorchBackbone:
    """DINOv2 through ``timm`` from a local checkpoint (never downloads).

    ``weights_path`` may be the timm/HF ``model.safetensors`` of
    ``timm/vit_small_patch14_dinov2.lvd142m`` or Meta's original
    ``dinov2_vits14_pretrain.pth`` (timm converts the keys and resamples the position
    embedding to ``settings.input_size``).
    """
    timm = _require("timm")
    p = _existing(weights_path)
    vit = timm.create_model(
        arch,
        pretrained=True,
        pretrained_cfg_overlay={"file": str(p), "hf_hub_id": None, "url": None},
        num_classes=0,
        img_size=settings.input_size,
    )
    return build_vit_backbone(vit, model_id, settings, device, half)


def load_clip_torch(
    weights_path: str | Path,
    arch: str = "ViT-B-32",
    model_id: str = "clip_vitb32@1",
    settings: NeuralSettings = CLIP_SETTINGS,
    device: str = "cpu",
    half: bool = False,
) -> TorchBackbone:
    """CLIP image encoder through ``open_clip`` from a local checkpoint (never downloads)."""
    open_clip = _require("open_clip", "open_clip_torch")
    p = _existing(weights_path)
    model = open_clip.create_model(arch, pretrained=str(p), device="cpu")
    visual = model.visual
    return TorchBackbone(visual, visual, model_id, settings, device, half)


def load_torchscript(
    path: str | Path,
    model_id: str,
    settings: NeuralSettings = DINOV2_SETTINGS,
    device: str = "cpu",
    half: bool = False,
) -> TorchBackbone:
    """Any TorchScript module whose ``forward`` maps images to features or tokens."""
    torch = _require("torch")
    module = torch.jit.load(str(_existing(path)), map_location="cpu")
    return TorchBackbone(module, module, model_id, settings, device, half)


__all__ = [
    "OnnxBackbone",
    "TorchBackbone",
    "build_vit_backbone",
    "export_onnx",
    "load_clip_torch",
    "load_dinov2_torch",
    "load_torchscript",
]
