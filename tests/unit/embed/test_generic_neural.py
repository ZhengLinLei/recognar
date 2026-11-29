"""Torch and ONNX backbones with tiny randomly initialised networks (no downloads)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recognar.core.types import Detection, Frame
from recognar.embed.generic import GenericEmbedder, NeuralSettings, ObjectCrop

torch = pytest.importorskip("torch")
neural = pytest.importorskip("recognar.embed._generic_neural")

SETTINGS = NeuralSettings(input_size=(28, 28))


class TinyTokens(torch.nn.Module):  # type: ignore[misc]
    """Patchify conv + CLS token: outputs (B, 1 + 4, 8) like a ViT."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = torch.nn.Conv2d(3, 8, kernel_size=14, stride=14)
        self.cls = torch.nn.Parameter(torch.randn(1, 1, 8))

    def forward(self, x: Any) -> Any:
        p = self.patch(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls.expand(x.shape[0], -1, -1) + p.mean(1, keepdim=True), p], 1)


def _crops(n: int = 3) -> list[ObjectCrop]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        img = rng.integers(0, 256, (30 + 7 * i, 40, 3), dtype=np.uint8)
        out.append(ObjectCrop(img, None, 1.0))
    return out


def _tiny_backbone(pooling: str = "cls") -> Any:
    torch.manual_seed(0)
    module = TinyTokens()
    settings = SETTINGS.model_copy(update={"pooling": pooling})
    return neural.TorchBackbone(module, module, "tiny@1", settings)


@pytest.mark.parametrize(("pooling", "dim"), [("cls", 8), ("mean", 8), ("gem", 8), ("cls_gem", 16)])
def test_torch_backbone_pooling(pooling: str, dim: int) -> None:
    bb = _tiny_backbone(pooling)
    assert bb.name == f"tiny@1:{pooling}28x28"
    feats = bb.extract(_crops())
    assert feats.shape == (3, dim) and feats.dtype == np.float32
    # Batch-independent.
    single = np.concatenate([bb.extract([c]) for c in _crops()])
    np.testing.assert_allclose(feats, single, atol=1e-5)
    assert bb.extract([]).shape[0] == 0


def test_torch_backbone_in_embedder() -> None:
    rng = np.random.default_rng(1)
    frame = Frame(image=rng.integers(0, 256, (100, 120, 3), dtype=np.uint8), timestamp=0.0)
    dets = [
        Detection(np.array([0.0, 0.0, 50.0, 60.0]), "cart", 0.9),
        Detection(np.array([0.0, 0.0, 5.0, 5.0]), "cart", 0.9),
    ]
    out = GenericEmbedder(_tiny_backbone()).embed(frame, dets)
    assert out[0] is not None and out[1] is None
    assert out[0].model == "tiny@1:cls28x28"


def test_timm_vit_backbone() -> None:
    timm_vit = pytest.importorskip("timm.models.vision_transformer")
    vit = timm_vit.VisionTransformer(
        img_size=28, patch_size=14, embed_dim=16, depth=1, num_heads=2, num_classes=0
    )
    bb = neural.build_vit_backbone(vit, "tinyvit@1", SETTINGS.model_copy(update={"pooling": "gem"}))
    assert bb.extract(_crops(2)).shape == (2, 16)


def test_onnx_export_matches_torch(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    bb = _tiny_backbone("cls_gem")
    path = neural.export_onnx(bb, tmp_path / "tiny.onnx")
    ort_bb = neural.OnnxBackbone(path)
    # Settings and model id come from the ONNX metadata.
    assert ort_bb.settings == bb.settings
    assert ort_bb.name == bb.name
    crops = _crops(5)  # batch size differs from the export dummy (dynamic axis)
    np.testing.assert_allclose(ort_bb.extract(crops), bb.extract(crops), atol=1e-4)
    # Explicit overrides win.
    other = neural.OnnxBackbone(path, settings=SETTINGS, model_id="x@2")
    assert other.name == "x@2:cls28x28"


def test_missing_weights_raise_without_download(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        neural.load_dinov2_torch(tmp_path / "missing.safetensors")
    with pytest.raises(FileNotFoundError):
        neural.load_torchscript(tmp_path / "missing.pt", "x@1")
    with pytest.raises(FileNotFoundError):
        neural.OnnxBackbone(tmp_path / "missing.onnx")


def test_torchscript_loader(tmp_path: Path) -> None:
    torch.manual_seed(0)
    path = tmp_path / "tiny.pt"
    torch.jit.trace(TinyTokens(), torch.zeros(1, 3, 28, 28)).save(str(path))
    bb = neural.load_torchscript(path, "tiny_ts@1", SETTINGS)
    assert bb.extract(_crops(2)).shape == (2, 8)


DINOV2 = os.environ.get("RECOGNAR_DINOV2_WEIGHTS", "")


@pytest.mark.integration
@pytest.mark.skipif(not Path(DINOV2).is_file(), reason="RECOGNAR_DINOV2_WEIGHTS not set")
def test_real_dinov2_weights() -> None:
    bb = neural.load_dinov2_torch(DINOV2)
    feats = bb.extract(_crops(2))
    assert feats.shape == (2, 384)
