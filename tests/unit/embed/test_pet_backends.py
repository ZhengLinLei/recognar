"""Backend tests with tiny models created at runtime (nothing is downloaded)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recognar.core.types import Detection, Frame, Modality
from recognar.embed._pet_backends import FeatureBackend, OnnxBackend, _as_features
from recognar.embed.pet import PetBodyEmbedder, PetBodySettings


def _tiny_onnx(path: Path, batch: int | str = "batch", out_dim: int = 8, hw: int = 32) -> Path:
    """Conv(3->out_dim, 3x3) -> ReLU -> GlobalAveragePool -> Flatten, random weights."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((out_dim, 3, 3, 3)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.standard_normal(out_dim).astype(np.float32), "b")
    nodes = [
        helper.make_node("Conv", ["images", "w", "b"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("GlobalAveragePool", ["r"], ["p"]),
        helper.make_node("Flatten", ["p"], ["features"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [batch, 3, hw, hw])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [batch, out_dim])],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _frame() -> Frame:
    img = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    return Frame(image=img, timestamp=0.0)


def _dets(n: int) -> list[Detection]:
    return [
        Detection(
            bbox_xyxy=np.array([10.0 + 20 * i, 10.0, 110.0 + 20 * i, 150.0]),
            cls="dog",
            score=0.9,
            track_id=i,
        )
        for i in range(n)
    ]


def test_as_features_shapes() -> None:
    assert _as_features(np.ones((2, 5)), 2).shape == (2, 5)
    assert _as_features(np.ones((2, 5, 1, 1)), 2).shape == (2, 5)
    tokens = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    np.testing.assert_array_equal(_as_features(tokens, 2), tokens[:, 0])
    with pytest.raises(ValueError):
        _as_features(np.ones((3, 5)), 2)


def test_onnx_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OnnxBackend(tmp_path / "nope.onnx")


def test_onnx_backend_dynamic_batch(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    backend = OnnxBackend(_tiny_onnx(tmp_path / "tiny.onnx"))
    assert isinstance(backend, FeatureBackend)
    assert backend.input_hw == (32, 32)
    x = np.random.default_rng(1).standard_normal((5, 3, 32, 32)).astype(np.float32)
    out = backend(x)
    assert out.shape == (5, 8)
    assert out.dtype == np.float32
    np.testing.assert_allclose(backend(x[2:3]), out[2:3], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="output"):
        OnnxBackend(tmp_path / "tiny.onnx", output_name="missing")


def test_onnx_backend_fixed_batch_is_chunked(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    dyn = OnnxBackend(_tiny_onnx(tmp_path / "dyn.onnx"))
    fixed = OnnxBackend(_tiny_onnx(tmp_path / "fixed.onnx", batch=4))
    x = np.random.default_rng(2).standard_normal((6, 3, 32, 32)).astype(np.float32)
    np.testing.assert_allclose(fixed(x), dyn(x), rtol=1e-5, atol=1e-6)


def test_pet_body_from_onnx_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    path = _tiny_onnx(tmp_path / "tiny.onnx")
    settings = PetBodySettings(model_name="tiny@1", input_size=(32, 32), batch_size=2)
    emb = PetBodyEmbedder.from_onnx(path, settings)
    out = emb.embed(_frame(), _dets(5))
    assert len(out) == 5
    for e in out:
        assert e is not None
        assert e.modality is Modality.PET_BODY
        assert e.vector.shape == (8,)
        assert np.linalg.norm(e.vector) == pytest.approx(1.0, abs=1e-5)
    proj_path = tmp_path / "proj.npy"
    np.save(proj_path, np.eye(8, 4, dtype=np.float32))
    projected = PetBodyEmbedder.from_onnx(path, settings, projection_path=proj_path)
    e0 = projected.embed(_frame(), _dets(1))[0]
    assert e0 is not None
    assert e0.vector.shape == (4,)


# --- Torch ---------------------------------------------------------------------------------


def _tiny_torch_module() -> Any:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
    )


def test_torch_backend_and_onnx_export_match(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from recognar.embed._pet_backends import TorchBackend, export_onnx  # noqa: PLC0415

    module = _tiny_torch_module()
    tb = TorchBackend(module, device="cpu")
    x = np.random.default_rng(3).standard_normal((3, 3, 32, 32)).astype(np.float32)
    ref = tb(x)
    assert ref.shape == (3, 8)
    path = export_onnx(module, tmp_path / "exported.onnx", input_hw=(32, 32))
    np.testing.assert_allclose(OnnxBackend(path)(x), ref, rtol=1e-4, atol=1e-5)


def test_torch_backend_from_timm_resamples_vit(tmp_path: Path) -> None:
    timm = pytest.importorskip("timm")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file  # noqa: PLC0415

    from recognar.embed._pet_backends import TorchBackend  # noqa: PLC0415

    src = timm.create_model(
        "vit_tiny_patch16_224", pretrained=False, num_classes=0, depth=2, img_size=64
    )
    weights = tmp_path / "vit.safetensors"
    save_file({k: v.contiguous() for k, v in src.state_dict().items()}, str(weights))
    with pytest.raises(FileNotFoundError):
        TorchBackend.from_timm("vit_tiny_patch16_224", tmp_path / "missing.safetensors")
    # Checkpoint trained at 64 px, loaded at 32 px: pos_embed must be resampled.
    backend = TorchBackend.from_timm(
        "vit_tiny_patch16_224", weights, img_size=32, device="cpu", model_kwargs={"depth": 2}
    )
    out = backend(np.zeros((2, 3, 32, 32), dtype=np.float32))
    assert out.shape == (2, 192)
    assert np.all(np.isfinite(out))
