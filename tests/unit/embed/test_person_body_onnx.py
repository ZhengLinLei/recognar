"""ONNX Runtime plumbing tested with tiny randomly-initialised models built in-process."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from recognar.embed._crops import default_model_name, run_batched, select_providers

CPU, CUDA, TRT, COREML = (
    "CPUExecutionProvider",
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "CoreMLExecutionProvider",
)


def test_select_providers() -> None:
    assert select_providers("cpu", [CPU, CUDA]) == [CPU]
    assert select_providers(None, [CPU]) == [CPU]
    assert select_providers("auto", [COREML, CPU]) == [COREML, CPU]
    assert select_providers("auto", [CUDA, COREML, CPU]) == [CUDA, CPU]
    assert select_providers("cuda:1", [CUDA, CPU]) == [(CUDA, {"device_id": 1}), CPU]
    assert select_providers("mps", [COREML, CPU]) == [COREML, CPU]
    trt = select_providers("tensorrt", [TRT, CUDA, CPU], trt_cache_dir="/tmp/trt")
    assert trt[0][0] == TRT and trt[1] == (CUDA, {"device_id": 0}) and trt[2] == CPU
    assert trt[0][1]["trt_fp16_enable"] and trt[0][1]["trt_engine_cache_path"] == "/tmp/trt"
    with pytest.raises(ValueError):
        select_providers("cuda", [CPU])
    with pytest.raises(ValueError):
        select_providers("tpu", [CPU])


def _tiny_model(path: Path, h: int, w: int, dim: int, batch: int | str) -> Path:
    """(N, 3, h, w) -> GlobalAveragePool -> Flatten -> MatMul(3 x dim)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    weight = np.random.default_rng(0).standard_normal((3, dim)).astype(np.float32)
    nodes = [
        helper.make_node("GlobalAveragePool", ["x"], ["p"]),
        helper.make_node("Flatten", ["p"], ["f"]),
        helper.make_node("MatMul", ["f", "W"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, 3, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [batch, dim])],
        [numpy_helper.from_array(weight, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


@pytest.fixture
def ort() -> object:
    return pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("batch", ["N", 1])
def test_body_backend_with_tiny_model(tmp_path: Path, ort: object, batch: int | str) -> None:
    pytest.importorskip("cv2")
    from recognar.embed.person_body import OnnxReidBackend, PersonBodyEmbedder  # noqa: PLC0415

    path = _tiny_model(tmp_path / "reid.onnx", 256, 128, 16, batch)
    backend = OnnxReidBackend(path, device="cpu", max_batch=2)
    assert backend.input_size == (256, 128)
    assert backend.model_name == default_model_name(path)
    crops = [np.full((h, 50, 3), v, np.uint8) for h, v in ((100, 10), (200, 120), (300, 250))]
    raw = backend.embed(crops)
    assert raw.shape == (3, 16)
    # Per-crop result must not depend on batching.
    np.testing.assert_allclose(raw[1], backend.embed([crops[1]])[0], rtol=1e-5)
    vecs = PersonBodyEmbedder(backend).embed_crops(crops)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-6)


def test_face_recognizer_with_tiny_model(tmp_path: Path, ort: object) -> None:
    pytest.importorskip("cv2")
    from recognar.embed.face import OnnxFaceRecognizer  # noqa: PLC0415

    path = _tiny_model(tmp_path / "arc.onnx", 112, 112, 64, "N")
    rec = OnnxFaceRecognizer(path, device="cpu", preset="arcface", model_name="tiny@1")
    assert rec.model_name == "tiny@1" and rec.input_size == 112
    faces = [np.full((112, 112, 3), v, np.uint8) for v in (0, 127, 255)]
    assert rec.embed(faces).shape == (3, 64)
    with pytest.raises(ValueError):
        OnnxFaceRecognizer(path, preset="nope")  # type: ignore[arg-type]


def test_verify_helpers(tmp_path: Path, ort: object) -> None:
    pytest.importorskip("cv2")
    from recognar.embed.person_body import verify_body_model  # noqa: PLC0415

    info = verify_body_model(_tiny_model(tmp_path / "r.onnx", 256, 128, 128, "N"))
    assert info["embedding_dim"] == 128
    with pytest.raises(ValueError):
        verify_body_model(_tiny_model(tmp_path / "s.onnx", 256, 128, 8, "N"))  # dim < 64


def test_run_batched_pads_fixed_batch(tmp_path: Path, ort: object) -> None:
    from recognar.embed._crops import create_session  # noqa: PLC0415

    sess = create_session(_tiny_model(tmp_path / "f.onnx", 4, 4, 5, 2), "cpu")
    out = run_batched(sess, np.ones((3, 3, 4, 4), np.float32))
    assert out[0].shape == (3, 5)


def test_missing_file(tmp_path: Path, ort: object) -> None:
    from recognar.embed._crops import create_session  # noqa: PLC0415

    with pytest.raises(FileNotFoundError):
        create_session(tmp_path / "missing.onnx")
