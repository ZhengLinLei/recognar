# Person re-identification embeddings (WP-C)

Modules: `src/recognar/embed/face.py`, `person_body.py`, `quality.py`, `_crops.py`.
Extra: `pip install -e '.[person]'` (OpenCV, onnxruntime, onnx).

Use case: a robot guards a server room with one authorised person. Face embeddings are the
**long-term** evidence (stable across days and clothes); body / clothing embeddings are
**same-day** evidence (the resolver decays them with `body_half_life_s`).

Both classes implement `core.interfaces.Embedder`, support class `person` by default
(`settings.classes`), and return one `Embedding | None` per input detection, with
L2-normalised `float32` vectors and a `quality` in `[0, 1]`.

## FaceEmbedder (`Modality.FACE`)

```python
from recognar.embed.face import FaceEmbedder, OnnxFaceRecognizer, ScrfdDetector
emb = FaceEmbedder(
    ScrfdDetector("weights/det_10g.onnx", device="cuda"),
    OnnxFaceRecognizer("weights/w600k_r50.onnx", device="cuda", preset="arcface"),
)
```

Per frame:

1. **Head region** per person. With YOLO-pose keypoints (COCO order: nose, eyes, ears) the
   region is a square around the visible head keypoints; if nose and both eyes are below
   `keypoint_threshold` the person faces away and gets `None` without running the face
   detector. Without keypoints: the top `max(bbox_w, 0.4 * bbox_h)` of the box (+10 %).
2. **Face detection** on all head crops in one `FaceDetector.detect` call; keeps the
   highest-score face whose centre is inside the person box.
3. **Alignment**: Umeyama least-squares similarity (no reflection) from the 5 landmarks to
   the ArcFace 112x112 template, `cv2.warpAffine` from the full frame.
4. **Quality gate**: face short side `< min_face_px` (32) or `face_quality < min_quality`
   (0.3) -> `None`.
5. **Recognition** of all faces in one `FaceRecognizer.embed` call (optional flip TTA).

`model_name` is the recogniser's name, by default `<file stem>@<sha256[:8]>` so embeddings
from different weights are never compared. `embed_image(image)` embeds the most prominent
face of a whole photo (enrolment, LFW benchmark).

Backends (protocols `FaceDetector`, `FaceRecognizer`; swap freely):

| Class | Model | Notes |
|---|---|---|
| `ScrfdDetector` | InsightFace SCRFD ONNX with keypoints (9 or 15 outputs) | onnxruntime; letterbox to `input_size` (320x320 default, model's static size wins) |
| `YuNetDetector` | OpenCV Zoo YuNet | `cv2.FaceDetectorYN`, native resolution, CPU |
| `OnnxFaceRecognizer(preset="arcface")` | InsightFace ArcFace (`w600k_r50`, `glintr100`) | RGB, `(x-127.5)/127.5` |
| `OnnxFaceRecognizer(preset="sface")` | OpenCV Zoo SFace | RGB, raw 0..255, 128-d |

## PersonBodyEmbedder (`Modality.BODY`)

```python
from recognar.embed.person_body import OnnxReidBackend, PersonBodyEmbedder
emb = PersonBodyEmbedder(OnnxReidBackend("weights/osnet_x1_0_market1501.onnx", device="cuda"))
```

Crop (clipped bbox) -> resize 256x128 (H x W) -> RGB -> ImageNet mean/std -> NCHW; all
crops of the frame in **one** backend call (chunked to the model's static batch size, or
`max_batch` = 32). Boxes shorter than 48 px / narrower than 16 px or with
`body_quality < 0.2` give `None`. `embed_crops(crops)` embeds ready-made crops without
gating (enrolment, Market-1501 benchmark). For CLIP-ReID pass the CLIP mean/std.

## Quality (`quality.py`)

All components are in `[0, 1]`; the result is their **geometric mean** (a single 0 zeroes
it). Defaults (heuristics, tune on site data):

| Component | 0 at | 1 at |
|---|---|---|
| face size (bbox short side) | 24 px | 80 px |
| face blur (Laplacian variance, aligned 112x112) | 10 | 100 |
| face yaw: nose offset / inter-ocular distance (roll removed) | 0.6 | 0 |
| face pitch: eye-nose / eye-mouth ratio minus frontal (0.495) | 0.35 | 0 |
| face detector score | used as-is | |
| body height | 48 px | 160 px |
| body blur (Laplacian variance, crop resampled to 128x64) | 5 | 60 |
| body aspect h/w | log-Gaussian around 2.5, sigma 0.45 (h/w 1.25 -> 0.31) | |
| body truncation | x0.7 per cut top/bottom edge, x0.8 per cut left/right edge | |

Ramps are smoothsteps. `GalleryConfig.min_quality` (0.5) decides which samples become
prototypes; the embedders' own `min_quality` only drops garbage.

## Devices

`device` strings (mapped by `_crops.select_providers`): `None`/`"auto"` (CUDA, else CoreML,
else CPU), `"cpu"`, `"cuda[:N]"`, `"tensorrt[:N]"` (TensorRT EP, FP16, optional
`trt_cache_dir` engine cache, CUDA + CPU fallback), `"coreml"` / `"mps"` (ORT has no MPS
provider; CoreML is the Apple GPU/ANE path). A requested provider that is not installed
raises `ValueError`. Use `onnxruntime-gpu` on x86 CUDA hosts.

### Jetson / TensorRT notes

* Install the JetPack-matched `onnxruntime-gpu` wheel (NVIDIA / Jetson Zoo); use
  `device="tensorrt"` with a persistent `trt_cache_dir` - the first engine build takes
  minutes.
* TensorRT prefers static shapes: export ReID with a fixed batch (e.g. 8) and 256x128,
  ArcFace with batch 8 at 112x112, SCRFD at a fixed input (e.g. 320x320, batch 1).
  `run_batched` pads to the static batch automatically.
* Export with opset 13-17; run `onnxsim` before TensorRT. OSNet: torchreid
  `tools/export.py` or `torch.onnx.export(model.eval(), torch.randn(8,3,256,128), ...)`
  (outputs the 512-d feature in eval mode). SCRFD's InsightFace exports work with TRT 8.5+.
* Alternatively build engines with `trtexec --fp16` and wrap them in a custom backend;
  the protocols make that a drop-in.

## Verifying weights

```bash
python -m recognar.embed.face weights/det_10g.onnx weights/w600k_r50.onnx --device cpu
python -m recognar.embed.person_body weights/osnet_x1_0_market1501.onnx --device cpu
```

Benchmarks (`pytest -m integration tests/unit/embed`; GPU latency also needs `-m "integration or gpu"` and CUDA):

| Test | Needs | Target |
|---|---|---|
| `test_face_weights_integration.py::test_lfw_verification_accuracy` | `weights/det_10g.onnx`, `weights/w600k_r50.onnx`, `data/lfw/` + `data/lfw/pairs.txt` | 10-fold accuracy >= 99 % |
| `test_person_body_weights_integration.py::test_market1501_rank1` | `weights/osnet_x1_0_market1501.onnx`, `data/Market-1501-v15.09.15/` | Rank-1 >= 90 % |
| `*_latency_per_person_gpu` | as above + CUDA EP | <= 15 ms / person (8 people batched) |

Paths can be overridden with `RECOGNAR_FACE_DET`, `RECOGNAR_FACE_REC`,
`RECOGNAR_FACE_PRESET`, `RECOGNAR_LFW_DIR`, `RECOGNAR_BODY_REID`, `RECOGNAR_MARKET_DIR`.

## Models and licences

| File | Source | Size | Licence |
|---|---|---|---|
| `det_10g.onnx` (SCRFD-10G-kps) + `w600k_r50.onnx` (ArcFace R50, WebFace600K) | InsightFace `buffalo_l.zip`, github.com/deepinsight/insightface/releases (model_zoo) | ~17 MB + ~167 MB (zip ~280 MB) | Code MIT; **weights non-commercial research only** (commercial licence from InsightFace) |
| `face_detection_yunet_2023mar.onnx` | github.com/opencv/opencv_zoo (models/face_detection_yunet) | ~0.2 MB | MIT |
| `face_recognition_sface_2021dec.onnx` | github.com/opencv/opencv_zoo (models/face_recognition_sface) | ~37 MB | Apache-2.0 (LFW ~99.4 %, trained on MS1M-derived data) |
| `osnet_x1_0_market1501.pth` -> export to ONNX | KaiyangZhou/deep-person-reid model zoo (Google Drive) | ~9 MB | Code MIT; trained on Market-1501 (dataset is research-only, so commercial use of these weights is legally unclear) |
| `osnet_ain_x1_0_msmt17.pth` (better cross-domain) | same | ~9 MB | as above (MSMT17 research-only) |
| CLIP-ReID ViT-B/16 Market | github.com/Syliz517/CLIP-ReID | ~500 MB | Code MIT; weights trained on research-only datasets |
| LFW + `pairs.txt` | vis-www.cs.umass.edu/lfw | ~180 MB | research use |
| Market-1501 | zheng-lab (Liang Zheng) site / Kaggle mirrors | ~150 MB | research-only |

Commercial deployment: SCRFD/ArcFace weights cannot be used as-is; YuNet + SFace is the
permissive face pair (lower accuracy on hard poses). For bodies, train OSNet on a
licensed / in-house dataset, or obtain a commercial licence.

## Measured results

YuNet (`face_detection_yunet_2023mar`) + SFace (`face_recognition_sface_2021dec`), CPU,
LFW view 2 (6,000 pairs, standard 10-fold protocol), measured 2026-12-09:

| Metric | Value |
|---|---|
| 10-fold accuracy | 98.93 % |
| Images with no face found | 0 / 7,701 |
| Genuine cosine p1 / p5 / median | 0.21 / 0.44 / 0.67 |
| Impostor cosine median / p99 / p99.9 / max | 0.08 / 0.29 / 0.34 / 0.41 |
| Thresholds for FAR 1 % (one pair) | accept 0.29 (FRR 1.4 %) |
| Thresholds for FAR 0.1 % (one pair) | accept 0.34 (FRR 1.9 %) |

**SFace scores are much lower than the resolver's default scale assumes** (0.6 / 0.4):
used raw, about half of genuine face matches would not be accepted. Declare its raw scale
with `calibration: {accept: 0.41, reject: 0.21}` on the embedder (see "Per-model score
calibration" in `docs/modules/resolver.md`), as `configs/scenarios/server_room_guard.yaml`
does. The resolver averages scores over several frames, so per-pair rates are an upper
bound on per-track errors. LFW is saturated and its impostor pairs are easy; expect worse
numbers in the wild (pose, low light, small faces).

## Privacy

Embedders never store images; only vectors leave them. Face and body vectors are biometric
data: the gallery (WP-A) handles retention, encryption and deletion.
