# Deploying on a robot

## 1. Measure first

```bash
recognar run --config my_robot.yaml --source 0 --output /dev/null --max-frames 600 --profile
```

`--profile` prints the latency of every stage (mean / p50 / p95 / max ms): `detect`,
`resolve` and inside it `resolve/embed:<model>`, `resolve/gallery_query`,
`resolve/spatial`, plus `publish` and the whole `frame`. The same numbers are available
in code from `Recognar.pipeline.profile()`.

Reference (MacBook CPU, no GPU, 768x576 pedestrian video, YOLO11n, face models; measured
2026-12-09):

| stage | mean ms | p95 ms |
|---|---|---|
| frame (total) | 37.5 | 36.3 |
| detect (YOLO11n + ByteTrack) | 37.1 | 35.8 |
| resolve | 0.3 | 0.8 |
| embed: SFace (per call, faces found) | 0.3 | 0.8 |

DINOv2 ViT-S/14 for pets: 22 ms / crop with PyTorch on the same CPU, 49 ms with ONNX
Runtime CPU (ONNX gains come from GPU / TensorRT providers, see below). **Nothing has been
measured on a Jetson yet.**

The detector dominates; appearance models only run for tracks that are still undecided
(`confirm_frames`) and for periodic re-verification (`reverify_every_n_frames`), not on
every frame.

## 2. Keep up with the camera

* `recognar run --realtime` (or `LatestFrameSource(source)` in code) processes the newest
  frame and drops the ones that arrived meanwhile, so latency stays bounded when the robot
  is slower than the camera. With a video file it replays at the file's frame rate
  (`pace=True`), which shows what a live run would keep up with. It reports the frames read
  and dropped.
* `resolver.max_embeddings_per_frame: N` caps the embedding work per frame in crowds:
  undecided tracks with the least evidence first, then the most overdue re-verifications;
  the rest wait for a later frame.
* Lower `detector.image_size` (e.g. 480) and use the smallest YOLO that detects your
  classes reliably.

## 3. Export models for the target

```bash
# Backbones (pets / objects) -> ONNX, checked against PyTorch (min cosine printed):
recognar export timm --arch vit_small_patch14_dinov2.lvd142m \
    --weights weights/dinov2_vits14.safetensors --out weights/dinov2_vits14_224.onnx
# then in the config:  {kind: pet_onnx, options: {model_path: weights/dinov2_vits14_224.onnx, ...}}

# Detector -> TensorRT engine. Build it ON the Jetson (engines are device-specific):
recognar export yolo --model weights/yolo11n.pt --format engine --half
# then:  detector: {model: weights/yolo11n.engine}
```

Verified here: the DINOv2 ONNX export matches PyTorch (min cosine 1.000000 on random
input). YOLO export runs Ultralytics' exporter, which may try to install missing export
packages: run it on a machine where that is acceptable.

Face models (YuNet, SFace) and body models are already ONNX. SFace, SCRFD and body models
run on ONNX Runtime: choose the GPU with the embedder's `device` option (`face_onnx`,
`body_onnx`) or `providers` (`pet_onnx`, e.g. `[TensorrtExecutionProvider,
CUDAExecutionProvider]`). YuNet runs on OpenCV DNN, which uses the CPU unless OpenCV was
built with CUDA; on a Jetson prefer SCRFD (`detector: scrfd`) if face detection is slow.

## 4. Jetson checklist (to be validated on hardware)

1. JetPack with CUDA / TensorRT; `onnxruntime-gpu` built for JetPack; Ultralytics for the
   detector engine.
2. Build the YOLO engine on the device with `--half`; keep `image_size` at 480–640.
3. Export backbones to ONNX on any machine; let ONNX Runtime's TensorRT provider build its
   engine cache on the device (first run is slow).
4. `recognar run --profile` on a recorded mission video with `--realtime`; target: frame
   p95 below the camera period and `dropped` low.
5. Enable `gallery.encrypt` and put the key in the robot's secret store
   (see `PRIVACY.md`).

## 5. Models on the robot

The robot never downloads models. Copy the `weights/` folder to it, or run `recognar weights
download person` (or `pet`, `all`) once while it has a network; every file is checked
against a pinned SHA-256. A missing file stops `recognar run` with the command to fetch
it, instead of Ultralytics silently downloading one. TensorRT engines are built on the
device from the local `.pt` (section 3).

## 6. Persistent data

* `gallery.path` (identities) and `spatial.map_path` (landmarks) are the robot's memory:
  keep them on persistent storage and back them up (encrypted).
* Databases migrate forward automatically on open; a database from a newer Recognar is
  refused rather than damaged (see `docs/API.md`, "Stability and versioning").
* Changing an embedding model means re-enrolling named identities: samples are only
  compared with samples of the same model.
