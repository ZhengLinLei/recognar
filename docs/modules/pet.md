# Pet re-identification embeddings (WP-D)

Module: `src/recognar/embed/pet.py`. Private helpers: `_pet_preprocess.py`,
`_pet_backends.py` and `_pet_metrics.py`. Scripts: `eval/pet/`. Extra: `pip install -e '.[pet]'`.

Use case: the robot has to find an enrolled dog ("Jack") among many dogs, some of the same
breed. Category features are not enough. The embedding has to carry individual cues
(coat pattern, markings, face), and the resolver has to demand strong evidence
(`pet_finder.yaml` uses `accept_threshold: 0.7`).

## Components

| Class | Modality | Notes |
|---|---|---|
| `PetBodyEmbedder` | `PET_BODY` | Whole animal. Handles configurable COCO animal classes (default `dog`, `cat`). |
| `PetFaceEmbedder` | `PET_FACE` | Optional. Needs a `FaceRegionProvider`. Without one, it returns `None` for every detection. |
| `KeypointFaceRegionProvider` | n/a | Builds a face box from the head keypoints of an animal-pose model. |
| `OnnxBackend`, `TorchBackend` | n/a | Pluggable feature extractors. Weights are local paths and are never downloaded. |

Both embedders implement the `Embedder` protocol and return one entry per input detection.

### Pipeline per call
1. Skip a detection, returning `None`, if its class is unsupported, if its short side is
   below `min_side_px`, or if its clipped crop is empty.
2. Crop the box grown by `context_margin` (10 % per side for the body, 15 % and square for
   the face).
3. Letterbox to `input_size`. The default pad is the ImageNet mean, so the pad is about 0
   after normalisation and the coat proportions stay undistorted. `stretch` is also
   available.
4. Convert BGR to RGB and apply ImageNet normalisation. Stack to `(N, 3, H, W)` and run
   the backend in chunks of `batch_size`. With `flip_tta`, average the features with those
   of the mirrored batch.
5. Optionally apply a learnt `(D, D')` projection (see Fine-tuning), then L2-normalise to
   float32. If the features are non-finite or zero, the result is `None`.
6. Compute quality in 0..1 as size ramp × blur ramp × truncation penalty:
   - The size ramp runs from `min_side_px` to `good_side_px` (short side of the box).
   - The blur ramp uses Laplacian variance against `blur_ref`, with a floor of 0.1.
   - Each box side touching the image border costs 0.2.
   - For the face, the quality is also multiplied by the provider confidence.
   - Samples below `min_quality` become `None`.

   These heuristics are local to this module because WP-C owns `embed/quality.py`. The
   integrator can swap them later.

### Settings
`PetBodySettings` and `PetFaceSettings` are frozen Pydantic models with
`extra="forbid"`, defined locally because `core/config.py` is not edited. `model_name` is
required. It must change whenever the weights, input size, resize mode or projection
change, because embeddings from different models are never compared. Example:
`"dinov2_vits14@224-lb"`, or `"dinov2_vits14+head256@224-lb-v1"` when a projection head is
used.

```python
from recognar.embed.pet import PetBodyEmbedder, PetBodySettings

s = PetBodySettings(model_name="dinov2_vits14@224-lb", input_size=(224, 224))
emb = PetBodyEmbedder.from_onnx("models/dinov2_vits14_224.onnx", s)
# or: PetBodyEmbedder.from_timm("vit_small_patch14_dinov2.lvd142m",
#                               "models/dinov2_vits14.safetensors", s)
```

`TorchBackend.from_timm` builds the architecture with `pretrained=False`, loads a local
`.safetensors` file or torch checkpoint, and resamples ViT position embeddings when
`img_size` differs from the checkpoint. DINOv2 ships at 518 px and is used here at 224.
`export_onnx()` writes a model with input `images` and output `features`, with a dynamic
batch dimension. `OnnxBackend` also accepts models with a fixed batch size (it chunks and
pads), which is useful for TensorRT-style engines.

### Pet face
No reliable, permissively licensed pet-face detector is available without new weights, so
the face modality is defined through a `FaceRegionProvider` protocol. Two options can fill
it:

- **Keypoints:** a YOLO-pose model trained on a dog-pose dataset, such as the Ultralytics
  `dog-pose` dataset derived from Stanford Dogs, which has eye, nose and ear keypoints.
  Pass the head keypoint indices of that model to `KeypointFaceRegionProvider`. The
  indices are not hardcoded, because they depend on the model.
- **Dedicated detector:** a small YOLO detector fine-tuned for a `pet_face` class, using
  the PetFace or DogFaceNet face crops or the Oxford-IIIT Pet head boxes.

The face embedding backbone can be the same DINOv2 model, or a model trained on PetFace.
PetFace weights are non-commercial.

## Backbone comparison

The latencies below were measured on this repository with **random weights** (only the
architecture matters for speed). Setup: Apple M2 CPU, 4 threads, batch 8, torch 2.15 and
ORT 1.32 CPU EP. The ONNX export column is `export_onnx` checked against torch
(max |diff| ≤ 6e-6).

| Candidate | Params | Dim | Input | Torch CPU ms/img | ORT CPU ms/img | ONNX export | Licence |
|---|---|---|---|---|---|---|---|
| **DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`) | 21.6 M | 384 | 224 | 25 | 55 | yes | Apache-2.0 |
| MegaDescriptor-T-224 (Swin-T, `hf-hub:BVRA/MegaDescriptor-T-224`) | 27.5 M | 768 | 224 | 36 | 40 | yes | CC BY-NC 4.0 |
| MegaDescriptor-L-384 (Swin-L, `hf-hub:BVRA/MegaDescriptor-L-384`) | 195 M | 1536 | 384 | 523 | 1086 | yes | CC BY-NC 4.0 |
| CLIP ViT-B/16 image tower (OpenAI) | 85.8 M | 768 | 224 | 57 | 181 | yes | MIT (OpenAI weights) |
| MiewID-msv3 (EfficientNetV2-M, not benchmarked) | ~51 M | n/a | 440 | n/a | n/a | likely | not stated on the model card |

The ORT CPU EP was slower than PyTorch (Accelerate) on M2 at these settings. On Jetson the
deployment path is ONNX → TensorRT FP16, where ViT-S at 224 is expected to take a few ms.

**Accuracy evidence.**
- The WildlifeDatasets / MegaDescriptor paper (Čermák et al., arXiv 2311.09118, WACV 2024)
  reports that MegaDescriptor outperforms CLIP and DINOv2 by a significant margin on
  wildlife re-ID datasets. In that work, DINOv2 is the stronger of the two general-purpose
  backbones.
- CLIP is trained for image-text semantics. It encodes breed and category well but
  individual identity poorly, so it is the weakest candidate for "Jack vs another
  Labrador".
- MegaDescriptor's training pool is mostly wildlife (zebras, whales, turtles, big cats,
  and so on). How well it transfers to domestic dogs and cats has to be measured with
  `eval/pet/evaluate.py`.

**Decision.**
- The default is **DINOv2 ViT-S/14 at 224 px**:
  - permissive licence (Apache-2.0)
  - smallest and fastest model
  - clean ONNX export
  - strong self-supervised local features, which matter for coat patterns
- If the measured rank-1 on dog re-ID data is not good enough, first add the frozen-feature
  ArcFace head (below). That is cheap and keeps the backbone and its ONNX file. Then
  consider partial fine-tuning of the last blocks.
- MegaDescriptor is the accuracy reference for research. Its NC licence blocks commercial
  deployment unless BVRA grants a licence. The backends accept it unchanged, so a timm Swin
  or its ONNX export can be dropped in.

## Measured results

DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, timm, no fine-tuning, CPU) on
DogFaceNet 224 (8,363 aligned dog-face images of 1,393 dogs, CC BY 4.0), leave-one-out,
measured 2026-12-09:

| Metric | Value |
|---|---|
| rank-1 / rank-5 / mAP | 0.879 / 0.952 / 0.697 |
| Latency (CPU, batch) | 26 ms / image |
| Genuine cosine p5 / median | 0.50 / 0.73 |
| Impostor cosine median / p99 / p99.9 / p99.99 | 0.20 / 0.61 / 0.72 / 0.79 |
| Accept for FAR 1 % (one pair) | 0.61 (FRR 19 %) |
| Accept for FAR 0.1 % (one pair) | 0.72 (FRR 47 %) |

`pet_finder.yaml` declares `calibration: {accept: 0.72, reject: 0.38}` (raw FAR 0.1 % /
FRR 1 %) on the DINOv2 embedder. About half of single genuine pairs score below the accept
anchor, so the resolver relies on averaging over `confirm_frames`, and some visits become
a new identity rather than a false "Jack". Retrieval is good (the
right dog is usually the best candidate) but absolute scores overlap.

**Projection head (measured 2026-12-09).** `eval/pet/finetune.py` trained a 384→256 linear
head with ArcFace loss on frozen DINOv2 features of 928 DogFaceNet dogs (id % 3 != 0) in a
few seconds on CPU. On the 465 held-out dogs:

| | DINOv2 raw | + head |
|---|---|---|
| rank-1 / mAP | 0.925 / 0.786 | 0.934 / 0.827 |
| FRR at FAR 0.1 % (one pair) | 49 % | 33 % |
| Calibration (accept / reject) | 0.72 / 0.38 | 0.465 / 0.095 |
| Pet-finder demo, 8 dogs as Jack: Jack found | 65 / 88 | 81 / 88 |
| other dogs taken for Jack | 3 / 480 | 4 / 480 |

Use it with `projection_path` in the `pet_timm` / `pet_onnx` options, a new `model_name`
(e.g. `...+dfn-head256`) and the head's calibration; `python -m examples.pet_finder --demo
--head --jacks 8` reproduces the table. The head file is a local artefact under `weights/`
(trained on CC BY 4.0 data), not in git.

Caveats: these are face crops; the scenario uses whole-body crops (`pet_body`), for which
no measurement exists yet (the Multi-pose Dog Dataset, CC BY 4.0, 1,657 images of 192
dogs, is the planned benchmark: its download server refused the automated request, so it
needs a manual download to `data/mpdd/`).

## Evaluation and fine-tuning (`eval/pet/`)

- `evaluate.py`:
  - Input is `root/<identity>/*.jpg`, with each image used as a full-frame crop.
  - Computes rank-1, rank-5 and mAP over a leave-one-out protocol, or a query/gallery
    protocol with `--gallery-root`.
  - Supports `--onnx` or `--timm` plus `--weights`, and `--projection`.
  - `--save-features` dumps the raw backbone features for fine-tuning.
- `finetune.py`: trains a linear projection `D → D'` (default 256) with an ArcFace loss
  (m = 0.3, s = 30) on frozen features. It saves a `(D, D')` `.npy` file that is loaded
  with `load_projection()` or `--projection`.
  - Train identities must be disjoint from the eval identities.
  - Remember to bump `model_name` when deploying a new head.

Both scripts have only been smoke-tested on synthetic data. No real dataset was
downloaded.

### Suitable datasets (download manually; check the licence before use)

| Dataset | Content | Licence |
|---|---|---|
| DogFaceNet (Mougeot et al. 2019), https://github.com/GuillaumeMougeot/DogFaceNet, Zenodo 12578449 | ~8.4k aligned dog-face images of 1,393 dogs | Not stated clearly; verify |
| PetFace (Shinoda & Shiohara, ECCV 2024), https://dahlian00.github.io/PetFacePage/ | 257k individuals, 13 animal families, face crops | Non-commercial research only |
| Cat Individual Images (Kaggle, `timost1234/cat-individuals`) | ~13.5k images of 518 cats, whole body | See the Kaggle page |
| Multi-pose dog re-ID datasets (e.g. MPDD) | Whole-body dogs, several poses | Check per dataset |
| Oxford-IIIT Pet, https://www.robots.ox.ac.uk/~vgg/data/pets/ | Breed labels and head boxes (no identities) | CC BY-SA 4.0 (training a face detector, not re-ID) |

## Weights to download (not done here)

| File | Official source | Size | Licence |
|---|---|---|---|
| DINOv2 ViT-S/14 (`model.safetensors`) | https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m, or `dinov2_vits14_pretrain.pth` from https://github.com/facebookresearch/dinov2 | ~88 MB | Apache-2.0 |
| MegaDescriptor-T-224 / L-384 (optional, research) | https://huggingface.co/BVRA/MegaDescriptor-T-224, https://huggingface.co/BVRA/MegaDescriptor-L-384 | ~110 MB / ~920 MB | CC BY-NC 4.0 |
| CLIP ViT-B/16 (optional baseline) | https://huggingface.co/timm/vit_base_patch16_clip_224.openai | ~350 MB | MIT |
| Pet face / dog-pose model (optional) | Train it yourself (Ultralytics `dog-pose` dataset) | n/a | AGPL-3.0 (Ultralytics) |

Sizes are approximate (fp32).

## Tests

`tests/unit/embed/test_pet_*.py` cover:
- protocol conformance
- batching and order
- `None` handling
- preprocessing shapes
- quality
- the face provider
- a tiny ONNX model built at runtime (dynamic and fixed batch)
- a torch module exported to ONNX and compared with torch
- `from_timm` loading a random ViT with resampling of the position embeddings
- the metrics

The backend tests skip when the `pet` extra is not installed.
