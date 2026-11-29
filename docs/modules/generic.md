# Generic object embeddings (WP-E)

`recognar.embed.generic.GenericEmbedder` implements the `Embedder` protocol for
`Modality.GENERIC`: one appearance embedder for any YOLO class without a dedicated model
(carts, robots, bags, suitcases, vehicles). It tells instances of the same class apart and
re-identifies them later.

```
Detection ─► extract_crop ─► backbone.extract ─► [projection.apply] ─► L2-normalise ─► Embedding
             (mask, quality)   (batched)          (optional whitening)
```

## Files

| File | Content |
|---|---|
| `src/recognar/embed/generic.py` | settings, crop + quality, letterbox/preprocess/pooling, `ColorHistogramBackbone`, `EmbeddingProjection` + `PCAWhitening`, `GenericEmbedder`. No heavy imports. |
| `src/recognar/embed/_generic_neural.py` | `TorchBackbone`, `OnnxBackbone`, `export_onnx`, loaders `load_dinov2_torch`, `load_clip_torch`, `load_torchscript`, `build_vit_backbone`. Imports torch / timm / onnx / onnxruntime / open_clip lazily. |

Install the neural backends with `pip install 'recognar[generic]'` (torch, timm, onnx,
onnxruntime, opencv). CLIP additionally needs `pip install open_clip_torch`. The histogram
backbone only needs numpy + opencv (`recognar[video]`).

## Usage

```python
from recognar.embed.generic import GenericEmbedder, GenericEmbedderSettings
from recognar.embed._generic_neural import load_dinov2_torch, export_onnx, OnnxBackbone

# Weight-free fallback (default backbone).
emb = GenericEmbedder()

# DINOv2 ViT-S/14 via torch, then ONNX for deployment.
dino = load_dinov2_torch("models/dinov2_vits14/model.safetensors", device="cuda:0")
export_onnx(dino, "models/dinov2_vits14.onnx")
emb = GenericEmbedder(OnnxBackbone("models/dinov2_vits14.onnx"),
                      GenericEmbedderSettings(deny_classes=("person", "dog", "cat")))
```

## Class selection

`supports(cls)`: `deny_classes` (default `person`, `dog`, `cat`, which have dedicated
embedders) always wins; otherwise `allow_classes=None` means every class. `embed()` returns
`None` for unsupported classes, so the output is always aligned with the input.

## Cropping, mask and quality

* Box clipped to the frame, optional `context_pad`; shorter side `< min_crop_px` → `None`.
* If `Detection.mask` exists (frame-size or any resolution; resized nearest-neighbour) and
  covers at least `min_mask_fraction` of the box, the background is suppressed: neural
  backbones paint it with the normalisation mean colour (≈0 input, same as the letterbox
  padding); the histogram backbone ignores background pixels and the 1-px mask border.
* `quality = size × blur × truncation`, each in [0, 1]:
  size = `min(box side) / good_crop_px`; blur = Laplacian variance on a 64×64 grey crop /
  `blur_threshold`; truncation = `truncation_penalty ** sides_touching_border` (max 2).
  Implemented locally (does not depend on `embed/quality.py`).

## Backbones

All backbones implement the local `GenericBackbone` protocol
(`name`, `extract(crops) -> (N, D) float32`). `GenericEmbedder.model_name` is the backbone
name, plus `+<projection name>` when a projection is used.

### Colour histogram (`hsvhist@1`) — weight-free, weak

Crop resized to 64×64; per cell of a 1×1 + 2×2 spatial pyramid: HSV histogram
(12 soft hue bins × 3 saturation bins for chromatic pixels + 4 value bins for
grey/dark pixels) and a magnitude-weighted 8-bin gradient-orientation histogram computed on
colour gradients (strongest channel, so iso-luminant edges count). Each block is
L1-normalised and square-rooted (Hellinger), so cosine similarity is the Bhattacharyya
coefficient. 240-D, ~1 ms per crop on a laptop CPU. Non-default settings append a settings
hash to the name (`hsvhist@1-<hash>`) so incompatible vectors are never compared.

**Clearly weaker** than a neural model: no viewpoint or illumination invariance, and two
objects with the same colours and layout are indistinguishable. Use it on very low-power
robots, as a fallback, and in tests.

Measured on the synthetic unit test (7 instances incl. same-colour pairs with different
pattern/layout; 4 views each with shifts up to 11 px, scale 0.8–1.25, ±3 px box jitter,
noise, cluttered background): min same-instance cosine 0.964, max different-instance
cosine 0.898 (horizontal vs vertical red/blue stripes); retrieval top-1 100 %.

### DINOv2 ViT-S/14 (torch / ONNX) — recommended

`load_dinov2_torch(weights_path)` builds timm's `vit_small_patch14_dinov2` with
`pretrained_cfg_overlay={"file": ...}` (local file only, never downloads) at
`input_size=224×224`; timm resamples the position embedding and converts Meta's original
checkpoint keys. Backbone name: `dinov2_vits14@1:<pooling>224x224`.

Pooling (`NeuralSettings.pooling`) over the `(B, 1+N, D)` token output:

| mode | description |
|---|---|
| `cls` (default) | CLS token, 384-D |
| `mean` | mean of patch tokens |
| `gem` | GeM (p=3) over patch tokens (clamped ≥ 1e-6) |
| `cls_gem` | L2-normalised CLS ‖ GeM, 768-D |

**Choice: `cls`.** The DINOv2 paper evaluates instance-level retrieval (Oxford/Paris, Met)
with the CLS token and reports strong results; ViT patch tokens are signed, so GeM (designed
for post-ReLU CNN maps) discards the negative part; and background suppression already
removes most clutter that patch pooling would otherwise help with. This has **not** been
measured on real weights in this WP (no downloads allowed); WP-G should compare `cls`,
`gem` and `cls_gem` on a real instance re-id set — switching is a settings change and,
because pooling is outside the ONNX graph, needs no re-export.

### CLIP (optional)

`load_clip_torch(weights_path, arch="ViT-B-32")` uses `open_clip` with a local checkpoint
and `encode_image`-style global output (pooling ignored) and CLIP normalisation
(`CLIP_SETTINGS`). CLIP is semantically strong but less instance-discriminative than
DINOv2; prefer DINOv2.

### ONNX Runtime and export

`export_onnx(torch_backbone, path)` exports the forward *before* pooling with a dynamic
batch axis (legacy TorchScript exporter, opset 17) and stores `NeuralSettings` and
`model_id` in the ONNX metadata; `OnnxBackbone(path)` reads them back, so the ONNX and
torch backbones produce the same `model_name` and (to 1e-4) the same vectors. Any other
ONNX model can be used by passing `settings` and `model_id` explicitly.
`load_torchscript(path, model_id)` wraps a TorchScript module.

## Class-conditioned whitening

`EmbeddingProjection` is the hook (`name`, `apply(features, classes)`).
`PCAWhitening.fit(features, classes, out_dim, shrinkage, min_class_samples)` fits a global
PCA-whitening and one per class with enough samples (others fall back to the global one);
`save`/`load` use `.npz` without pickle. Collect raw features with
`GenericEmbedder.extract_features(frame, detections)`. The projection name contains a hash
of the fitted parameters: refitting changes `model_name`, so the gallery must re-embed (or
keep separate prototypes) after a refit.

## Weights (not downloaded by Recognar)

| Model | Where | Size | Licence |
|---|---|---|---|
| DINOv2 ViT-S/14 | `https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m` (`model.safetensors`) or `https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth` | ~88 MB | Apache-2.0 |
| CLIP ViT-B/32 (optional) | `https://huggingface.co/timm/vit_base_patch32_clip_224.openai` (`open_clip_pytorch_model.bin`) | ~350 MB | MIT |

Set `RECOGNAR_DINOV2_WEIGHTS=/path/to/file` to run the integration test.

## Tests

`tests/unit/embed/test_generic_*.py`: protocol conformance, allow/deny, `None` alignment,
batching equivalence, quality terms, masks, preprocessing and pooling, histogram instance
separation, PCA whitening, tiny random torch / timm ViT / TorchScript models and ONNX export
parity. Torch/ONNX tests are skipped when the extra is not installed.
