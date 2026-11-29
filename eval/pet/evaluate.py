"""Rank-1 / rank-5 / mAP of a pet embedder on a folder dataset ``root/<identity>/*.jpg``.

Each image is treated as one already-cropped animal: the whole image is the detection box
(no context margin) and the quality gates are disabled.
Protocol: leave-one-out over all images (every image queries all others), or, with
``--gallery-root``, a query/gallery split.

Examples (weights are local files, never downloaded):

    python eval/pet/evaluate.py --root data/dogs/test --onnx models/dinov2_vits14_224.onnx
    python eval/pet/evaluate.py --root data/dogs/test \\
        --timm vit_small_patch14_dinov2.lvd142m --weights models/dinov2_vits14.safetensors
    python eval/pet/evaluate.py --root data/dogs/test --onnx m.onnx --save-features f.npz

``--save-features`` stores the raw (pre-normalisation, pre-projection) backbone features
and labels so ``finetune.py`` can train a head without re-running the backbone.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from recognar.core.types import Detection, Frame
from recognar.embed._pet_backends import FeatureBackend, OnnxBackend, TorchBackend
from recognar.embed._pet_metrics import list_identity_folder, reid_metrics
from recognar.embed.pet import PetBodyEmbedder, PetBodySettings, load_projection


def _load_bgr(path: Path) -> npt.NDArray[np.uint8] | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return None if img is None else np.asarray(img, dtype=np.uint8)


class _RecordingBackend:
    """Wraps a backend and keeps the raw features it produced (for --save-features)."""

    def __init__(self, inner: FeatureBackend) -> None:
        self.inner = inner
        self.rows: list[npt.NDArray[np.float32]] = []

    def __call__(self, batch: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        out = self.inner(batch)
        self.rows.append(out)
        return out


def embed_folder(
    embedder: PetBodyEmbedder, items: list[tuple[Path, str]], cls: str
) -> tuple[npt.NDArray[np.float32], list[str], float]:
    """Embed every image as one full-frame detection. Returns (features, ids, ms/image)."""
    feats: list[npt.NDArray[np.float32]] = []
    ids: list[str] = []
    t0 = time.perf_counter()
    for path, ident in items:
        img = _load_bgr(path)
        if img is None:
            print(f"skip unreadable {path}", file=sys.stderr)
            continue
        h, w = img.shape[:2]
        det = Detection(np.array([0.0, 0.0, w, h]), cls=cls, score=1.0)
        emb = embedder.embed(Frame(image=img, timestamp=0.0), [det])[0]
        if emb is None:
            print(f"no embedding for {path}", file=sys.stderr)
            continue
        feats.append(emb.vector)
        ids.append(ident)
    ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(feats))
    return np.stack(feats), ids, ms


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="query (or leave-one-out) folder")
    p.add_argument("--gallery-root", type=Path, help="optional separate gallery folder")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx", type=Path, help="ONNX feature extractor")
    src.add_argument("--timm", help="timm architecture name (needs --weights)")
    p.add_argument("--weights", type=Path, help="local weights for --timm")
    p.add_argument("--projection", type=Path, help="(D, D') .npy head from finetune.py")
    p.add_argument("--device", default=None)
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--resize-mode", choices=["letterbox", "stretch"], default="letterbox")
    p.add_argument("--flip-tta", action="store_true")
    p.add_argument("--cls", default="dog", help="class name given to the embedder")
    p.add_argument("--save-features", type=Path, help="write raw features + ids to .npz")
    args = p.parse_args(argv)
    if args.save_features is not None and (args.flip_tta or args.gallery_root is not None):
        p.error("--save-features needs a single folder and no --flip-tta")

    settings = PetBodySettings(
        model_name="eval",
        input_size=(args.input_size, args.input_size),
        resize_mode=args.resize_mode,
        flip_tta=args.flip_tta,
        context_margin=0.0,
        min_side_px=1.0,
        good_side_px=1.0,
    )
    backend: FeatureBackend
    if args.onnx is not None:
        backend = OnnxBackend(args.onnx)
    else:
        if args.weights is None:
            p.error("--timm needs --weights")
        img_size = args.input_size if "vit" in args.timm else None
        backend = TorchBackend.from_timm(args.timm, args.weights, img_size, args.device)
    recorder = _RecordingBackend(backend)
    proj = None if args.projection is None else load_projection(args.projection)
    embedder = PetBodyEmbedder(recorder, settings, proj)

    q_items = list_identity_folder(args.root, min_images=1 if args.gallery_root else 2)
    q, q_ids, ms = embed_folder(embedder, q_items, args.cls)
    if args.gallery_root is not None:
        g_items = list_identity_folder(args.gallery_root, min_images=1)
        g, g_ids, _ = embed_folder(embedder, g_items, args.cls)
        m = reid_metrics(q, q_ids, g, g_ids)
    else:
        m = reid_metrics(q, q_ids)

    print(f"images={len(q_ids)} identities={len(set(q_ids))} queries={m.num_queries}")
    print(f"rank1={m.rank1:.4f} rank5={m.rank5:.4f} mAP={m.mAP:.4f} ms/img={ms:.1f}")
    if args.save_features is not None:
        raw = np.concatenate(recorder.rows)
        if len(raw) != len(q_ids):
            print("feature/id mismatch (some images failed); not saving", file=sys.stderr)
            return 1
        np.savez(args.save_features, features=raw, ids=np.asarray(q_ids))
        print(f"saved {raw.shape} raw features to {args.save_features}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
