"""Lightweight fine-tuning: a linear projection head with ArcFace loss on frozen features.

Input: an ``.npz`` written by ``evaluate.py --save-features`` (raw backbone features of a
*training* identity folder). Output: a ``(D, D')`` float32 ``.npy`` matrix, loaded by
``PetBodyEmbedder(..., projection=load_projection(path))`` or ``--projection`` in
``evaluate.py``. The backbone (and its ONNX export) stays untouched, so the head costs one
matrix product at inference. Remember to change ``model_name`` when deploying a new head.

    python eval/pet/finetune.py --features train_feats.npz --out head.npy --dim 256

Training identities must be disjoint from the evaluation identities. Result on
DogFaceNet (DINOv2 ViT-S/14, train on dogs with id % 3 != 0, 928 dogs; evaluate on the
465 others): rank-1 0.925 -> 0.934, mAP 0.786 -> 0.827, false rejections at 0.1 % false
accepts 49 % -> 33 % (dim 256, 30 epochs, a few seconds on CPU).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as nnf


def train_head(
    features: np.ndarray,
    labels: np.ndarray,
    dim: int = 256,
    epochs: int = 30,
    lr: float = 1e-3,
    margin: float = 0.3,
    scale: float = 30.0,
    batch_size: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Train ``W`` (D x dim) and ArcFace class centres; return ``W`` as float32."""
    F = nnf
    torch.manual_seed(seed)
    _, inv = np.unique(labels, return_inverse=True)
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    x = F.normalize(x, dim=1)
    y = torch.from_numpy(inv.astype(np.int64))
    n_cls = int(y.max()) + 1

    proj = torch.nn.Linear(x.shape[1], dim, bias=False)
    centres = torch.nn.Parameter(torch.randn(n_cls, dim) * 0.01)
    opt = torch.optim.AdamW([*proj.parameters(), centres], lr=lr, weight_decay=1e-4)
    cos_m, sin_m = math.cos(margin), math.sin(margin)

    for epoch in range(epochs):
        perm = torch.randperm(len(x))
        total = 0.0
        for start in range(0, len(x), batch_size):
            idx = perm[start : start + batch_size]
            z = F.normalize(proj(x[idx]), dim=1)
            cos = z @ F.normalize(centres, dim=1).T
            sin = torch.sqrt((1.0 - cos.pow(2)).clamp(min=1e-7))
            cos_margin = cos * cos_m - sin * sin_m  # cos(theta + m)
            onehot = F.one_hot(y[idx], n_cls).bool()
            logits = scale * torch.where(onehot, cos_margin, cos)
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}/{epochs} loss={total / len(x):.4f}")
    weights: np.ndarray = np.asarray(proj.weight.detach().numpy().T, dtype=np.float32)
    return weights  # (D, dim)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--scale", type=float, default=30.0)
    args = p.parse_args(argv)

    data = np.load(args.features)
    w = train_head(
        data["features"], data["ids"], args.dim, args.epochs, args.lr, args.margin, args.scale
    )
    np.save(args.out, w)
    print(f"saved projection {w.shape} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
