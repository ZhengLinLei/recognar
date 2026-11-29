"""Re-ID benchmark: run any ``Embedder`` over an image dataset and report closed-set (CMC,
mAP) and open-set (TAR@FAR, DIR@FAR, suggested resolver thresholds) metrics.

    python -m eval.runners.reid_bench --synthetic                       # offline smoke
    python -m eval.runners.reid_bench --domain person --embedder pkg.mod:make_embedder
    python -m eval.runners.reid_bench --dataset folder --root data/dogs --cls dog \
        --embedder pkg.mod:make_embedder
    python -m eval.runners.reid_bench --dataset lfw --root eval/datasets/lfw --embedder ...

``--embedder module:callable`` is called with no arguments and must return an
``Embedder``. Each image is passed as one ``Frame`` with one ``Detection`` covering the whole
image (class ``--cls``); images for which the embedder returns None are counted in
``num_failed`` and left out.

Open-set protocol on closed-set data: the gallery identities are split in half; probes of
the held-out half are *non-mated* (unknown people), so DIR@FAR measures "recognise known,
reject unknown", which is what the resolver's thresholds do.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from eval.datasets.folder import (
    ImageSample,
    load_folder_dataset,
    load_market1501,
    split_query_gallery,
)
from eval.metrics.reid import (
    evaluate_closed_set,
    evaluate_verification,
    open_set_identification,
    select_resolver_thresholds,
)
from eval.report import write_report
from eval.synthetic import synthetic_embeddings
from recognar.core.interfaces import Embedder
from recognar.core.types import Detection, Frame

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"
DOMAIN_DEFAULTS: dict[str, tuple[str, Path, str]] = {
    # domain -> (dataset kind, default root, detection class)
    "person": ("market1501", DATASETS_DIR / "market1501" / "Market-1501-v15.09.15", "person"),
    "face": ("lfw", DATASETS_DIR / "lfw", "person"),
    "pet": ("folder", DATASETS_DIR / "dogfacenet", "dog"),
}
FARS = (1e-3, 1e-2, 1e-1)

F32 = npt.NDArray[np.float32]
I64 = npt.NDArray[np.int64]


def load_embedder(spec: str) -> Embedder:
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"embedder must be 'module:callable', got {spec!r}")
    factory: Callable[[], Embedder] = getattr(importlib.import_module(module), attr)
    return factory()


def embed_paths(
    embedder: Embedder, paths: Sequence[Path], cls: str
) -> tuple[F32, npt.NDArray[np.bool_]]:
    """Embeddings ``(N, D)`` (zeros where failed) and the success mask."""
    import cv2  # noqa: PLC0415  (optional: recognar[video])

    vectors: list[npt.NDArray[np.float32] | None] = []
    for i, path in enumerate(paths):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            vectors.append(None)
            continue
        h, w = img.shape[:2]
        frame = Frame(image=np.ascontiguousarray(img, dtype=np.uint8), timestamp=float(i))
        det = Detection(bbox_xyxy=np.array([0.0, 0.0, w, h]), cls=cls, score=1.0, track_id=i)
        out = embedder.embed(frame, [det])
        vectors.append(None if not out or out[0] is None else out[0].vector)
    ok = np.array([v is not None for v in vectors], dtype=bool)
    dim = next((len(v) for v in vectors if v is not None), 1)
    emb = np.zeros((len(paths), dim), dtype=np.float32)
    for i, v in enumerate(vectors):
        if v is not None:
            emb[i] = v
    return emb, ok


def reid_metrics(
    q_emb: F32,
    q_lab: I64,
    g_emb: F32,
    g_lab: I64,
    q_cam: I64 | None = None,
    g_cam: I64 | None = None,
    target_far: float = 0.01,
) -> dict[str, Any]:
    """Closed-set + open-set (half the gallery identities held out) metrics."""
    closed = evaluate_closed_set(q_emb, q_lab, g_emb, g_lab, q_cam, g_cam)
    ids = np.unique(g_lab[g_lab >= 0])
    known = ids[: max(1, len(ids) // 2)]
    keep = np.isin(g_lab, known)
    osi = open_set_identification(q_emb, q_lab, g_emb[keep], g_lab[keep])
    genuine = osi.mated_top_score[osi.mated_correct]
    th = select_resolver_thresholds(genuine, osi.nonmated_top_score, target_far=target_far)
    return {
        "closed_set": closed.as_dict(),
        "open_set": {
            "num_mated": len(osi.mated_top_score),
            "num_nonmated": len(osi.nonmated_top_score),
            "rank1_mated": osi.rank1_closed,
            **{f"dir@far={f:g}": osi.dir_at_far(f) for f in FARS},
        },
        "suggested_thresholds": th.as_dict(),
    }


def _arrays(samples: Sequence[ImageSample]) -> tuple[I64, I64]:
    labels = np.array([s.label for s in samples], dtype=np.int64)
    cams = np.array([-1 if s.camera is None else s.camera for s in samples], dtype=np.int64)
    return labels, cams


def run_image_reid(
    embedder: Embedder, query: Sequence[ImageSample], gallery: Sequence[ImageSample], cls: str
) -> dict[str, Any]:
    q_emb, q_ok = embed_paths(embedder, [s.path for s in query], cls)
    g_emb, g_ok = embed_paths(embedder, [s.path for s in gallery], cls)
    q_lab, q_cam = _arrays(query)
    g_lab, g_cam = _arrays(gallery)
    use_cams = all(s.camera is not None for s in [*query, *gallery])
    metrics = reid_metrics(
        q_emb[q_ok],
        q_lab[q_ok],
        g_emb[g_ok],
        g_lab[g_ok],
        q_cam[q_ok] if use_cams else None,
        g_cam[g_ok] if use_cams else None,
    )
    metrics["num_failed"] = int((~q_ok).sum() + (~g_ok).sum())
    return metrics


def run_lfw(embedder: Embedder, root: Path, cls: str) -> dict[str, Any]:
    from eval.datasets.lfw import load_lfw_pairs  # noqa: PLC0415

    pairs = load_lfw_pairs(root)
    paths = sorted({p for pair in pairs for p in (pair.a, pair.b)})
    emb, ok = embed_paths(embedder, paths, cls)
    pos = {p: i for i, p in enumerate(paths)}
    gen: list[float] = []
    imp: list[float] = []
    failed = 0
    for pair in pairs:
        i, j = pos[pair.a], pos[pair.b]
        if not (ok[i] and ok[j]):
            failed += 1
            continue
        (gen if pair.same else imp).append(float(np.dot(emb[i], emb[j])))
    res = evaluate_verification(gen, imp, FARS).as_dict()
    th = select_resolver_thresholds(gen, imp).as_dict()
    return {"verification": res, "suggested_thresholds": th, "num_failed_pairs": failed}


def run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    emb, lab, _ = synthetic_embeddings(
        args.ids, args.samples, dim=64, intra_spread=args.intra, seed=args.seed, num_cams=2
    )
    first = np.zeros(len(lab), dtype=bool)
    first[np.unique(lab, return_index=True)[1]] = True  # first sample of each id = query
    return reid_metrics(emb[first], lab[first], emb[~first], lab[~first])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Recognar re-ID benchmark")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--domain", choices=sorted(DOMAIN_DEFAULTS), default=None)
    p.add_argument("--dataset", choices=["market1501", "folder", "lfw"], default=None)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--cls", default=None, help="detection class passed to the embedder")
    p.add_argument("--embedder", default=None, help="module:callable returning an Embedder")
    p.add_argument("--ids", type=int, default=50, help="synthetic identities")
    p.add_argument("--samples", type=int, default=6, help="synthetic samples per identity")
    p.add_argument("--intra", type=float, default=0.8, help="synthetic intra-class spread")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg: dict[str, Any] = {k: v for k, v in vars(args).items() if k != "out_dir"}
    if args.synthetic:
        metrics = run_synthetic(args)
        name = "reid_bench_synthetic"
    else:
        kind, root, cls = DOMAIN_DEFAULTS[args.domain or "person"]
        kind = args.dataset or kind
        root = args.root or root
        cls = args.cls or cls
        if not root.exists():
            raise SystemExit(
                f"dataset not found at {root}: see `python -m eval.datasets.download --list`, "
                "or run with --synthetic"
            )
        if args.embedder is None:
            raise SystemExit("--embedder module:callable is required for image datasets")
        embedder = load_embedder(args.embedder)
        cfg.update(dataset=kind, root=root, cls=cls, model=embedder.model_name)
        if kind == "lfw":
            metrics = run_lfw(embedder, root, cls)
        elif kind == "market1501":
            splits = load_market1501(root)
            metrics = run_image_reid(embedder, splits["query"], splits["gallery"], cls)
        else:
            samples, _ = load_folder_dataset(root)
            query, gallery = split_query_gallery(samples)
            metrics = run_image_reid(embedder, query, gallery, cls)
        name = f"reid_bench_{kind}"
    json_path, md_path = write_report(name, metrics, cfg, args.out_dir)
    for section in ("closed_set", "verification", "suggested_thresholds"):
        if section in metrics:
            print(section, metrics[section])
    print(f"report: {json_path}\n        {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
