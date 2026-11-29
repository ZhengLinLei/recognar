"""Manual benchmark of gallery query latency (not collected by pytest).

    .venv/bin/python tests/unit/gallery/bench_gallery_index.py [--n 100000] [--dim 512]

Measures top-5 query latency of the in-memory index with ``n`` random ``dim``-d
prototypes (``per_id`` per identity), with and without a domain filter, plus the time to
re-open a ``SqliteGallery`` holding the same vectors (index rebuild from disk).
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from recognar.core.config import GalleryConfig
from recognar.core.types import Domain, Embedding, Modality
from recognar.gallery import SqliteGallery, VectorIndex

MODEL = "bench@1"


def _timeit(fn: object, repeats: int) -> list[float]:
    assert callable(fn)
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def _report(name: str, ms: list[float]) -> None:
    ms_sorted = sorted(ms)
    p50 = statistics.median(ms_sorted)
    p95 = ms_sorted[int(0.95 * (len(ms_sorted) - 1))]
    print(f"{name:<40s} p50={p50:7.3f} ms  p95={p95:7.3f} ms  min={ms_sorted[0]:7.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--per-id", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--skip-db", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((args.n, args.dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    domains = list(Domain)

    index = VectorIndex()
    t0 = time.perf_counter()
    for i in range(args.n):
        gid = f"g{i // args.per_id}"
        index.add(MODEL, i + 1, gid, domains[(i // args.per_id) % 3], vecs[i])
    print(f"index build: {args.n} x {args.dim} in {time.perf_counter() - t0:.2f} s")

    queries = rng.standard_normal((args.repeats, args.dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    it = iter(range(10**9))

    def q_all() -> None:
        index.search(MODEL, queries[next(it) % args.repeats], 5)

    def q_dom() -> None:
        index.search(MODEL, queries[next(it) % args.repeats], 5, Domain.PERSON)

    _timeit(q_all, 10)  # warm-up
    _report("index.search top-5 (no filter)", _timeit(q_all, args.repeats))
    _report("index.search top-5 (domain filter)", _timeit(q_dom, args.repeats))

    if args.skip_db:
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.db"
        cfg = GalleryConfig(path=path, max_prototypes_per_identity=args.per_id, min_quality=0.0)
        with SqliteGallery(cfg) as gallery:
            gids = [
                gallery.create_identity(domains[j % 3], 0.0)
                for j in range((args.n + args.per_id - 1) // args.per_id)
            ]
            # Bulk insert through SQL for speed; the add() policy is not what we measure.
            conn = gallery._conn
            conn.execute("BEGIN")
            conn.executemany(
                "INSERT INTO prototypes(gid, model, modality, dim, quality, timestamp, vector)"
                " VALUES (?, ?, ?, ?, 1.0, 0.0, ?)",
                (
                    (gids[i // args.per_id], MODEL, Modality.GENERIC.value, args.dim, v.tobytes())
                    for i, v in enumerate(vecs)
                ),
            )
            conn.execute("COMMIT")
        t0 = time.perf_counter()
        gallery = SqliteGallery(cfg)
        print(f"SqliteGallery open (index rebuild): {time.perf_counter() - t0:.2f} s")
        emb = [Embedding(vector=q, model=MODEL, modality=Modality.GENERIC) for q in queries]

        def g_query() -> None:
            gallery.query(emb[next(it) % args.repeats], 5)

        _timeit(g_query, 10)
        _report("SqliteGallery.query top-5", _timeit(g_query, args.repeats))
        gallery.close()


if __name__ == "__main__":
    main()
