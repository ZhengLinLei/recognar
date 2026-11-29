"""In-memory vector index: one brute-force cosine index per embedding model.

Vectors are L2-normalised, so cosine similarity is a dot product. Each model has its own
contiguous ``float32`` matrix; a query is one matrix-vector product followed by a partial
sort, then rows are grouped by identity to return each identity's *best* prototype.

The index is a cache of the SQLite store: it is rebuilt from disk when the gallery opens
and is never persisted itself. It is not thread-safe on its own; ``SqliteGallery``
serialises access with its lock.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from recognar.core.types import Domain

_INITIAL_CAPACITY = 64
PARALLEL_MIN_ROWS = 32_768
"""Below this many rows per model a query is scored on the calling thread."""
_DOMAIN_CODES: dict[Domain, int] = {d: i for i, d in enumerate(Domain)}


@dataclass(frozen=True, slots=True)
class IndexHit:
    gid: str
    score: float
    proto_id: int


class _ModelIndex:
    """Brute-force index of all prototypes produced by one embedding model."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.size = 0
        self._vecs = np.empty((_INITIAL_CAPACITY, dim), dtype=np.float32)
        self._proto_ids = np.empty(_INITIAL_CAPACITY, dtype=np.int64)
        self._gid_codes = np.empty(_INITIAL_CAPACITY, dtype=np.int64)
        self._domains = np.empty(_INITIAL_CAPACITY, dtype=np.int8)
        self._row_of: dict[int, int] = {}
        self._protos_of_gid: dict[int, set[int]] = {}

    def _grow(self) -> None:
        cap = self._vecs.shape[0] * 2
        for name in ("_vecs", "_proto_ids", "_gid_codes", "_domains"):
            old = getattr(self, name)
            new = np.empty((cap, *old.shape[1:]), dtype=old.dtype)
            new[: self.size] = old[: self.size]
            setattr(self, name, new)

    def add(self, proto_id: int, gid_code: int, domain: int, vec: npt.NDArray[np.float32]) -> None:
        if proto_id in self._row_of:
            raise KeyError(f"prototype {proto_id} already indexed")
        if self.size == self._vecs.shape[0]:
            self._grow()
        row = self.size
        self._vecs[row] = vec
        self._proto_ids[row] = proto_id
        self._gid_codes[row] = gid_code
        self._domains[row] = domain
        self._row_of[proto_id] = row
        self._protos_of_gid.setdefault(gid_code, set()).add(proto_id)
        self.size += 1

    def remove(self, proto_id: int) -> None:
        row = self._row_of.pop(proto_id)
        gid_code = int(self._gid_codes[row])
        protos = self._protos_of_gid[gid_code]
        protos.discard(proto_id)
        if not protos:
            del self._protos_of_gid[gid_code]
        last = self.size - 1
        if row != last:
            # Swap-remove: move the last row into the hole.
            self._vecs[row] = self._vecs[last]
            self._proto_ids[row] = self._proto_ids[last]
            self._gid_codes[row] = self._gid_codes[last]
            self._domains[row] = self._domains[last]
            self._row_of[int(self._proto_ids[row])] = row
        # Zero the freed row so no copy of an erased vector lingers in memory.
        self._vecs[last] = 0.0
        self.size = last

    def reassign(self, proto_id: int, gid_code: int, domain: int) -> None:
        row = self._row_of[proto_id]
        old = int(self._gid_codes[row])
        self._protos_of_gid[old].discard(proto_id)
        if not self._protos_of_gid[old]:
            del self._protos_of_gid[old]
        self._gid_codes[row] = gid_code
        self._domains[row] = domain
        self._protos_of_gid.setdefault(gid_code, set()).add(proto_id)

    def protos_of(self, gid_code: int) -> list[int]:
        return sorted(self._protos_of_gid.get(gid_code, ()))

    def vector(self, proto_id: int) -> npt.NDArray[np.float32]:
        out: npt.NDArray[np.float32] = self._vecs[self._row_of[proto_id]].copy()
        return out

    def _score_chunk(
        self,
        query: npt.NDArray[np.float32],
        scores: npt.NDArray[np.float32],
        lo: int,
        hi: int,
        domain: int | None,
        m: int,
    ) -> npt.NDArray[np.intp]:
        """Score rows ``[lo, hi)`` into ``scores`` and return that chunk's top-``m`` rows."""
        chunk = scores[lo:hi]
        np.matmul(self._vecs[lo:hi], query, out=chunk)
        if domain is not None:
            chunk[self._domains[lo:hi] != domain] = -np.inf
        size = hi - lo
        if m >= size:
            return np.arange(lo, hi)
        top: npt.NDArray[np.intp] = np.argpartition(chunk, size - m)[size - m :] + lo
        return top

    def search(
        self,
        query: npt.NDArray[np.float32],
        k: int,
        domain: int | None,
        per_gid_hint: int,
        pool: ThreadPoolExecutor | None,
        workers: int = 1,
    ) -> list[tuple[int, float, int]]:
        """Top-``k`` ``(gid_code, best_score, proto_id)`` by best prototype.

        Exact: the top ``k * per_gid_hint`` rows are grouped by identity (each identity's
        best row ranks above its other rows); if that yields fewer than ``k`` identities
        (an identity holds more rows than the hint) the full ranking is used instead.
        """
        n = self.size
        if n == 0 or k <= 0:
            return []
        m = min(n, max(k * per_gid_hint, 32))
        scores = np.empty(n, dtype=np.float32)
        if pool is None or n < PARALLEL_MIN_ROWS:
            cand = self._score_chunk(query, scores, 0, n, domain, m)
        else:
            bounds = np.linspace(0, n, workers + 1).astype(int).tolist()
            futures = [
                pool.submit(self._score_chunk, query, scores, lo, hi, domain, m)
                for lo, hi in pairwise(bounds)
                if hi > lo
            ]
            cand = np.concatenate([f.result() for f in futures])
        out = self._group(scores, cand, k)
        if len(out) < k and len(cand) < n:
            out = self._group(scores, np.arange(n), k)
        return out

    def _group(
        self, scores: npt.NDArray[np.float32], rows: npt.NDArray[np.intp], k: int
    ) -> list[tuple[int, float, int]]:
        ordered = rows[np.argsort(-scores[rows], kind="stable")]
        out: list[tuple[int, float, int]] = []
        seen: set[int] = set()
        for row in ordered.tolist():
            score = float(scores[row])
            if score == -np.inf:
                break  # only filtered-out rows remain
            code = int(self._gid_codes[row])
            if code in seen:
                continue
            seen.add(code)
            out.append((code, score, int(self._proto_ids[row])))
            if len(out) == k:
                break
        return out


class VectorIndex:
    """Per-model collection of brute-force indexes keyed by gid.

    ``per_gid_hint`` is the expected maximum number of prototypes of one identity per
    model (the gallery's ``max_prototypes_per_identity``); it sizes the candidate set
    and only affects speed, never results. Large models (``>= PARALLEL_MIN_ROWS`` rows)
    are scored in ``threads`` chunks in parallel (NumPy releases the GIL); ``threads=1``
    disables this.
    """

    def __init__(self, per_gid_hint: int = 32, threads: int | None = None) -> None:
        self._per_gid_hint = max(1, per_gid_hint)
        self._threads = threads if threads is not None else min(8, os.cpu_count() or 1)
        self._pool: ThreadPoolExecutor | None = None
        self._models: dict[str, _ModelIndex] = {}
        self._gid_code: dict[str, int] = {}
        self._code_gid: dict[int, str] = {}
        self._next_code = 0

    def _code(self, gid: str) -> int:
        code = self._gid_code.get(gid)
        if code is None:
            code = self._next_code
            self._next_code += 1
            self._gid_code[gid] = code
            self._code_gid[code] = gid
        return code

    def models(self) -> list[str]:
        return sorted(self._models)

    def dim(self, model: str) -> int | None:
        idx = self._models.get(model)
        return None if idx is None else idx.dim

    def size(self, model: str | None = None) -> int:
        if model is not None:
            idx = self._models.get(model)
            return 0 if idx is None else idx.size
        return sum(idx.size for idx in self._models.values())

    def add(
        self,
        model: str,
        proto_id: int,
        gid: str,
        domain: Domain,
        vec: npt.NDArray[np.float32],
    ) -> None:
        idx = self._models.get(model)
        if idx is None:
            idx = self._models[model] = _ModelIndex(vec.shape[0])
        if vec.shape != (idx.dim,):
            raise ValueError(f"model {model!r} has dim {idx.dim}, got vector {vec.shape}")
        idx.add(proto_id, self._code(gid), _DOMAIN_CODES[domain], vec)

    def remove(self, model: str, proto_id: int) -> None:
        idx = self._models[model]
        idx.remove(proto_id)
        if idx.size == 0:
            del self._models[model]

    def reassign(self, model: str, proto_id: int, gid: str, domain: Domain) -> None:
        self._models[model].reassign(proto_id, self._code(gid), _DOMAIN_CODES[domain])

    def protos_of(self, gid: str, model: str) -> list[int]:
        idx = self._models.get(model)
        code = self._gid_code.get(gid)
        if idx is None or code is None:
            return []
        return idx.protos_of(code)

    def vector(self, model: str, proto_id: int) -> npt.NDArray[np.float32]:
        return self._models[model].vector(proto_id)

    def forget_gid(self, gid: str) -> None:
        """Drop the gid's code once it has no prototypes left in any model."""
        code = self._gid_code.get(gid)
        if code is None:
            return
        if any(idx.protos_of(code) for idx in self._models.values()):
            raise RuntimeError(f"{gid} still has indexed prototypes")
        del self._gid_code[gid]
        del self._code_gid[code]

    def contains_gid(self, gid: str) -> bool:
        code = self._gid_code.get(gid)
        return code is not None and any(idx.protos_of(code) for idx in self._models.values())

    def search(
        self,
        model: str,
        query: npt.NDArray[np.float32],
        k: int,
        domain: Domain | None = None,
    ) -> list[IndexHit]:
        idx = self._models.get(model)
        if idx is None:
            return []
        if query.shape != (idx.dim,):
            raise ValueError(f"model {model!r} has dim {idx.dim}, query has shape {query.shape}")
        dom = None if domain is None else _DOMAIN_CODES[domain]
        q = np.ascontiguousarray(query, dtype=np.float32)
        pool = None
        if self._threads > 1 and idx.size >= PARALLEL_MIN_ROWS:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self._threads, thread_name_prefix="recognar-idx")
            pool = self._pool
        return [
            IndexHit(self._code_gid[code], score, proto_id)
            for code, score, proto_id in idx.search(
                q, k, dom, self._per_gid_hint, pool, self._threads
            )
        ]

    def close(self) -> None:
        """Release the worker threads (the index stays usable, single-threaded)."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def clear(self) -> None:
        self.close()
        self._models.clear()
        self._gid_code.clear()
        self._code_gid.clear()
