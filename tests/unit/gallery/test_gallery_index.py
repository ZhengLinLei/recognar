from __future__ import annotations

import numpy as np
import pytest

from recognar.core.types import Domain
from recognar.gallery import VectorIndex
from recognar.gallery import index as index_mod


def _reference(
    vecs: np.ndarray, gids: list[str], doms: list[Domain], q: np.ndarray, k: int, dom: Domain | None
) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    for v, g, d in zip(vecs, gids, doms, strict=True):
        if dom is not None and d is not dom:
            continue
        s = float(v @ q)
        best[g] = max(best.get(g, -np.inf), s)
    return sorted(best.items(), key=lambda kv: -kv[1])[:k]


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("hint", [1, 8])
def test_search_matches_brute_force(
    threads: int, hint: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_mod, "PARALLEL_MIN_ROWS", 100)
    rng = np.random.default_rng(0)
    n, dim = 600, 24
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    # Uneven group sizes (some identities exceed the hint) exercise the fallback path.
    gids = [f"g{int(i**0.5)}" for i in range(n)]
    domains = list(Domain)
    doms = [domains[int(g[1:]) % 3] for g in gids]
    idx = VectorIndex(per_gid_hint=hint, threads=threads)
    for i in range(n):
        idx.add("m", i + 1, gids[i], doms[i], vecs[i])
    try:
        for t in range(20):
            q = vecs[(t * 37) % n] if t % 2 else rng.standard_normal(dim).astype(np.float32)
            q = (q / np.linalg.norm(q)).astype(np.float32)
            for dom in (None, Domain.PET):
                for k in (1, 5, 50):
                    got = [(h.gid, h.score) for h in idx.search("m", q, k, dom)]
                    want = _reference(vecs, gids, doms, q, k, dom)
                    assert [g for g, _ in got] == [g for g, _ in want]
                    assert [s for _, s in got] == pytest.approx([s for _, s in want], abs=1e-5)
    finally:
        idx.close()


def test_remove_reassign_and_forget() -> None:
    idx = VectorIndex()
    e = np.eye(4, dtype=np.float32)
    idx.add("m", 1, "a", Domain.PERSON, e[0])
    idx.add("m", 2, "a", Domain.PERSON, e[1])
    idx.add("m", 3, "b", Domain.PERSON, e[2])
    idx.remove("m", 1)  # swap-remove moves row of proto 3
    assert idx.size("m") == 2
    assert idx.search("m", e[2], 5)[0].gid == "b"
    assert idx.protos_of("a", "m") == [2]
    idx.reassign("m", 3, "a", Domain.PERSON)
    assert idx.protos_of("a", "m") == [2, 3]
    assert not idx.contains_gid("b")
    idx.forget_gid("b")
    with pytest.raises(RuntimeError):
        idx.forget_gid("a")
    idx.remove("m", 2)
    idx.remove("m", 3)
    assert idx.models() == []
    assert idx.search("m", e[0], 5) == []


def test_add_validates_dim_and_duplicates() -> None:
    idx = VectorIndex()
    idx.add("m", 1, "a", Domain.OBJECT, np.ones(4, dtype=np.float32) / 2)
    with pytest.raises(ValueError):
        idx.add("m", 2, "a", Domain.OBJECT, np.ones(3, dtype=np.float32))
    with pytest.raises(KeyError):
        idx.add("m", 1, "a", Domain.OBJECT, np.ones(4, dtype=np.float32) / 2)


def test_grows_past_initial_capacity() -> None:
    idx = VectorIndex()
    rng = np.random.default_rng(1)
    for i in range(500):
        v = rng.standard_normal(8).astype(np.float32)
        idx.add("m", i, f"g{i}", Domain.OBJECT, v / np.linalg.norm(v))
    assert idx.size() == 500
    assert len(idx.search("m", idx.vector("m", 123), 3)) == 3
    assert idx.search("m", idx.vector("m", 123), 3)[0].gid == "g123"
