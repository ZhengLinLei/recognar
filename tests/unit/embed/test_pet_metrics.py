from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from recognar.embed._pet_metrics import list_identity_folder, reid_metrics


def _unit(v: list[list[float]]) -> npt.NDArray[np.float32]:
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_perfect_separation() -> None:
    feats = _unit([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]])
    m = reid_metrics(feats, ["a", "a", "b", "b"])
    assert (m.rank1, m.rank5, m.mAP, m.num_queries) == (1.0, 1.0, 1.0, 4)


def test_known_map_value() -> None:
    # Query of id "a" against a gallery ranked [b, a, a] -> AP = (1/2 + 2/3) / 2.
    q = _unit([[1, 0]])
    g = _unit([[1, 0.01], [1, 0.2], [1, 0.5]])
    m = reid_metrics(q, ["a"], g, ["b", "a", "a"])
    assert m.rank1 == 0.0
    assert m.rank5 == 1.0
    assert m.mAP == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_queries_without_positive_are_skipped() -> None:
    feats = _unit([[1, 0], [0, 1], [0.9, 0.1]])
    m = reid_metrics(feats, ["a", "b", "a"])
    assert m.num_queries == 2
    empty = reid_metrics(_unit([[1, 0]]), ["a"])
    assert empty.num_queries == 0


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        reid_metrics(_unit([[1, 0]]), ["a", "b"])


def test_list_identity_folder(tmp_path: Path) -> None:
    for ident, n in {"jack": 3, "rex": 2, "solo": 1}.items():
        d = tmp_path / ident
        d.mkdir()
        for i in range(n):
            (d / f"{i}.jpg").write_bytes(b"")
    (tmp_path / "jack" / "notes.txt").write_text("x")
    items = list_identity_folder(tmp_path)
    assert [i for _, i in items] == ["jack"] * 3 + ["rex"] * 2
    with pytest.raises(NotADirectoryError):
        list_identity_folder(tmp_path / "missing")
