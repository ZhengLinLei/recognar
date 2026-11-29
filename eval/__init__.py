"""Recognar evaluation harness (WP-G).

Measures whether Recognar does its job - *same physical object, same gid, across time* -
and catches regressions. Everything here is written against the core interfaces
(``Embedder``, ``Detector``, ``IdentityResolver``, ``LandmarkMap``), so the same benchmarks
run with today's placeholder resolver and with the real one.

Layout:
    * ``eval.metrics``  - pure numpy metrics (re-ID, tracking / long-term identity, landmarks).
    * ``eval.datasets`` - dataset loaders and downloader scripts (never run in CI).
    * ``eval.runners``  - benchmarks that produce JSON + Markdown reports in ``eval/reports/``.
    * ``eval.synthetic`` - synthetic embeddings, MOT sequences and a scripted detector.

Run a benchmark with ``python -m eval.runners.<name> --help`` (see
``docs/modules/evaluation.md``). There is no stdlib module called ``eval``, so the package
name is safe; only a bare ``import eval`` would shadow the ``eval()`` builtin in the
importing namespace, so prefer ``from eval.metrics import reid``.
"""

from __future__ import annotations

__all__: list[str] = []
