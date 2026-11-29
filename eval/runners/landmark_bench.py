"""Static-landmark benchmark: revisit consistency and wrong merges.

A robot drives ``--passes`` laps past GT landmarks; each pass observes every landmark a few
times with Gaussian position noise (``--noise`` m) and occasionally a spurious detection.
Observations are associated by a ``LandmarkMap`` (``associate`` then ``upsert``) and scored
with ``eval.metrics.landmarks.landmark_metrics``.

    python -m eval.runners.landmark_bench                       # built-in baseline map
    python -m eval.runners.landmark_bench --map pkg.mod:make_map  # e.g. WP-B's map

``--map module:callable`` is called with ``radius_m`` and must return an object with the
``LandmarkMap.associate`` / ``upsert`` methods.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from eval.metrics.landmarks import LandmarkObservation, landmark_metrics
from eval.report import write_report
from recognar.core.types import FloatArray, LandmarkMatch

F64 = npt.NDArray[np.float64]


class AssociatingMap(Protocol):
    """The part of ``LandmarkMap`` this benchmark needs."""

    def associate(
        self, cls: str, position: FloatArray, covariance: FloatArray | None = None
    ) -> LandmarkMatch | None: ...

    def upsert(
        self,
        cls: str,
        position: FloatArray,
        timestamp: float,
        gid: str | None = None,
        covariance: FloatArray | None = None,
        anchor: str | None = None,
    ) -> str: ...


class NearestNeighbourMap:
    """Baseline: nearest landmark of the same class within ``radius_m``; running mean."""

    def __init__(self, radius_m: float) -> None:
        self.radius_m = radius_m
        self._pos: dict[str, tuple[str, F64, int]] = {}

    def associate(
        self, cls: str, position: FloatArray, covariance: FloatArray | None = None
    ) -> LandmarkMatch | None:
        best: LandmarkMatch | None = None
        for gid, (c, pos, _) in self._pos.items():
            d = float(np.linalg.norm(pos - position))
            if c == cls and d <= self.radius_m and (best is None or d < best.distance):
                best = LandmarkMatch(gid, d, 1.0 - d / self.radius_m)
        return best

    def upsert(
        self,
        cls: str,
        position: FloatArray,
        timestamp: float,
        gid: str | None = None,
        covariance: FloatArray | None = None,
        anchor: str | None = None,
    ) -> str:
        p = np.asarray(position, dtype=np.float64)
        if gid is None or gid not in self._pos:
            gid = gid or f"lmk-{len(self._pos) + 1:04d}"
            self._pos[gid] = (cls, p, 1)
        else:
            c, old, n = self._pos[gid]
            self._pos[gid] = (c, (old * n + p) / (n + 1), n + 1)
        return gid


@dataclass(frozen=True)
class LandmarkScenario:
    num_landmarks: int = 20
    passes: int = 5
    obs_per_pass: int = 3
    noise_m: float = 0.3
    min_separation_m: float = 4.0
    extent_m: float = 100.0
    clutter_prob: float = 0.05
    seed: int = 0


@dataclass(frozen=True)
class RawObservation:
    position: F64
    timestamp: float
    pass_id: int


def make_landmarks(sc: LandmarkScenario) -> dict[str, F64]:
    rng = np.random.default_rng(sc.seed)
    pts: list[F64] = []
    while len(pts) < sc.num_landmarks:
        p = np.array([*rng.uniform(0, sc.extent_m, 2), 0.0])
        if all(np.linalg.norm(p - q) >= sc.min_separation_m for q in pts):
            pts.append(p)
    return {f"gt{i:03d}": p for i, p in enumerate(pts)}


def make_observations(sc: LandmarkScenario, gt: dict[str, F64]) -> list[RawObservation]:
    rng = np.random.default_rng(sc.seed + 1)
    out: list[RawObservation] = []
    t = 0.0
    for k in range(sc.passes):
        for pos in gt.values():
            for _ in range(sc.obs_per_pass):
                t += 0.5
                noise = np.append(rng.normal(0.0, sc.noise_m, 2), 0.0)
                out.append(RawObservation(pos + noise, t, k))
            if rng.random() < sc.clutter_prob:
                out.append(RawObservation(rng.uniform(0, sc.extent_m, 3) * [1, 1, 0], t, k))
        t += 600.0
    return out


def run_map(
    landmark_map: AssociatingMap, observations: Sequence[RawObservation], cls: str = "landmark"
) -> list[LandmarkObservation]:
    out: list[LandmarkObservation] = []
    for ob in observations:
        match = landmark_map.associate(cls, ob.position)
        gid = landmark_map.upsert(
            cls, ob.position, ob.timestamp, gid=None if match is None else match.gid
        )
        out.append(LandmarkObservation(gid, ob.timestamp, position=ob.position, pass_id=ob.pass_id))
    return out


def run_benchmark(
    sc: LandmarkScenario, make_map: Callable[[float], AssociatingMap], radius_m: float
) -> dict[str, Any]:
    gt = make_landmarks(sc)
    obs = run_map(make_map(radius_m), make_observations(sc, gt))
    res = landmark_metrics(gt, obs, max_assoc_dist_m=radius_m, merge_distance_m=2 * radius_m)
    return res.as_dict()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Recognar static-landmark benchmark")
    p.add_argument("--map", default="baseline", help="'baseline' or module:callable(radius)")
    p.add_argument("--radius", type=float, default=1.5)
    p.add_argument("--landmarks", type=int, default=20)
    p.add_argument("--passes", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sc = LandmarkScenario(
        num_landmarks=args.landmarks, passes=args.passes, noise_m=args.noise, seed=args.seed
    )
    if args.map == "baseline":
        make_map: Callable[[float], AssociatingMap] = NearestNeighbourMap
    else:
        module, _, attr = args.map.partition(":")
        make_map = getattr(importlib.import_module(module), attr)
    metrics = run_benchmark(sc, make_map, args.radius)
    cfg = {"map": args.map, "radius_m": args.radius, "scenario": sc.__dict__}
    json_path, md_path = write_report("landmark_bench", metrics, cfg, args.out_dir)
    print(metrics)
    print(f"report: {json_path}\n        {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
