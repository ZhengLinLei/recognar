"""Pose source from GPS / INS fixes in a CSV file, in a local ENU frame.

CSV with a header row. Recognised columns (case-insensitive):

* ``timestamp`` (or ``t``, ``time``) - seconds, robot clock
* ``lat`` / ``latitude``, ``lon`` / ``longitude`` - WGS84 degrees
* ``alt`` / ``altitude`` - metres above the ellipsoid (default 0 if missing)
* ``heading`` - compass heading, clockwise from North, **or** ``yaw`` - ENU yaw,
  counter-clockwise from East (one of them is required)
* ``pitch``, ``roll`` - optional, ROS body convention (x fwd, y left, z up; positive
  pitch = nose down)

Angles are degrees unless ``GpsCsvSettings.angles_in_degrees`` is False.

The body pose in ENU is ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` at the ENU position of the
fix; the camera pose is ``T_enu_body @ T_body_cam``. The ENU origin is the configured
``GeoOrigin`` (use a fixed one so landmarks persist across days) or, if None, the first fix.

WGS84 -> ECEF -> ENU is implemented here (no pyproj).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from recognar.core.config import GeoOrigin
from recognar.core.types import FloatArray, Pose
from recognar.sources.pose_list import ListPoseSource, make_transform, rpy_to_matrix

# WGS84 ellipsoid
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> FloatArray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    s = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
    return np.array(
        [
            (n + alt_m) * math.cos(lat) * math.cos(lon),
            (n + alt_m) * math.cos(lat) * math.sin(lon),
            (n * (1.0 - WGS84_E2) + alt_m) * s,
        ],
        dtype=np.float64,
    )


def ecef_to_geodetic(xyz: FloatArray) -> tuple[float, float, float]:
    """Inverse of ``geodetic_to_ecef`` (iterative, sub-millimetre)."""
    x, y, z = (float(v) for v in xyz)
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    alt = 0.0
    for _ in range(10):
        s = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
        alt = p / math.cos(lat) - n if abs(lat) < math.radians(89) else z / s - n * (1.0 - WGS84_E2)
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * n / (n + alt)))
    return math.degrees(lat), math.degrees(lon), alt


def _ecef_to_enu_rotation(lat_deg: float, lon_deg: float) -> FloatArray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    return np.array(
        [[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]], dtype=np.float64
    )


class EnuConverter:
    """WGS84 <-> local ENU (east, north, up) around a fixed origin."""

    def __init__(self, origin: GeoOrigin) -> None:
        self.origin = origin
        self._ecef0 = geodetic_to_ecef(origin.latitude, origin.longitude, origin.altitude)
        self._R = _ecef_to_enu_rotation(origin.latitude, origin.longitude)

    def to_enu(self, lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> FloatArray:
        out: FloatArray = self._R @ (geodetic_to_ecef(lat_deg, lon_deg, alt_m) - self._ecef0)
        return out

    def to_geodetic(self, enu: FloatArray) -> tuple[float, float, float]:
        """ENU point -> (lat, lon, alt); e.g. to report a fire's position."""
        return ecef_to_geodetic(self._R.T @ np.asarray(enu, dtype=np.float64) + self._ecef0)


class GpsCsvSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    angles_in_degrees: bool = True
    max_gap_s: float = Field(2.0, gt=0)
    tolerance_s: float = Field(0.0, ge=0)
    delimiter: str = ","


_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "t", "time", "stamp"),
    "lat": ("lat", "latitude"),
    "lon": ("lon", "lng", "long", "longitude"),
    "alt": ("alt", "altitude", "height"),
    "heading": ("heading",),
    "yaw": ("yaw",),
    "pitch": ("pitch",),
    "roll": ("roll",),
}


def _pick(row: Mapping[str, str], key: str) -> float | None:
    for name in _ALIASES[key]:
        v = row.get(name)
        if v is not None and v.strip() != "":
            return float(v)
    return None


def fixes_to_body_poses(
    rows: Iterable[Mapping[str, str]],
    converter: EnuConverter | None,
    settings: GpsCsvSettings,
    frame_id: str = "enu",
) -> tuple[list[Pose], EnuConverter | None]:
    """Convert CSV rows (lower-cased keys) to ENU body poses. Creates the converter from
    the first fix if None."""
    poses: list[Pose] = []
    conv = converter
    k = math.pi / 180.0 if settings.angles_in_degrees else 1.0
    for n, row in enumerate(rows, 2):
        t, lat, lon = _pick(row, "timestamp"), _pick(row, "lat"), _pick(row, "lon")
        if t is None or lat is None or lon is None:
            raise ValueError(f"row {n}: timestamp, lat and lon are required")
        alt = _pick(row, "alt") or 0.0
        heading, yaw = _pick(row, "heading"), _pick(row, "yaw")
        if yaw is not None:
            yaw_rad = yaw * k
        elif heading is not None:
            yaw_rad = math.pi / 2.0 - heading * k
        else:
            raise ValueError(f"row {n}: a heading or yaw column is required")
        pitch = (_pick(row, "pitch") or 0.0) * k
        roll = (_pick(row, "roll") or 0.0) * k
        if conv is None:
            conv = EnuConverter(GeoOrigin(latitude=lat, longitude=lon, altitude=alt))
        T = make_transform(rpy_to_matrix(roll, pitch, yaw_rad), conv.to_enu(lat, lon, alt))
        poses.append(Pose(timestamp=t, T_world_cam=T, frame_id=frame_id))
    return poses, conv


class GpsPoseSource(ListPoseSource):
    """``PoseSource`` from a GPS/INS CSV file, in a local ENU frame (``frame_id="enu"``)."""

    def __init__(
        self,
        path: str | Path,
        origin: GeoOrigin | None = None,
        *,
        T_body_cam: FloatArray | None = None,
        frame_id: str = "enu",
        settings: GpsCsvSettings | None = None,
    ) -> None:
        s = settings or GpsCsvSettings()
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=s.delimiter)
            rows = [{(k or "").strip().lower(): (v or "") for k, v in r.items()} for r in reader]
        poses, conv = fixes_to_body_poses(
            rows, EnuConverter(origin) if origin is not None else None, s, frame_id
        )
        self.converter = conv
        super().__init__(
            poses,
            frame_id,
            T_base_cam=T_body_cam,
            max_gap_s=s.max_gap_s,
            tolerance_s=s.tolerance_s,
        )

    @property
    def origin(self) -> GeoOrigin | None:
        return None if self.converter is None else self.converter.origin
