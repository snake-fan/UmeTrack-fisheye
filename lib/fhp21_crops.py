"""Build UmeTrack crop cameras from finalized FHP21 pose estimates.

The fisheye-handpose worker exports landmarks in metres in the rectified left
camera frame.  UmeTrack cameras for the Orbbec recordings use the original
left-camera frame as their world frame and millimetres as their length unit.
This module is the small, dependency-free adapter between those contracts.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lib.common import camera
from lib.common.crop import gen_crop_parameters_from_points
from lib.common.hand import LEFT_HAND_INDEX, RIGHT_HAND_INDEX

PathLike = str | Path
PerHandCropCameras = dict[int, dict[int, camera.CameraModel]]
CropCamerasByTimestamp = dict[int, PerHandCropCameras]
LandmarksByTimestamp = dict[int, dict[int, np.ndarray]]

_FHP21_ARTIFACT_ROLES = {
    "fhp21_output",
    "worker_fhp21_output",
    "partial_fhp21_output",
    "worker_partial_fhp21_output",
}


class FHP21CropError(ValueError):
    """The FHP21 run cannot be converted into UmeTrack crop cameras."""


def _trace_path_and_root(run_or_trace: PathLike) -> tuple[Path, Path]:
    source = Path(run_or_trace).expanduser()
    trace_path = source / "trace.jsonl" if source.is_dir() else source
    trace_path = trace_path.resolve()
    if not trace_path.is_file():
        raise FileNotFoundError(f"FHP21 trace does not exist: {trace_path}")
    return trace_path, trace_path.parent


def _read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise FHP21CropError(f"cannot open JSONL {path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise FHP21CropError(
                    f"invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise FHP21CropError(f"{path} line {line_number} must contain a JSON object")
            yield line_number, value


def load_rectification_r1(run_or_trace: PathLike) -> np.ndarray:
    """Read the original-left to rectified-left rotation from ``trace.jsonl``.

    The canonical trace record is ``rectification_geometry_built`` and stores
    the matrix at ``payload.rectification.R1``.  Multiple identical records are
    tolerated, while conflicting matrices are rejected.
    """

    trace_path, _ = _trace_path_and_root(run_or_trace)
    matrices = []
    for _line_number, record in _read_jsonl(trace_path):
        if record.get("event") != "rectification_geometry_built":
            continue
        payload = record.get("payload")
        rectification = payload.get("rectification") if isinstance(payload, dict) else None
        raw_r1 = rectification.get("R1") if isinstance(rectification, dict) else None
        try:
            r1 = np.asarray(raw_r1, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if r1.shape == (3, 3) and bool(np.isfinite(r1).all()):
            matrices.append(r1)

    if not matrices:
        raise FHP21CropError(
            f"trace has no finite 3x3 payload.rectification.R1 record: {trace_path}"
        )
    first = matrices[0]
    if any(not np.allclose(first, item, rtol=0.0, atol=1e-12) for item in matrices[1:]):
        raise FHP21CropError("trace contains conflicting rectification R1 matrices")
    return first.copy()


def _artifact_rank(role: str) -> int:
    normalized = role.strip().lower().replace("-", "_")
    if normalized == "worker_fhp21_output":
        return 0
    if normalized == "fhp21_output":
        return 1
    if normalized == "worker_partial_fhp21_output":
        return 2
    return 3


def _artifact_path(root: Path, reference: dict[str, Any]) -> Path | None:
    raw_path = reference.get("relative_path", reference.get("path"))
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    relative = Path(raw_path)
    if relative.is_absolute():
        return None
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def resolve_fhp21_jsonl(
    run_or_trace: PathLike,
    fhp21_jsonl: PathLike | None = None,
) -> Path:
    """Resolve an explicit output or the content-addressed output in the trace.

    Relative explicit paths are interpreted relative to the run directory.  In
    a canonical imported H20 run the selected artifact has role
    ``worker_fhp21_output``.
    """

    trace_path, root = _trace_path_and_root(run_or_trace)
    if fhp21_jsonl is not None:
        explicit = Path(fhp21_jsonl).expanduser()
        explicit = explicit if explicit.is_absolute() else root / explicit
        explicit = explicit.resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"FHP21 JSONL does not exist: {explicit}")
        return explicit

    candidates = []
    seen = set()
    for _line_number, record in _read_jsonl(trace_path):
        references = []
        for field in ("blobs", "artifacts"):
            value = record.get(field)
            if isinstance(value, list):
                references.extend(item for item in value if isinstance(item, dict))
        for reference in references:
            role = reference.get("role")
            if not isinstance(role, str):
                continue
            normalized_role = role.strip().lower().replace("-", "_")
            if normalized_role not in _FHP21_ARTIFACT_ROLES:
                continue
            path = _artifact_path(root, reference)
            if path is None or path in seen:
                continue
            seen.add(path)
            candidates.append((_artifact_rank(normalized_role), path))

    if not candidates:
        raise FHP21CropError(f"trace has no readable FHP21 output content artifact: {trace_path}")
    candidates.sort(key=lambda item: (item[0], str(item[1])))
    best_rank = candidates[0][0]
    best = [path for rank, path in candidates if rank == best_rank]
    if len(best) != 1:
        raise FHP21CropError("trace references multiple equally preferred FHP21 output artifacts")
    return best[0]


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _mean_numbers(value: Any) -> float | None:
    if not isinstance(value, (list, tuple)):
        return None
    numbers = [_finite_number(item) for item in value]
    finite = [item for item in numbers if item is not None]
    return sum(finite) / len(finite) if finite else None


def _timestamp_us(record: dict[str, Any]) -> int | None:
    value = record.get("timestamp_us")
    if not isinstance(value, bool) and isinstance(value, int) and value >= 0:
        return value
    value = record.get("timestamp_ns")
    if not isinstance(value, bool) and isinstance(value, int) and value >= 0:
        return value // 1_000
    return None


def _handedness(record: dict[str, Any]) -> tuple[int, float] | None:
    probabilities = record.get("handedness_probabilities")
    if isinstance(probabilities, dict):
        left = _finite_number(probabilities.get("left"))
        right = _finite_number(probabilities.get("right"))
        unknown = _finite_number(probabilities.get("unknown"))
        if left is None or right is None:
            return None
        unknown = -math.inf if unknown is None else unknown
        # Do not manufacture a side for an unknown or exactly ambiguous hand.
        if left == right or max(left, right) <= unknown:
            return None
        return (LEFT_HAND_INDEX, left) if left > right else (RIGHT_HAND_INDEX, right)

    label = record.get("handedness")
    if isinstance(label, str):
        normalized = label.strip().lower()
        if normalized == "left":
            return LEFT_HAND_INDEX, 1.0
        if normalized == "right":
            return RIGHT_HAND_INDEX, 1.0
    return None


def _explicit_quality(record: dict[str, Any]) -> float | None:
    for field in ("quality_score", "confidence_score", "score"):
        value = _finite_number(record.get(field))
        if value is not None:
            return value
    quality = record.get("quality")
    if isinstance(quality, dict):
        return _finite_number(quality.get("score"))
    return None


def _quality_key(record: dict[str, Any], handedness_probability: float) -> tuple[float, ...]:
    """Return a deterministic, higher-is-better quality ordering.

    The operational FHP21 contract often leaves calibrated confidence unset, so
    this falls through to stereo support, detector scores, MANO RMSE, and
    reprojection residuals.  Missing evidence always ranks below present evidence.
    """

    explicit = _explicit_quality(record)
    confidence = _mean_numbers(record.get("confidence_probability"))

    support = record.get("support_view_ids")
    support_count = 0.0
    if isinstance(support, list):
        support_count = float(sum(len(set(item)) for item in support if isinstance(item, list)))

    raw = record.get("raw")
    metrics = raw.get("metrics") if isinstance(raw, dict) else None
    detector_scores = []
    if isinstance(metrics, list):
        for metric in metrics:
            if not isinstance(metric, dict):
                continue
            for field in ("left_score", "right_score"):
                number = _finite_number(metric.get(field))
                if number is not None:
                    detector_scores.append(number)
    detector_score = sum(detector_scores) / len(detector_scores) if detector_scores else -1.0

    residual_values = []
    residuals = record.get("reprojection_residuals_px")
    if isinstance(residuals, list):
        for residual in residuals:
            if not isinstance(residual, dict):
                continue
            for value in residual.values():
                number = _finite_number(value)
                if number is not None:
                    residual_values.append(number)
    mean_residual = sum(residual_values) / len(residual_values) if residual_values else math.inf

    mano = record.get("mano")
    mano_rmse = _finite_number(mano.get("rmse_m")) if isinstance(mano, dict) else None
    return (
        -math.inf if explicit is None else explicit,
        -1.0 if confidence is None else confidence,
        handedness_probability,
        support_count,
        detector_score,
        -math.inf if mano_rmse is None else -mano_rmse,
        -mean_residual,
    )


def _landmarks_rectified_m(record: dict[str, Any]) -> np.ndarray | None:
    try:
        points = np.asarray(record.get("landmarks_xyz_m"), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if points.shape != (21, 3) or not bool(np.isfinite(points).all()):
        return None
    return points


def load_fhp21_landmarks_by_timestamp(
    run_or_trace: PathLike,
    fhp21_jsonl: PathLike | None = None,
) -> LandmarksByTimestamp:
    """Load the best finite FHP21 record for each timestamp and handedness.

    Returned coordinates are in millimetres in the original left-camera/world
    frame.  FHP21's column-vector transform ``X_left = R1.T @ X_rect`` is
    implemented below as the equivalent row-vector multiplication.
    """

    r1 = load_rectification_r1(run_or_trace)
    output_path = resolve_fhp21_jsonl(run_or_trace, fhp21_jsonl)
    selected: dict[int, dict[int, tuple[tuple[float, ...], np.ndarray]]] = {}

    for _line_number, record in _read_jsonl(output_path):
        if record.get("output_status") != "PRODUCED":
            continue
        timestamp_us = _timestamp_us(record)
        hand = _handedness(record)
        points_rectified_m = _landmarks_rectified_m(record)
        if timestamp_us is None or hand is None or points_rectified_m is None:
            continue
        hand_idx, probability = hand
        points_left_mm = (points_rectified_m @ r1) * 1_000.0
        quality = _quality_key(record, probability)
        per_hand = selected.setdefault(timestamp_us, {})
        previous = per_hand.get(hand_idx)
        if previous is None or quality > previous[0]:
            per_hand[hand_idx] = (quality, points_left_mm)

    return {
        timestamp_us: {
            hand_idx: quality_and_points[1].copy()
            for hand_idx, quality_and_points in sorted(per_hand.items())
        }
        for timestamp_us, per_hand in sorted(selected.items())
    }


def _camera_items(
    source_cameras: Sequence[camera.CameraModel] | Mapping[int, camera.CameraModel],
) -> tuple[tuple[int, camera.CameraModel], ...]:
    if isinstance(source_cameras, Mapping):
        items = tuple(sorted(source_cameras.items(), key=lambda item: item[0]))
        if any(isinstance(index, bool) or not isinstance(index, int) for index, _ in items):
            raise TypeError("source camera mapping keys must be integer camera indices")
    else:
        items = tuple(enumerate(source_cameras))
    if len(items) != 2:
        raise ValueError("FHP21 crops require exactly two source cameras")
    return items


def build_fhp21_crop_cameras(
    run_or_trace: PathLike,
    source_cameras: Sequence[camera.CameraModel] | Mapping[int, camera.CameraModel],
    fhp21_jsonl: PathLike | None = None,
    crop_size: tuple[int, int] = (96, 96),
    focal_multiplier: float = 0.95,
) -> CropCamerasByTimestamp:
    """Generate a 96x96 crop camera for both source views of every selected hand."""

    if (
        not isinstance(crop_size, tuple)
        or len(crop_size) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in crop_size
        )
    ):
        raise ValueError("crop_size must contain two positive integers")
    camera_items = _camera_items(source_cameras)
    landmarks = load_fhp21_landmarks_by_timestamp(run_or_trace, fhp21_jsonl)
    result: CropCamerasByTimestamp = {}
    for timestamp_us, per_hand_points in landmarks.items():
        per_hand_cameras: PerHandCropCameras = {}
        for hand_idx, points_left_mm in per_hand_points.items():
            per_camera = {}
            for camera_idx, source_camera in camera_items:
                per_camera[camera_idx] = gen_crop_parameters_from_points(
                    source_camera,
                    points_left_mm,
                    crop_size,
                    mirror_img_x=(hand_idx == RIGHT_HAND_INDEX),
                    focal_multiplier=focal_multiplier,
                )
            per_hand_cameras[hand_idx] = per_camera
        result[timestamp_us] = per_hand_cameras
    return result


def load_fhp21_crop_cameras(
    run_or_trace: PathLike,
    source_cameras: Sequence[camera.CameraModel] | Mapping[int, camera.CameraModel],
    fhp21_jsonl: PathLike | None = None,
    crop_size: tuple[int, int] = (96, 96),
    focal_multiplier: float = 0.95,
) -> CropCamerasByTimestamp:
    """Compatibility-named wrapper around :func:`build_fhp21_crop_cameras`."""

    return build_fhp21_crop_cameras(
        run_or_trace,
        source_cameras,
        fhp21_jsonl=fhp21_jsonl,
        crop_size=crop_size,
        focal_multiplier=focal_multiplier,
    )


class FHP21CropProvider(Mapping[int, PerHandCropCameras]):
    """Read-only timestamp lookup used by an inference runner.

    ``provider[timestamp_us]`` is strict. ``cameras_at(timestamp_us)`` performs
    nearest-neighbour lookup within the configured tolerance (5 ms by default),
    which accounts for a stereo pair timestamp differing slightly from the left
    image timestamp. Pass a zero tolerance for exact-only lookup.
    """

    def __init__(
        self,
        cameras_by_timestamp: CropCamerasByTimestamp,
        max_timestamp_delta_us: int = 5_000,
    ) -> None:
        if (
            isinstance(max_timestamp_delta_us, bool)
            or not isinstance(max_timestamp_delta_us, int)
            or max_timestamp_delta_us < 0
        ):
            raise ValueError("max_timestamp_delta_us must be a non-negative integer")
        self._cameras_by_timestamp = dict(cameras_by_timestamp)
        self._timestamps_us = tuple(sorted(self._cameras_by_timestamp))
        self.max_timestamp_delta_us = max_timestamp_delta_us

    @classmethod
    def from_run(
        cls,
        run_or_trace: PathLike,
        source_cameras: Sequence[camera.CameraModel] | Mapping[int, camera.CameraModel],
        fhp21_jsonl: PathLike | None = None,
        crop_size: tuple[int, int] = (96, 96),
        focal_multiplier: float = 0.95,
        max_timestamp_delta_us: int = 5_000,
    ) -> FHP21CropProvider:
        return cls(
            build_fhp21_crop_cameras(
                run_or_trace,
                source_cameras,
                fhp21_jsonl=fhp21_jsonl,
                crop_size=crop_size,
                focal_multiplier=focal_multiplier,
            ),
            max_timestamp_delta_us=max_timestamp_delta_us,
        )

    def __getitem__(self, timestamp_us: int) -> PerHandCropCameras:
        return self._cameras_by_timestamp[timestamp_us]

    def __iter__(self) -> Iterator[int]:
        return iter(self._cameras_by_timestamp)

    def __len__(self) -> int:
        return len(self._cameras_by_timestamp)

    @property
    def timestamps_us(self) -> tuple[int, ...]:
        return self._timestamps_us

    def cameras_at(
        self,
        timestamp_us: int,
        max_timestamp_delta_us: int | None = None,
    ) -> PerHandCropCameras:
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, int):
            raise TypeError("timestamp_us must be an integer")
        tolerance = (
            self.max_timestamp_delta_us
            if max_timestamp_delta_us is None
            else max_timestamp_delta_us
        )
        if isinstance(tolerance, bool) or not isinstance(tolerance, int) or tolerance < 0:
            raise ValueError("max_timestamp_delta_us must be a non-negative integer")
        exact = self._cameras_by_timestamp.get(timestamp_us)
        if exact is not None or not self._timestamps_us or tolerance == 0:
            return {} if exact is None else exact

        insertion = bisect_left(self._timestamps_us, timestamp_us)
        candidates = []
        if insertion > 0:
            candidates.append(self._timestamps_us[insertion - 1])
        if insertion < len(self._timestamps_us):
            candidates.append(self._timestamps_us[insertion])
        nearest = min(candidates, key=lambda value: (abs(value - timestamp_us), value))
        if abs(nearest - timestamp_us) > tolerance:
            return {}
        return self._cameras_by_timestamp[nearest]


__all__ = [
    "CropCamerasByTimestamp",
    "FHP21CropError",
    "FHP21CropProvider",
    "LandmarksByTimestamp",
    "PerHandCropCameras",
    "build_fhp21_crop_cameras",
    "load_fhp21_crop_cameras",
    "load_fhp21_landmarks_by_timestamp",
    "load_rectification_r1",
    "resolve_fhp21_jsonl",
]
