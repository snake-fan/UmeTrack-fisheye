"""Detector-independent stereo geometry for bootstrapping UmeTrack crops.

The released UmeTrack model is a crop-level regressor.  This module turns 2D
hand-landmark detections in the original Orbbec fisheye images into the
``PinholePlaneCameraModel`` crops consumed by :class:`lib.tracker.tracker.HandTracker`.

All 3D values use the same world frame and millimetre unit as the source camera
models.  Hand indices follow UmeTrack's convention: ``0`` is anatomical left
and ``1`` is anatomical right.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from lib.common import camera as camera_lib
from lib.common.crop import gen_crop_parameters_from_points

# Keep this geometry layer importable without loading PyTorch.  These values are
# the public UmeTrack hand/landmark conventions from ``lib.common.hand``.
NUM_LANDMARKS_PER_HAND = 21
LEFT_HAND_INDEX = 0
RIGHT_HAND_INDEX = 1


class StereoHandGeometryError(RuntimeError):
    """Stereo detections or camera geometry cannot produce a usable hand crop."""


def _readonly_array(value, *, dtype, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric: {exc}") from exc
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    array = np.array(array, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class HandDetection2D:
    """A detector-neutral 21-landmark hand observation in raw image pixels.

    ``p_left`` is the probability that this is an anatomical left hand after
    undoing any detector-specific input mirroring.  It is not the camera side.
    Missing landmarks may use non-finite coordinates only when their score is
    exactly zero.
    """

    view_index: int
    keypoints_uv: np.ndarray
    keypoint_scores: np.ndarray
    bbox_xyxy: np.ndarray
    score: float
    p_left: float

    def __post_init__(self) -> None:
        try:
            view_index = operator.index(self.view_index)
        except TypeError as exc:
            raise TypeError("view_index must be an integer") from exc
        if isinstance(self.view_index, bool) or view_index < 0:
            raise ValueError("view_index must be a non-negative integer")

        keypoints = _readonly_array(
            self.keypoints_uv,
            dtype=np.float64,
            shape=(NUM_LANDMARKS_PER_HAND, 2),
            name="keypoints_uv",
        )
        scores = _readonly_array(
            self.keypoint_scores,
            dtype=np.float64,
            shape=(NUM_LANDMARKS_PER_HAND,),
            name="keypoint_scores",
        )
        bbox = _readonly_array(
            self.bbox_xyxy,
            dtype=np.float64,
            shape=(4,),
            name="bbox_xyxy",
        )

        if not np.isfinite(scores).all() or np.any((scores < 0.0) | (scores > 1.0)):
            raise ValueError("keypoint_scores must be finite probabilities in [0, 1]")
        finite_keypoints = np.isfinite(keypoints).all(axis=1)
        if np.any((~finite_keypoints) & (scores > 0.0)):
            raise ValueError("non-finite keypoints must have a zero keypoint score")
        if not np.isfinite(bbox).all():
            raise ValueError("bbox_xyxy must be finite")
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("bbox_xyxy must satisfy x2 > x1 and y2 > y1")

        score = float(self.score)
        p_left = float(self.p_left)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("score must be a finite probability in [0, 1]")
        if not math.isfinite(p_left) or not 0.0 <= p_left <= 1.0:
            raise ValueError("p_left must be a finite probability in [0, 1]")

        object.__setattr__(self, "view_index", view_index)
        object.__setattr__(self, "keypoints_uv", keypoints)
        object.__setattr__(self, "keypoint_scores", scores)
        object.__setattr__(self, "bbox_xyxy", bbox)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "p_left", p_left)


@dataclass(frozen=True)
class UndistortionResult:
    """Undistorted arctan-plane coordinates and a per-point validity mask."""

    points: np.ndarray
    valid: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class WorldRayBundle:
    """World-space ray origins/directions corresponding to an array of pixels."""

    origins_world_mm: np.ndarray
    directions_world: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class TriangulationResult:
    """Closest-point triangulation results for corresponding ray pairs."""

    points_world_mm: np.ndarray
    valid: np.ndarray
    confidence: np.ndarray
    left_range_mm: np.ndarray
    right_range_mm: np.ndarray
    ray_gap_mm: np.ndarray
    crossing_angle_degrees: np.ndarray

    @property
    def valid_count(self) -> int:
        return int(np.count_nonzero(self.valid))


@dataclass(frozen=True)
class StereoMatchDiagnostics:
    """Geometry and handedness evidence used for one association."""

    shared_keypoints: int
    triangulated_keypoints: int
    median_epipolar_error_px: float | None
    median_ray_gap_mm: float | None
    handedness_disagreement: float
    association_cost: float


@dataclass(frozen=True)
class StereoHandMatch:
    """One anatomical hand assembled from one or two camera detections."""

    hand_idx: int
    left_detection: HandDetection2D | None
    right_detection: HandDetection2D | None
    p_left: float
    triangulation: TriangulationResult | None
    diagnostics: StereoMatchDiagnostics

    @property
    def candidates(self) -> tuple[HandDetection2D, ...]:
        return tuple(
            detection
            for detection in (self.left_detection, self.right_detection)
            if detection is not None
        )

    @property
    def source(self) -> str:
        return "stereo" if len(self.candidates) == 2 else "mono"


class _AssociationCandidate(NamedTuple):
    cost: float
    diagnostics: StereoMatchDiagnostics
    triangulation: TriangulationResult


class _UnassignedObservation(NamedTuple):
    left: HandDetection2D | None
    right: HandDetection2D | None
    p_left: float
    triangulation: TriangulationResult | None
    diagnostics: StereoMatchDiagnostics
    quality: float


def _distortion_residual(source_camera: camera_lib.CameraModel, point, target) -> np.ndarray:
    return np.asarray(source_camera.distort.evaluate(point), dtype=np.float64) - target


def undistort_fisheye_pixels(
    source_camera: camera_lib.Fisheye62CameraModel,
    pixels_uv,
    *,
    max_iterations: int = 20,
    tolerance: float = 1e-10,
    finite_difference_step: float = 1e-6,
) -> UndistortionResult:
    """Numerically invert ``Fisheye62`` distortion for raw window coordinates.

    The forward camera model applies distortion in the arctan projection plane.
    A damped two-dimensional Newton solve is used here because the general
    Fisheye62 model includes tangential terms as well as six radial terms.
    Failed points are returned as NaNs with ``valid=False`` rather than causing
    every detection in the frame to fail.
    """

    pixels = np.asarray(pixels_uv, dtype=np.float64)
    if pixels.ndim == 0 or pixels.shape[-1] != 2:
        raise ValueError("pixels_uv must have shape (..., 2)")
    if isinstance(max_iterations, bool) or max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if tolerance <= 0.0 or finite_difference_step <= 0.0:
        raise ValueError("tolerance and finite_difference_step must be positive")

    leading_shape = pixels.shape[:-1]
    flat_pixels = pixels.reshape(-1, 2)
    target_points = (flat_pixels - np.asarray(source_camera.c)) / np.asarray(source_camera.f)
    output = np.full_like(target_points, np.nan)
    residuals = np.full(len(target_points), np.inf, dtype=np.float64)
    valid = np.zeros(len(target_points), dtype=bool)
    basis = np.eye(2, dtype=np.float64) * finite_difference_step

    for point_idx, target in enumerate(target_points):
        if not np.isfinite(target).all():
            continue
        estimate = target.copy()
        for _ in range(max_iterations):
            residual = _distortion_residual(source_camera, estimate, target)
            residual_norm = float(np.linalg.norm(residual))
            if not math.isfinite(residual_norm):
                break
            if residual_norm <= tolerance:
                valid[point_idx] = True
                break

            jacobian = np.column_stack(
                [
                    (
                        _distortion_residual(source_camera, estimate + delta, target)
                        - _distortion_residual(source_camera, estimate - delta, target)
                    )
                    / (2.0 * finite_difference_step)
                    for delta in basis
                ]
            )
            if not np.isfinite(jacobian).all() or abs(float(np.linalg.det(jacobian))) < 1e-12:
                break
            try:
                step = np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError:
                break
            step_norm = float(np.linalg.norm(step))
            if not math.isfinite(step_norm):
                break
            if step_norm > 0.5:
                step *= 0.5 / step_norm

            accepted = False
            damping = 1.0
            for _ in range(8):
                candidate = estimate - damping * step
                candidate_residual = _distortion_residual(source_camera, candidate, target)
                if (
                    np.isfinite(candidate_residual).all()
                    and np.linalg.norm(candidate_residual) < residual_norm
                ):
                    estimate = candidate
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                break

        final_residual = _distortion_residual(source_camera, estimate, target)
        residuals[point_idx] = float(np.linalg.norm(final_residual))
        if residuals[point_idx] <= tolerance:
            valid[point_idx] = True
        if valid[point_idx] and np.linalg.norm(estimate) < np.pi:
            output[point_idx] = estimate
        else:
            valid[point_idx] = False

    return UndistortionResult(
        points=output.reshape(leading_shape + (2,)),
        valid=valid.reshape(leading_shape),
        residual=residuals.reshape(leading_shape),
    )


def unproject_fisheye_pixels(
    source_camera: camera_lib.Fisheye62CameraModel,
    pixels_uv,
    **undistortion_options,
) -> WorldRayBundle:
    """Convert raw fisheye pixels into unit rays in the camera world frame."""

    undistorted = undistort_fisheye_pixels(
        source_camera,
        pixels_uv,
        **undistortion_options,
    )
    directions_eye = source_camera.unproject(undistorted.points)
    rotation = np.asarray(source_camera.camera_to_world_xf, dtype=np.float64)[:3, :3]
    translation = np.asarray(source_camera.camera_to_world_xf, dtype=np.float64)[:3, 3]
    directions_world = directions_eye.reshape(-1, 3) @ rotation.T
    lengths = np.linalg.norm(directions_world, axis=1)
    valid = undistorted.valid.reshape(-1) & np.isfinite(directions_world).all(axis=1)
    valid &= lengths > 1e-12
    directions_world[valid] /= lengths[valid, None]
    directions_world[~valid] = np.nan

    leading_shape = undistorted.valid.shape
    origins = np.broadcast_to(translation, leading_shape + (3,)).copy()
    return WorldRayBundle(
        origins_world_mm=origins,
        directions_world=directions_world.reshape(leading_shape + (3,)),
        valid=valid.reshape(leading_shape),
    )


def triangulate_ray_pairs(
    left_rays: WorldRayBundle,
    right_rays: WorldRayBundle,
    *,
    confidence=None,
    min_crossing_angle_degrees: float = 0.75,
    min_range_mm: float = 20.0,
    max_ray_gap_mm: float = 30.0,
    max_relative_ray_gap: float = 0.05,
) -> TriangulationResult:
    """Triangulate corresponding rays using the midpoint of closest approach."""

    left_origins = np.asarray(left_rays.origins_world_mm, dtype=np.float64)
    right_origins = np.asarray(right_rays.origins_world_mm, dtype=np.float64)
    left_directions = np.asarray(left_rays.directions_world, dtype=np.float64)
    right_directions = np.asarray(right_rays.directions_world, dtype=np.float64)
    left_valid = np.asarray(left_rays.valid, dtype=bool)
    right_valid = np.asarray(right_rays.valid, dtype=bool)
    if left_directions.shape != right_directions.shape or left_directions.shape[-1] != 3:
        raise ValueError("left and right ray directions must have matching shape (..., 3)")
    if left_origins.shape != left_directions.shape or right_origins.shape != right_directions.shape:
        raise ValueError("ray origins and directions must have identical shapes")
    leading_shape = left_directions.shape[:-1]
    if left_valid.shape != leading_shape or right_valid.shape != leading_shape:
        raise ValueError("ray validity masks must match direction leading dimensions")
    if min_crossing_angle_degrees < 0.0 or min_range_mm < 0.0:
        raise ValueError("angle and range thresholds must be non-negative")
    if max_ray_gap_mm < 0.0 or max_relative_ray_gap < 0.0:
        raise ValueError("ray-gap thresholds must be non-negative")

    if confidence is None:
        confidence_array = np.ones(leading_shape, dtype=np.float64)
    else:
        confidence_array = np.asarray(confidence, dtype=np.float64)
        if confidence_array.shape != leading_shape:
            raise ValueError("confidence must match ray leading dimensions")
        if not np.isfinite(confidence_array).all() or np.any(confidence_array < 0.0):
            raise ValueError("confidence must be finite and non-negative")

    flat_size = int(np.prod(leading_shape, dtype=int))
    origins0 = left_origins.reshape(flat_size, 3)
    origins1 = right_origins.reshape(flat_size, 3)
    directions0 = left_directions.reshape(flat_size, 3)
    directions1 = right_directions.reshape(flat_size, 3)
    input_valid = left_valid.reshape(flat_size) & right_valid.reshape(flat_size)

    points = np.full((flat_size, 3), np.nan, dtype=np.float64)
    ranges0 = np.full(flat_size, np.nan, dtype=np.float64)
    ranges1 = np.full(flat_size, np.nan, dtype=np.float64)
    gaps = np.full(flat_size, np.inf, dtype=np.float64)
    angles = np.zeros(flat_size, dtype=np.float64)
    valid = np.zeros(flat_size, dtype=bool)

    for point_idx in np.flatnonzero(input_valid):
        direction0 = directions0[point_idx]
        direction1 = directions1[point_idx]
        if not np.isfinite(direction0).all() or not np.isfinite(direction1).all():
            continue
        direction0 = direction0 / np.linalg.norm(direction0)
        direction1 = direction1 / np.linalg.norm(direction1)
        cross_norm = float(np.linalg.norm(np.cross(direction0, direction1)))
        dot_abs = abs(float(np.dot(direction0, direction1)))
        angle = math.degrees(math.atan2(cross_norm, dot_abs))
        angles[point_idx] = angle
        if angle < min_crossing_angle_degrees:
            continue

        design = np.column_stack((direction0, -direction1))
        offset = origins1[point_idx] - origins0[point_idx]
        ranges, _residuals, rank, _singular_values = np.linalg.lstsq(
            design,
            offset,
            rcond=None,
        )
        if rank < 2 or not np.isfinite(ranges).all():
            continue
        range0, range1 = map(float, ranges)
        ranges0[point_idx] = range0
        ranges1[point_idx] = range1
        if range0 < min_range_mm or range1 < min_range_mm:
            continue

        closest0 = origins0[point_idx] + range0 * direction0
        closest1 = origins1[point_idx] + range1 * direction1
        gap = float(np.linalg.norm(closest0 - closest1))
        mean_range = 0.5 * (range0 + range1)
        gaps[point_idx] = gap
        if gap > max(max_ray_gap_mm, max_relative_ray_gap * mean_range):
            continue
        points[point_idx] = 0.5 * (closest0 + closest1)
        valid[point_idx] = True

    output_confidence = confidence_array.reshape(flat_size).copy()
    output_confidence[~valid] = 0.0
    return TriangulationResult(
        points_world_mm=points.reshape(leading_shape + (3,)),
        valid=valid.reshape(leading_shape),
        confidence=output_confidence.reshape(leading_shape),
        left_range_mm=ranges0.reshape(leading_shape),
        right_range_mm=ranges1.reshape(leading_shape),
        ray_gap_mm=gaps.reshape(leading_shape),
        crossing_angle_degrees=angles.reshape(leading_shape),
    )


def _camera_map(
    cameras: Sequence[camera_lib.CameraModel] | Mapping[int, camera_lib.CameraModel],
) -> dict[int, camera_lib.CameraModel]:
    if isinstance(cameras, Mapping):
        result = dict(cameras)
    else:
        result = dict(enumerate(cameras))
    if len(result) != 2:
        raise ValueError("stereo hand geometry requires exactly two cameras")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in result):
        raise TypeError("camera indices must be integers")
    return result


def triangulate_detection_pair(
    left_detection: HandDetection2D,
    right_detection: HandDetection2D,
    cameras: Sequence[camera_lib.CameraModel] | Mapping[int, camera_lib.CameraModel],
    *,
    keypoint_score_threshold: float = 0.25,
    min_crossing_angle_degrees: float = 0.75,
    min_range_mm: float = 20.0,
    max_ray_gap_mm: float = 30.0,
    max_relative_ray_gap: float = 0.05,
) -> TriangulationResult:
    """Triangulate the same 21 landmark indices from a stereo detection pair."""

    camera_by_index = _camera_map(cameras)
    if left_detection.view_index == right_detection.view_index:
        raise ValueError("a stereo pair must contain detections from different views")
    try:
        left_camera = camera_by_index[left_detection.view_index]
        right_camera = camera_by_index[right_detection.view_index]
    except KeyError as exc:
        raise ValueError(f"detection references unknown camera index {exc.args[0]}") from exc

    left_rays = unproject_fisheye_pixels(left_camera, left_detection.keypoints_uv)
    right_rays = unproject_fisheye_pixels(right_camera, right_detection.keypoints_uv)
    return _triangulate_detection_rays(
        left_detection,
        right_detection,
        left_camera,
        right_camera,
        left_rays,
        right_rays,
        keypoint_score_threshold=keypoint_score_threshold,
        min_crossing_angle_degrees=min_crossing_angle_degrees,
        min_range_mm=min_range_mm,
        max_ray_gap_mm=max_ray_gap_mm,
        max_relative_ray_gap=max_relative_ray_gap,
    )


def _triangulate_detection_rays(
    left_detection: HandDetection2D,
    right_detection: HandDetection2D,
    left_camera: camera_lib.CameraModel,
    right_camera: camera_lib.CameraModel,
    left_rays: WorldRayBundle,
    right_rays: WorldRayBundle,
    *,
    keypoint_score_threshold: float,
    min_crossing_angle_degrees: float = 0.75,
    min_range_mm: float = 20.0,
    max_ray_gap_mm: float = 30.0,
    max_relative_ray_gap: float = 0.05,
) -> TriangulationResult:
    """Triangulate precomputed detection rays without repeating inverse distortion."""

    joint_confidence = np.sqrt(left_detection.keypoint_scores * right_detection.keypoint_scores)
    score_valid = (left_detection.keypoint_scores >= keypoint_score_threshold) & (
        right_detection.keypoint_scores >= keypoint_score_threshold
    )
    left_rays = WorldRayBundle(
        left_rays.origins_world_mm,
        left_rays.directions_world,
        left_rays.valid & score_valid,
    )
    right_rays = WorldRayBundle(
        right_rays.origins_world_mm,
        right_rays.directions_world,
        right_rays.valid & score_valid,
    )
    triangulation = triangulate_ray_pairs(
        left_rays,
        right_rays,
        confidence=joint_confidence,
        min_crossing_angle_degrees=min_crossing_angle_degrees,
        min_range_mm=min_range_mm,
        max_ray_gap_mm=max_ray_gap_mm,
        max_relative_ray_gap=max_relative_ray_gap,
    )

    # UmeTrack's source-image warp rejects points behind a source camera.  A
    # mathematically valid fisheye ray intersection there is not a usable crop.
    valid = triangulation.valid.copy()
    if valid.any():
        points = triangulation.points_world_mm
        left_depth = left_camera.world_to_eye(points)[..., 2]
        right_depth = right_camera.world_to_eye(points)[..., 2]
        valid &= np.isfinite(left_depth) & np.isfinite(right_depth)
        valid &= (left_depth > 0.0) & (right_depth > 0.0)
    if np.array_equal(valid, triangulation.valid):
        return triangulation

    points = triangulation.points_world_mm.copy()
    confidence = triangulation.confidence.copy()
    points[~valid] = np.nan
    confidence[~valid] = 0.0
    return TriangulationResult(
        points_world_mm=points,
        valid=valid,
        confidence=confidence,
        left_range_mm=triangulation.left_range_mm,
        right_range_mm=triangulation.right_range_mm,
        ray_gap_mm=triangulation.ray_gap_mm,
        crossing_angle_degrees=triangulation.crossing_angle_degrees,
    )


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    midpoint = 0.5 * float(ordered_weights.sum())
    index = int(np.searchsorted(np.cumsum(ordered_weights), midpoint, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


def _fused_p_left(*detections: HandDetection2D) -> float:
    epsilon = 1e-5
    logits = []
    weights = []
    for detection in detections:
        probability = float(np.clip(detection.p_left, epsilon, 1.0 - epsilon))
        logits.append(math.log(probability / (1.0 - probability)))
        weights.append(max(detection.score, 0.05))
    fused_logit = float(np.average(logits, weights=weights))
    return 1.0 / (1.0 + math.exp(-fused_logit))


def _association_candidate(
    left_detection: HandDetection2D,
    right_detection: HandDetection2D,
    cameras: Mapping[int, camera_lib.CameraModel],
    left_rays: WorldRayBundle,
    right_rays: WorldRayBundle,
    *,
    keypoint_score_threshold: float,
    min_shared_keypoints: int,
    max_median_epipolar_error_px: float,
    handedness_weight: float,
) -> _AssociationCandidate | None:
    left_camera = cameras[left_detection.view_index]
    right_camera = cameras[right_detection.view_index]
    shared = (
        left_rays.valid
        & right_rays.valid
        & (left_detection.keypoint_scores >= keypoint_score_threshold)
        & (right_detection.keypoint_scores >= keypoint_score_threshold)
    )
    if np.count_nonzero(shared) < min_shared_keypoints:
        return None

    direction0 = left_rays.directions_world[shared]
    direction1 = right_rays.directions_world[shared]
    baseline = (
        np.asarray(right_camera.camera_to_world_xf, dtype=np.float64)[:3, 3]
        - np.asarray(left_camera.camera_to_world_xf, dtype=np.float64)[:3, 3]
    )
    normals = np.cross(np.broadcast_to(baseline, direction0.shape), direction0)
    normal_lengths = np.linalg.norm(normals, axis=1)
    informative = normal_lengths > 1e-9
    if np.count_nonzero(informative) < min_shared_keypoints:
        return None
    normals = normals[informative] / normal_lengths[informative, None]
    plane_sines = np.abs(np.einsum("ij,ij->i", normals, direction1[informative]))
    angular_errors = np.arcsin(np.clip(plane_sines, 0.0, 1.0))
    focal_px = float(
        np.mean(
            [
                *np.asarray(left_camera.f, dtype=np.float64),
                *np.asarray(right_camera.f, dtype=np.float64),
            ]
        )
    )
    epipolar_errors_px = angular_errors * focal_px
    confidence = np.sqrt(
        left_detection.keypoint_scores[shared][informative]
        * right_detection.keypoint_scores[shared][informative]
    )
    median_epipolar = _weighted_median(epipolar_errors_px, confidence)
    if median_epipolar > max_median_epipolar_error_px:
        return None

    triangulation = _triangulate_detection_rays(
        left_detection,
        right_detection,
        left_camera,
        right_camera,
        left_rays,
        right_rays,
        keypoint_score_threshold=keypoint_score_threshold,
    )
    if triangulation.valid_count < min_shared_keypoints:
        return None
    median_gap = _weighted_median(
        triangulation.ray_gap_mm[triangulation.valid],
        triangulation.confidence[triangulation.valid],
    )
    handedness_disagreement = abs(left_detection.p_left - right_detection.p_left)
    cost = (
        median_epipolar / max(max_median_epipolar_error_px, 1e-6)
        + median_gap / 30.0
        + handedness_weight * handedness_disagreement
    )
    diagnostics = StereoMatchDiagnostics(
        shared_keypoints=int(np.count_nonzero(shared)),
        triangulated_keypoints=triangulation.valid_count,
        median_epipolar_error_px=median_epipolar,
        median_ray_gap_mm=median_gap,
        handedness_disagreement=handedness_disagreement,
        association_cost=cost,
    )
    return _AssociationCandidate(cost, diagnostics, triangulation)


def _mono_observation(detection: HandDetection2D, *, is_left_group: bool) -> _UnassignedObservation:
    diagnostics = StereoMatchDiagnostics(
        shared_keypoints=0,
        triangulated_keypoints=0,
        median_epipolar_error_px=None,
        median_ray_gap_mm=None,
        handedness_disagreement=0.0,
        association_cost=0.0,
    )
    return _UnassignedObservation(
        detection if is_left_group else None,
        None if is_left_group else detection,
        detection.p_left,
        None,
        diagnostics,
        detection.score,
    )


def _assign_hand_indices(observations: list[_UnassignedObservation]) -> list[StereoHandMatch]:
    if not observations:
        return []
    epsilon = 1e-6
    if len(observations) == 1:
        observation = observations[0]
        hand_idx = LEFT_HAND_INDEX if observation.p_left >= 0.5 else RIGHT_HAND_INDEX
        return [
            StereoHandMatch(
                hand_idx,
                observation.left,
                observation.right,
                observation.p_left,
                observation.triangulation,
                observation.diagnostics,
            )
        ]

    # At most one anatomical left and one anatomical right hand can be present.
    # Jointly choose two observations and their side assignment so list ordering
    # cannot change the result in a real two-hand scene.
    best: tuple[float, int, int] | None = None
    for left_index, left_observation in enumerate(observations):
        for right_index, right_observation in enumerate(observations):
            if left_index == right_index:
                continue
            score = (
                math.log(max(left_observation.p_left, epsilon))
                + math.log(max(1.0 - right_observation.p_left, epsilon))
                + math.log(max(left_observation.quality, epsilon))
                + math.log(max(right_observation.quality, epsilon))
            )
            candidate = (score, -left_index, -right_index)
            if best is None or candidate > best:
                best = candidate
                best_indices = (left_index, right_index)
    assert best is not None
    left_observation = observations[best_indices[0]]
    right_observation = observations[best_indices[1]]
    return [
        StereoHandMatch(
            LEFT_HAND_INDEX,
            left_observation.left,
            left_observation.right,
            left_observation.p_left,
            left_observation.triangulation,
            left_observation.diagnostics,
        ),
        StereoHandMatch(
            RIGHT_HAND_INDEX,
            right_observation.left,
            right_observation.right,
            right_observation.p_left,
            right_observation.triangulation,
            right_observation.diagnostics,
        ),
    ]


def associate_stereo_detections(
    left_detections: Sequence[HandDetection2D],
    right_detections: Sequence[HandDetection2D],
    cameras: Sequence[camera_lib.CameraModel] | Mapping[int, camera_lib.CameraModel],
    *,
    keypoint_score_threshold: float = 0.25,
    min_shared_keypoints: int = 3,
    max_median_epipolar_error_px: float = 25.0,
    max_association_cost: float = 3.0,
    handedness_weight: float = 1.5,
) -> list[StereoHandMatch]:
    """Associate unordered per-view detections and assign UmeTrack hand indices.

    Geometry is solved in raw fisheye-ray space; no rectification is required.
    Unmatched candidates are retained as mono observations so the caller can
    still bootstrap a single-view UmeTrack crop.
    """

    camera_by_index = _camera_map(cameras)
    left_detections = list(left_detections)
    right_detections = list(right_detections)
    if not 0.0 <= keypoint_score_threshold <= 1.0:
        raise ValueError("keypoint_score_threshold must be in [0, 1]")
    if isinstance(min_shared_keypoints, bool) or not 1 <= min_shared_keypoints <= 21:
        raise ValueError("min_shared_keypoints must be an integer in [1, 21]")
    if max_median_epipolar_error_px <= 0.0 or max_association_cost < 0.0:
        raise ValueError("association error thresholds must be positive")

    for group_name, detections in (
        ("left", left_detections),
        ("right", right_detections),
    ):
        for detection in detections:
            if detection.view_index not in camera_by_index:
                raise ValueError(
                    f"{group_name} detection references unknown view {detection.view_index}"
                )
    if left_detections and len({item.view_index for item in left_detections}) != 1:
        raise ValueError("all left_detections must come from one view")
    if right_detections and len({item.view_index for item in right_detections}) != 1:
        raise ValueError("all right_detections must come from one view")
    if (
        left_detections
        and right_detections
        and left_detections[0].view_index == right_detections[0].view_index
    ):
        raise ValueError("left and right detection groups must use different views")

    candidates: dict[tuple[int, int], _AssociationCandidate] = {}
    cost_matrix = np.full(
        (len(left_detections), len(right_detections)),
        1e6,
        dtype=np.float64,
    )
    left_ray_bundles = [
        unproject_fisheye_pixels(camera_by_index[item.view_index], item.keypoints_uv)
        for item in left_detections
    ]
    right_ray_bundles = [
        unproject_fisheye_pixels(camera_by_index[item.view_index], item.keypoints_uv)
        for item in right_detections
    ]
    for left_index, left_detection in enumerate(left_detections):
        for right_index, right_detection in enumerate(right_detections):
            candidate = _association_candidate(
                left_detection,
                right_detection,
                camera_by_index,
                left_ray_bundles[left_index],
                right_ray_bundles[right_index],
                keypoint_score_threshold=keypoint_score_threshold,
                min_shared_keypoints=min_shared_keypoints,
                max_median_epipolar_error_px=max_median_epipolar_error_px,
                handedness_weight=handedness_weight,
            )
            if candidate is None:
                continue
            candidates[left_index, right_index] = candidate
            # The tiny stable index term makes exact ties deterministic.
            cost_matrix[left_index, right_index] = candidate.cost + 1e-10 * (
                left_index * max(1, len(right_detections)) + right_index
            )

    paired_left: set[int] = set()
    paired_right: set[int] = set()
    observations: list[_UnassignedObservation] = []
    if cost_matrix.size:
        row_indices, column_indices = linear_sum_assignment(cost_matrix)
        for left_index, right_index in zip(row_indices.tolist(), column_indices.tolist()):
            candidate = candidates.get((left_index, right_index))
            if candidate is None or candidate.cost > max_association_cost:
                continue
            left_detection = left_detections[left_index]
            right_detection = right_detections[right_index]
            p_left = _fused_p_left(left_detection, right_detection)
            quality = (
                0.5 * (left_detection.score + right_detection.score)
                + 0.25
                + candidate.triangulation.valid_count / 84.0
            )
            observations.append(
                _UnassignedObservation(
                    left_detection,
                    right_detection,
                    p_left,
                    candidate.triangulation,
                    candidate.diagnostics,
                    quality,
                )
            )
            paired_left.add(left_index)
            paired_right.add(right_index)

    observations.extend(
        _mono_observation(detection, is_left_group=True)
        for index, detection in enumerate(left_detections)
        if index not in paired_left
    )
    observations.extend(
        _mono_observation(detection, is_left_group=False)
        for index, detection in enumerate(right_detections)
        if index not in paired_right
    )
    return _assign_hand_indices(observations)


def _validate_crop_size(input_size) -> tuple[int, int]:
    try:
        values = tuple(input_size)
    except TypeError as exc:
        raise ValueError("input_size must contain width and height") from exc
    if len(values) != 2:
        raise ValueError("input_size must contain width and height")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in values):
        raise ValueError("input_size values must be integers")
    size = (int(values[0]), int(values[1]))
    if min(size) <= 0:
        raise ValueError("input_size values must be positive")
    return size


def _mono_crop_points(
    detection: HandDetection2D,
    source_camera: camera_lib.CameraModel,
    *,
    keypoint_score_threshold: float,
    virtual_range_mm: float,
) -> np.ndarray:
    x1, y1, x2, y2 = detection.bbox_xyxy
    x1 = float(np.clip(x1, 0.0, source_camera.width - 1.0))
    x2 = float(np.clip(x2, 0.0, source_camera.width - 1.0))
    y1 = float(np.clip(y1, 0.0, source_camera.height - 1.0))
    y2 = float(np.clip(y2, 0.0, source_camera.height - 1.0))
    if x2 <= x1 or y2 <= y1:
        raise StereoHandGeometryError("the mono detection bbox is outside the source image")
    bbox_points = np.asarray(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
            [(x1 + x2) / 2.0, y1],
            [x2, (y1 + y2) / 2.0],
            [(x1 + x2) / 2.0, y2],
            [x1, (y1 + y2) / 2.0],
        ],
        dtype=np.float64,
    )
    keypoint_mask = (detection.keypoint_scores >= keypoint_score_threshold) & np.isfinite(
        detection.keypoints_uv
    ).all(axis=1)
    pixels = np.concatenate((bbox_points, detection.keypoints_uv[keypoint_mask]), axis=0)
    rays = unproject_fisheye_pixels(source_camera, pixels)
    center_pixel = np.asarray([[(x1 + x2) / 2.0, (y1 + y2) / 2.0]])
    center_ray = unproject_fisheye_pixels(source_camera, center_pixel)
    if not center_ray.valid[0]:
        raise StereoHandGeometryError("the mono detection center cannot be unprojected")
    normal = center_ray.directions_world[0]
    directions = rays.directions_world
    denominators = directions @ normal
    valid = rays.valid & np.isfinite(denominators) & (denominators > 0.1)

    rotation = np.asarray(source_camera.camera_to_world_xf, dtype=np.float64)[:3, :3]
    directions_eye = directions @ rotation
    valid &= np.isfinite(directions_eye).all(axis=1) & (directions_eye[:, 2] > 0.0)
    if np.count_nonzero(valid) < 4:
        raise StereoHandGeometryError("fewer than four mono crop rays are usable")

    distances = virtual_range_mm / denominators[valid]
    return rays.origins_world_mm[valid] + distances[:, None] * directions[valid]


def build_crop_cameras(
    matches: Sequence[StereoHandMatch],
    cameras: Sequence[camera_lib.CameraModel] | Mapping[int, camera_lib.CameraModel],
    *,
    input_size: tuple[int, int] = (96, 96),
    focal_multiplier: float = 0.9,
    keypoint_score_threshold: float = 0.25,
    min_triangulated_points: int = 5,
    virtual_range_mm: float = 500.0,
) -> dict[int, dict[int, camera_lib.PinholePlaneCameraModel]]:
    """Build per-hand, per-view UmeTrack crop cameras from associated detections.

    Reliable stereo points are preferred.  When stereo is unavailable or too
    weak, the 2D bbox and landmarks are lifted onto a virtual tangent plane in
    that detection's own view.  This makes the fallback independent of metric
    hand depth and intentionally does not fabricate a crop for an unseen view.
    """

    camera_by_index = _camera_map(cameras)
    crop_size = _validate_crop_size(input_size)
    if not 0.0 < focal_multiplier <= 1.0:
        raise ValueError("focal_multiplier must be in (0, 1]")
    if not 0.0 <= keypoint_score_threshold <= 1.0:
        raise ValueError("keypoint_score_threshold must be in [0, 1]")
    if (
        isinstance(min_triangulated_points, bool)
        or not 2 <= min_triangulated_points <= NUM_LANDMARKS_PER_HAND
    ):
        raise ValueError("min_triangulated_points must be an integer in [2, 21]")
    if virtual_range_mm <= 0.0:
        raise ValueError("virtual_range_mm must be positive")

    output: dict[int, dict[int, camera_lib.PinholePlaneCameraModel]] = {}
    used_hands: set[int] = set()
    for match in matches:
        if match.hand_idx not in (LEFT_HAND_INDEX, RIGHT_HAND_INDEX):
            raise ValueError(f"invalid UmeTrack hand index {match.hand_idx}")
        if match.hand_idx in used_hands:
            raise ValueError(f"duplicate match for hand index {match.hand_idx}")
        used_hands.add(match.hand_idx)

        stereo_points = None
        if match.triangulation is not None:
            stereo_valid = (
                match.triangulation.valid
                & (match.triangulation.confidence >= keypoint_score_threshold)
                & np.isfinite(match.triangulation.points_world_mm).all(axis=1)
            )
            if np.count_nonzero(stereo_valid) >= min_triangulated_points:
                stereo_points = match.triangulation.points_world_mm[stereo_valid]

        per_camera: dict[int, camera_lib.PinholePlaneCameraModel] = {}
        for detection in match.candidates:
            source_camera = camera_by_index.get(detection.view_index)
            if source_camera is None:
                raise ValueError(f"detection references unknown camera {detection.view_index}")

            crop_points = stereo_points
            if crop_points is not None:
                points_eye = source_camera.world_to_eye(crop_points)
                visible = np.isfinite(points_eye).all(axis=1) & (points_eye[:, 2] > 0.0)
                if np.count_nonzero(visible) >= min_triangulated_points:
                    crop_points = crop_points[visible]
                else:
                    crop_points = None
            if crop_points is None:
                try:
                    crop_points = _mono_crop_points(
                        detection,
                        source_camera,
                        keypoint_score_threshold=keypoint_score_threshold,
                        virtual_range_mm=virtual_range_mm,
                    )
                except (StereoHandGeometryError, ValueError):
                    continue

            try:
                crop_camera = gen_crop_parameters_from_points(
                    source_camera,
                    crop_points,
                    crop_size,
                    mirror_img_x=(match.hand_idx == RIGHT_HAND_INDEX),
                    focal_multiplier=focal_multiplier,
                )
            except (ValueError, np.linalg.LinAlgError):
                # A bad candidate must not prevent another hand/view in the same
                # frame from producing a usable crop.
                continue
            if not (
                np.isfinite(crop_camera.f).all()
                and np.isfinite(crop_camera.c).all()
                and np.isfinite(crop_camera.camera_to_world_xf).all()
            ):
                continue
            per_camera[detection.view_index] = crop_camera
        if per_camera:
            output[match.hand_idx] = per_camera
    return output


def detections_to_crop_cameras(
    matches: Sequence[StereoHandMatch],
    cameras: Sequence[camera_lib.CameraModel] | Mapping[int, camera_lib.CameraModel],
    **options,
) -> dict[int, dict[int, camera_lib.PinholePlaneCameraModel]]:
    """Compatibility wrapper around :func:`build_crop_cameras`."""

    return build_crop_cameras(matches, cameras, **options)


__all__ = [
    "HandDetection2D",
    "StereoHandGeometryError",
    "StereoHandMatch",
    "StereoMatchDiagnostics",
    "TriangulationResult",
    "UndistortionResult",
    "WorldRayBundle",
    "associate_stereo_detections",
    "build_crop_cameras",
    "detections_to_crop_cameras",
    "triangulate_detection_pair",
    "triangulate_ray_pairs",
    "undistort_fisheye_pixels",
    "unproject_fisheye_pixels",
]
