from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from lib.common import camera
from lib.stereo_hand_geometry import (
    HandDetection2D,
    WorldRayBundle,
    associate_stereo_detections,
    build_crop_cameras,
    triangulate_detection_pair,
    triangulate_ray_pairs,
    undistort_fisheye_pixels,
    unproject_fisheye_pixels,
)


def _camera_pair() -> tuple[camera.Fisheye62CameraModel, camera.Fisheye62CameraModel]:
    coefficients = (0.07005445, -0.00464869, -0.00624216, 0.00256857, 0.0, 0.0, 0.0, 0.0)
    left = camera.Fisheye62CameraModel(
        1600,
        1300,
        (506.61, 506.41),
        (811.21, 623.47),
        coefficients,
    )
    reference_to_right = np.eye(4, dtype=np.float64)
    reference_to_right[:3, :3] = np.asarray(
        [
            [0.99999412, 0.00222554, -0.00261015],
            [-0.00222226, 0.99999674, 0.00125856],
            [0.00261294, -0.00125276, 0.99999580],
        ]
    )
    reference_to_right[:3, 3] = (-119.889, -1.133, -0.256)
    right_to_world = np.linalg.inv(reference_to_right)
    right = camera.Fisheye62CameraModel(
        1600,
        1300,
        (502.82, 502.72),
        (790.14, 647.62),
        (0.07228314, -0.01343291, 0.00250812, -0.00044646, 0.0, 0.0, 0.0, 0.0),
        camera_to_world_xf=right_to_world,
    )
    return left, right


def _hand_points(center_x: float, *, depth_mm: float = 550.0) -> np.ndarray:
    points = [[center_x, 42.0, depth_mm]]
    finger_x = (-38.0, -20.0, 0.0, 20.0, 38.0)
    for finger_index, x_offset in enumerate(finger_x):
        for segment in range(4):
            points.append(
                [
                    center_x + x_offset + (3.0 * segment if finger_index == 0 else 0.0),
                    22.0 - 18.0 * segment,
                    depth_mm + 2.0 * finger_index - 1.5 * segment,
                ]
            )
    return np.asarray(points, dtype=np.float64)


def _detection(
    source_camera: camera.CameraModel,
    points_world_mm: np.ndarray,
    *,
    view_index: int,
    p_left: float,
    rng: np.random.Generator | None = None,
    noise_px: float = 0.0,
) -> HandDetection2D:
    keypoints = source_camera.eye_to_window(source_camera.world_to_eye(points_world_mm))
    if rng is not None and noise_px:
        keypoints = keypoints + rng.normal(0.0, noise_px, keypoints.shape)
    minimum = keypoints.min(axis=0) - 10.0
    maximum = keypoints.max(axis=0) + 10.0
    return HandDetection2D(
        view_index=view_index,
        keypoints_uv=keypoints,
        keypoint_scores=np.full(21, 0.95),
        bbox_xyxy=np.concatenate((minimum, maximum)),
        score=0.92,
        p_left=p_left,
    )


def test_fisheye_center_and_edge_round_trip_to_world_rays() -> None:
    source_camera, _ = _camera_pair()
    directions_eye = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [0.90, 0.70, 0.25],
            [-0.82, 0.35, 0.31],
        ],
        dtype=np.float64,
    )
    directions_eye /= np.linalg.norm(directions_eye, axis=1, keepdims=True)
    pixels = source_camera.eye_to_window(directions_eye)

    undistorted = undistort_fisheye_pixels(source_camera, pixels)
    rays = unproject_fisheye_pixels(source_camera, pixels)

    assert undistorted.valid.tolist() == [True, True, True]
    assert rays.valid.tolist() == [True, True, True]
    np.testing.assert_allclose(rays.directions_world, directions_eye, atol=2e-9)
    np.testing.assert_allclose(
        source_camera.eye_to_window(source_camera.unproject(undistorted.points)),
        pixels,
        atol=1e-7,
    )


def test_noisy_stereo_landmarks_triangulate_in_world_millimetres() -> None:
    cameras = _camera_pair()
    truth = _hand_points(-35.0)
    rng = np.random.default_rng(20260818)
    left = _detection(cameras[0], truth, view_index=0, p_left=0.95, rng=rng, noise_px=0.35)
    right = _detection(cameras[1], truth, view_index=1, p_left=0.93, rng=rng, noise_px=0.35)

    result = triangulate_detection_pair(left, right, cameras)

    assert result.valid_count == 21
    errors_mm = np.linalg.norm(result.points_world_mm - truth, axis=1)
    assert np.median(errors_mm) < 4.0
    assert np.quantile(errors_mm, 0.9) < 9.0
    assert np.all(result.left_range_mm[result.valid] > 400.0)
    assert np.all(result.crossing_angle_degrees[result.valid] > 5.0)


def test_parallel_and_negative_range_ray_pairs_are_rejected() -> None:
    left = WorldRayBundle(
        origins_world_mm=np.asarray([[0.0, 0.0, 0.0]]),
        directions_world=np.asarray([[0.0, 0.0, 1.0]]),
        valid=np.asarray([True]),
    )
    parallel_right = WorldRayBundle(
        origins_world_mm=np.asarray([[120.0, 0.0, 0.0]]),
        directions_world=np.asarray([[0.0, 0.0, 1.0]]),
        valid=np.asarray([True]),
    )
    parallel = triangulate_ray_pairs(left, parallel_right)
    assert not parallel.valid[0]
    assert parallel.crossing_angle_degrees[0] == pytest.approx(0.0)

    behind_point = np.asarray([0.0, 0.0, -500.0])
    direction_from_right = behind_point - parallel_right.origins_world_mm[0]
    direction_from_right /= np.linalg.norm(direction_from_right)
    negative_right = WorldRayBundle(
        origins_world_mm=parallel_right.origins_world_mm,
        directions_world=direction_from_right[None],
        valid=np.asarray([True]),
    )
    negative = triangulate_ray_pairs(left, negative_right)
    assert not negative.valid[0]
    assert negative.left_range_mm[0] < 0.0


def test_two_hands_are_associated_despite_right_view_candidate_reordering() -> None:
    cameras = _camera_pair()
    anatomical_left = _hand_points(-90.0, depth_mm=530.0)
    anatomical_right = _hand_points(95.0, depth_mm=610.0)
    left_camera_left_hand = _detection(cameras[0], anatomical_left, view_index=0, p_left=0.96)
    left_camera_right_hand = _detection(cameras[0], anatomical_right, view_index=0, p_left=0.04)
    right_camera_left_hand = _detection(cameras[1], anatomical_left, view_index=1, p_left=0.94)
    right_camera_right_hand = _detection(cameras[1], anatomical_right, view_index=1, p_left=0.06)

    matches = associate_stereo_detections(
        [left_camera_left_hand, left_camera_right_hand],
        [right_camera_right_hand, right_camera_left_hand],
        cameras,
    )

    assert [match.hand_idx for match in matches] == [0, 1]
    assert matches[0].left_detection is left_camera_left_hand
    assert matches[0].right_detection is right_camera_left_hand
    assert matches[1].left_detection is left_camera_right_hand
    assert matches[1].right_detection is right_camera_right_hand
    assert all(match.source == "stereo" for match in matches)
    assert all(match.diagnostics.triangulated_keypoints == 21 for match in matches)


def test_single_view_detection_builds_only_its_own_crop() -> None:
    cameras = _camera_pair()
    detection = _detection(cameras[0], _hand_points(-40.0), view_index=0, p_left=0.9)

    matches = associate_stereo_detections([detection], [], cameras)
    crops = build_crop_cameras(matches, cameras)

    assert len(matches) == 1
    assert matches[0].source == "mono"
    assert set(crops) == {0}
    assert set(crops[0]) == {0}
    assert crops[0][0].width == crops[0][0].height == 96


def test_right_hand_crop_is_horizontal_mirror_of_left_hypothesis() -> None:
    cameras = _camera_pair()
    points = _hand_points(45.0)
    left_detection = _detection(cameras[0], points, view_index=0, p_left=0.03)
    right_detection = _detection(cameras[1], points, view_index=1, p_left=0.02)
    right_match = associate_stereo_detections(
        [left_detection],
        [right_detection],
        cameras,
    )[0]
    assert right_match.hand_idx == 1
    left_hypothesis = replace(right_match, hand_idx=0)

    left_crops = build_crop_cameras([left_hypothesis], cameras)
    right_crops = build_crop_cameras([right_match], cameras)

    assert set(left_crops[0]) == set(right_crops[1]) == {0, 1}
    for camera_index in (0, 1):
        left_crop = left_crops[0][camera_index]
        right_crop = right_crops[1][camera_index]
        left_window = left_crop.eye_to_window(left_crop.world_to_eye(points))
        right_window = right_crop.eye_to_window(right_crop.world_to_eye(points))
        np.testing.assert_allclose(left_window[:, 0] + right_window[:, 0], 95.0, atol=1e-8)
        np.testing.assert_allclose(left_window[:, 1], right_window[:, 1], atol=1e-8)
        assert np.all((left_window >= 0.0) & (left_window <= 95.0))
        assert np.all((right_window >= 0.0) & (right_window <= 95.0))
