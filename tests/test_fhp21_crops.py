import json
from pathlib import Path

import numpy as np
import pytest

from lib import fhp21_crops
from lib.common import camera


def _write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, allow_nan=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _trace_record(event, payload=None, blobs=None):
    return {
        "event": event,
        "payload": {} if payload is None else payload,
        "blobs": [] if blobs is None else blobs,
    }


def _pose(
    *,
    timestamp_ns=1_234_567,
    side="left",
    points=None,
    confidence=0.5,
    status="PRODUCED",
):
    if points is None:
        points = [
            [0.010 + (index % 5) * 0.004, -0.020 + (index // 5) * 0.008, 0.5] for index in range(21)
        ]
    probabilities = {
        "left": 1.0 if side == "left" else 0.0,
        "right": 1.0 if side == "right" else 0.0,
        "unknown": 1.0 if side == "unknown" else 0.0,
    }
    if side == "unknown":
        probabilities["left"] = probabilities["right"] = 0.0
    return {
        "output_status": status,
        "timestamp_ns": timestamp_ns,
        "handedness_probabilities": probabilities,
        "landmarks_xyz_m": points,
        "confidence_probability": [confidence] * 21,
        "support_view_ids": [["left", "right"] for _ in range(21)],
        "reprojection_residuals_px": [{"left": 0.1, "right": 0.1}] * 21,
    }


def _make_run(tmp_path: Path, r1, poses):
    run = tmp_path / "run"
    artifact = run / "blobs" / "sha256" / "ab" / "ab-output.jsonl"
    _write_jsonl(artifact, poses)
    _write_jsonl(
        run / "trace.jsonl",
        [
            _trace_record(
                "rectification_geometry_built",
                {"rectification": {"R1": r1}},
            ),
            _trace_record(
                "fhp21_pose_exported",
                blobs=[
                    {
                        "role": "worker_fhp21_output",
                        "media_type": "application/x-ndjson",
                        "relative_path": "blobs/sha256/ab/ab-output.jsonl",
                    }
                ],
            ),
        ],
    )
    (run / "run_summary.json").write_text('{"status":"COMPLETED"}\n', encoding="utf-8")
    return run, artifact


def test_content_artifact_is_grouped_transformed_ranked_and_cropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r1 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    low_points = [[1.0, 2.0, 3.0] for _ in range(21)]
    high_points = [[4.0, 5.0, 6.0] for _ in range(21)]
    malformed = [[1.0, 2.0, 3.0] for _ in range(20)]
    run, artifact = _make_run(
        tmp_path,
        r1,
        [
            _pose(points=low_points, confidence=0.2),
            _pose(points=high_points, confidence=0.9),
            _pose(side="right", points=low_points, confidence=0.7),
            _pose(side="unknown", points=high_points, confidence=1.0),
            _pose(side="left", points=malformed, confidence=1.0),
            _pose(side="left", points=high_points, status="NOT_PRODUCED"),
        ],
    )

    assert fhp21_crops.resolve_fhp21_jsonl(run) == artifact.resolve()
    np.testing.assert_allclose(fhp21_crops.load_rectification_r1(run), r1)

    calls = []

    def fake_crop(source_camera, points, image_size, mirror_img_x, focal_multiplier):
        calls.append((source_camera, points.copy(), image_size, mirror_img_x, focal_multiplier))
        return (source_camera, mirror_img_x)

    monkeypatch.setattr(fhp21_crops, "gen_crop_parameters_from_points", fake_crop)
    source_cameras = [object(), object()]
    result = fhp21_crops.build_fhp21_crop_cameras(run, source_cameras)

    assert set(result) == {1234}
    assert set(result[1234]) == {0, 1}
    assert set(result[1234][0]) == {0, 1}
    assert set(result[1234][1]) == {0, 1}
    assert len(calls) == 4
    left_calls = [call for call in calls if call[3] is False]
    right_calls = [call for call in calls if call[3] is True]
    assert len(left_calls) == len(right_calls) == 2
    # X_left = R1.T @ X_rect; in row-vector form [4,5,6] @ R1.
    np.testing.assert_allclose(left_calls[0][1], [[5000.0, -4000.0, 6000.0]] * 21)
    np.testing.assert_allclose(right_calls[0][1], [[2000.0, -1000.0, 3000.0]] * 21)
    assert all(call[2] == (96, 96) and call[4] == pytest.approx(0.95) for call in calls)

    provider = fhp21_crops.FHP21CropProvider(result)
    assert provider.timestamps_us == (1234,)
    assert provider.cameras_at(1234) is result[1234]
    assert provider.cameras_at(4000) is result[1234]
    assert provider.cameras_at(4000, max_timestamp_delta_us=0) == {}
    assert provider.cameras_at(9999) == {}


def test_explicit_fhp21_jsonl_overrides_trace_artifact(tmp_path: Path) -> None:
    run, _artifact = _make_run(tmp_path, np.eye(3).tolist(), [_pose(side="left")])
    explicit = run / "explicit.jsonl"
    _write_jsonl(explicit, [_pose(timestamp_ns=9_876_543, side="right")])

    landmarks = fhp21_crops.load_fhp21_landmarks_by_timestamp(run / "trace.jsonl", "explicit.jsonl")

    assert set(landmarks) == {9876}
    assert set(landmarks[9876]) == {1}


def test_real_crop_cameras_are_96_square_and_right_hand_is_mirrored(tmp_path: Path) -> None:
    points = [
        [-0.03 + (index % 5) * 0.015, -0.03 + (index // 5) * 0.015, 0.5] for index in range(21)
    ]
    run, _artifact = _make_run(
        tmp_path,
        np.eye(3).tolist(),
        [
            _pose(timestamp_ns=2_000_000, side="left", points=points),
            _pose(timestamp_ns=2_000_000, side="right", points=points),
        ],
    )
    left_source = camera.PinholePlaneCameraModel(1600, 1300, (500.0, 500.0), (800.0, 650.0), [])
    right_to_world = np.eye(4)
    right_to_world[0, 3] = 120.0
    right_source = camera.PinholePlaneCameraModel(
        1600,
        1300,
        (500.0, 500.0),
        (800.0, 650.0),
        [],
        camera_to_world_xf=right_to_world,
    )

    result = fhp21_crops.build_fhp21_crop_cameras(run, [left_source, right_source])

    for per_camera in result[2000].values():
        assert set(per_camera) == {0, 1}
        assert all(crop.width == crop.height == 96 for crop in per_camera.values())
    world_points_mm = np.asarray(points) * 1000.0
    for camera_idx in (0, 1):
        left_crop = result[2000][0][camera_idx]
        right_crop = result[2000][1][camera_idx]
        left_window = left_crop.eye_to_window(left_crop.world_to_eye(world_points_mm))
        right_window = right_crop.eye_to_window(right_crop.world_to_eye(world_points_mm))
        np.testing.assert_allclose(
            left_window[:, 0] + right_window[:, 0],
            np.full(21, 95.0),
            atol=1e-9,
        )
        np.testing.assert_allclose(left_window[:, 1], right_window[:, 1], atol=1e-9)


def test_missing_or_conflicting_r1_is_rejected(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_jsonl(run / "trace.jsonl", [_trace_record("unrelated")])
    with pytest.raises(fhp21_crops.FHP21CropError, match="R1"):
        fhp21_crops.load_rectification_r1(run)

    _write_jsonl(
        run / "trace.jsonl",
        [
            _trace_record(
                "rectification_geometry_built",
                {"rectification": {"R1": np.eye(3).tolist()}},
            ),
            _trace_record(
                "rectification_geometry_built",
                {"rectification": {"R1": (np.eye(3) * 2).tolist()}},
            ),
        ],
    )
    with pytest.raises(fhp21_crops.FHP21CropError, match="conflicting"):
        fhp21_crops.load_rectification_r1(run)


def test_exactly_two_source_cameras_are_required(tmp_path: Path) -> None:
    run, _artifact = _make_run(tmp_path, np.eye(3).tolist(), [])
    with pytest.raises(ValueError, match="exactly two"):
        fhp21_crops.build_fhp21_crop_cameras(run, [object()])
