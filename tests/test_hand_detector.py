from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import lib.hand_detector as hand_detector_module
from lib.hand_detector import (
    HandDetector,
    HandDetectorError,
    MediaPipeHandDetector,
    detections_from_mediapipe_result,
)


def _landmarks(*, nonfinite_index: int | None = None) -> list[SimpleNamespace]:
    points = [SimpleNamespace(x=0.10 + index * 0.01, y=0.20 + index * 0.02) for index in range(21)]
    if nonfinite_index is not None:
        points[nonfinite_index] = SimpleNamespace(x=np.nan, y=np.nan)
    return points


def _result(
    labels_and_scores: tuple[tuple[str, float], ...] = (("Left", 0.8),),
    *,
    presence_scores: list[float] | None = None,
) -> SimpleNamespace:
    value = SimpleNamespace(
        hand_landmarks=[_landmarks() for _ in labels_and_scores],
        handedness=[
            [SimpleNamespace(category_name=label, score=score)]
            for label, score in labels_and_scores
        ],
    )
    if presence_scores is not None:
        value.hand_presence_scores = presence_scores
    return value


class _FakeBackend:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[np.ndarray, int]] = []
        self.close_calls = 0

    def detect_for_video(self, rgb_image: np.ndarray, timestamp_ms: int) -> Any:
        self.calls.append((rgb_image, timestamp_ms))
        return self.result

    def close(self) -> None:
        self.close_calls += 1


def _model_file(tmp_path: Path) -> Path:
    path = tmp_path / "hand_landmarker.task"
    path.write_bytes(b"fake model for injected backend")
    return path


def test_detect_converts_two_hands_and_clamps_video_timestamps(tmp_path: Path) -> None:
    backend = _FakeBackend(
        _result(
            (("Left", 0.8), ("Right", 0.9)),
            presence_scores=[0.6, 0.95],
        )
    )
    detector = MediaPipeHandDetector(
        _model_file(tmp_path),
        view_index=1,
        backend=backend,
    )
    storage = np.zeros((100, 400, 3), dtype=np.uint8)
    strided_rgb = storage[:, ::2]

    detections = detector.detect(strided_rgb, np.int64(1_001))
    detector.detect(strided_rgb, 1_500)

    assert isinstance(detector, HandDetector)
    assert len(detections) == 2
    assert [timestamp_ms for _, timestamp_ms in backend.calls] == [1, 2]
    assert all(image.flags.c_contiguous for image, _ in backend.calls)
    assert detections[0].view_index == 1
    np.testing.assert_allclose(detections[0].keypoints_uv[0], [20.0, 20.0])
    np.testing.assert_allclose(detections[0].keypoints_uv[-1], [60.0, 60.0])
    np.testing.assert_allclose(detections[0].bbox_xyxy, [20.0, 20.0, 60.0, 60.0])
    np.testing.assert_allclose(detections[0].keypoint_scores, 0.6)
    assert detections[0].score == pytest.approx(0.6)
    assert detections[0].p_left == pytest.approx(0.8)
    assert detections[1].score == pytest.approx(0.9)
    assert detections[1].p_left == pytest.approx(0.1)


def test_handedness_is_direct_by_default_and_configurably_swapped() -> None:
    result = _result((("Left", 0.75), ("Right", 0.9)))

    direct = detections_from_mediapipe_result(
        result,
        image_width=200,
        image_height=100,
        view_index=0,
    )
    swapped = detections_from_mediapipe_result(
        result,
        image_width=200,
        image_height=100,
        view_index=0,
        swap_handedness=True,
    )

    assert [item.p_left for item in direct] == pytest.approx([0.75, 0.1])
    assert [item.p_left for item in swapped] == pytest.approx([0.25, 0.9])


def test_conversion_uses_only_finite_landmarks_for_bbox_and_scores_missing_as_zero() -> None:
    result = _result()
    result.hand_landmarks[0] = _landmarks(nonfinite_index=0)

    (detection,) = detections_from_mediapipe_result(
        result,
        image_width=200,
        image_height=100,
        view_index=0,
    )

    assert np.isnan(detection.keypoints_uv[0]).all()
    assert detection.keypoint_scores[0] == 0.0
    np.testing.assert_allclose(detection.bbox_xyxy, [22.0, 22.0, 60.0, 60.0])


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        (np.zeros((2, 3), dtype=np.uint8), ValueError, "shape"),
        (np.zeros((2, 3, 1), dtype=np.uint8), ValueError, "shape"),
        (np.zeros((2, 3, 3), dtype=np.float32), TypeError, "uint8"),
        ("not an array", TypeError, "numpy.ndarray"),
    ],
)
def test_detect_rejects_non_rgb_uint8_inputs(
    tmp_path: Path,
    image: Any,
    error: type[Exception],
    message: str,
) -> None:
    detector = MediaPipeHandDetector(
        _model_file(tmp_path),
        backend=_FakeBackend(_result()),
    )

    with pytest.raises(error, match=message):
        detector.detect(image, 1_000)


def test_detect_allows_duplicate_source_timestamp_but_rejects_time_reversal(
    tmp_path: Path,
) -> None:
    backend = _FakeBackend(_result())
    detector = MediaPipeHandDetector(
        _model_file(tmp_path),
        backend=backend,
    )
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    detector.detect(image, 10_000)
    detector.detect(image, 10_000)

    assert [timestamp_ms for _, timestamp_ms in backend.calls] == [10, 11]
    with pytest.raises(ValueError, match="nondecreasing"):
        detector.detect(image, 9_999)


def test_context_manager_closes_backend_once_and_rejects_further_use(tmp_path: Path) -> None:
    backend = _FakeBackend(_result())
    detector = MediaPipeHandDetector(_model_file(tmp_path), backend=backend)

    with detector as entered:
        assert entered is detector
    detector.close()

    assert backend.close_calls == 1
    with pytest.raises(HandDetectorError, match="closed"):
        detector.detect(np.zeros((2, 3, 3), dtype=np.uint8), 1)
    with pytest.raises(HandDetectorError, match="closed"):
        detector.__enter__()


def test_missing_model_has_clear_error_before_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = False

    def unexpected_import(name: str) -> Any:
        nonlocal imported
        imported = True
        raise AssertionError(name)

    monkeypatch.setattr(hand_detector_module.importlib, "import_module", unexpected_import)

    with pytest.raises(FileNotFoundError, match="model does not exist"):
        MediaPipeHandDetector(tmp_path / "missing.task")
    assert not imported


def test_missing_mediapipe_has_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_import(name: str) -> Any:
        assert name == "mediapipe"
        raise ModuleNotFoundError("No module named 'mediapipe'")

    monkeypatch.setattr(hand_detector_module.importlib, "import_module", missing_import)

    with pytest.raises(HandDetectorError, match=r"MediaPipe.*uv sync --frozen"):
        MediaPipeHandDetector(_model_file(tmp_path))


def test_default_backend_uses_video_mode_and_forwards_all_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}

    class BaseOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class HandLandmarkerOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class Landmarker:
        @staticmethod
        def create_from_options(options: Any) -> _FakeBackend:
            created["options"] = options
            backend = _FakeBackend(_result())
            created["backend"] = backend
            return backend

    fake_mediapipe = SimpleNamespace(
        tasks=SimpleNamespace(
            BaseOptions=BaseOptions,
            vision=SimpleNamespace(
                RunningMode=SimpleNamespace(VIDEO="video"),
                HandLandmarkerOptions=HandLandmarkerOptions,
                HandLandmarker=Landmarker,
            ),
        ),
        Image=object,
        ImageFormat=SimpleNamespace(SRGB="srgb"),
    )
    monkeypatch.setattr(
        hand_detector_module.importlib,
        "import_module",
        lambda name: fake_mediapipe,
    )
    model_path = _model_file(tmp_path)

    detector = MediaPipeHandDetector(
        model_path,
        num_hands=2,
        min_hand_detection_confidence=0.31,
        min_hand_presence_confidence=0.42,
        min_tracking_confidence=0.53,
    )

    kwargs = created["options"].kwargs
    assert kwargs["base_options"].kwargs == {"model_asset_path": str(model_path.resolve())}
    assert kwargs["running_mode"] == "video"
    assert kwargs["num_hands"] == 2
    assert kwargs["min_hand_detection_confidence"] == pytest.approx(0.31)
    assert kwargs["min_hand_presence_confidence"] == pytest.approx(0.42)
    assert kwargs["min_tracking_confidence"] == pytest.approx(0.53)
    detector.close()
    assert created["backend"].close_calls == 1
