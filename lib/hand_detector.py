"""Full-frame hand detection backed by MediaPipe Hand Landmarker.

MediaPipe is imported only when a real backend is constructed.  Keeping the
import behind the constructor lets the rest of the UmeTrack pipeline (and its
unit tests) use the detector protocol without requiring MediaPipe to be loaded.
"""

from __future__ import annotations

import importlib
import math
import operator
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, runtime_checkable

import numpy as np
from typing_extensions import Self

from lib.stereo_hand_geometry import HandDetection2D


class HandDetectorError(RuntimeError):
    """MediaPipe cannot be initialized or returned an invalid result."""


@runtime_checkable
class HandDetector(Protocol):
    """Interface consumed by the full-frame stereo inference workflow."""

    def detect(
        self,
        rgb_image: np.ndarray,
        timestamp_us: int,
        *,
        view_index: int | None = None,
    ) -> tuple[HandDetection2D, ...]:
        """Detect hands in one RGB frame at a strictly increasing timestamp."""

    def close(self) -> None:
        """Release detector resources."""


class HandLandmarkerBackend(Protocol):
    """Small injection seam around MediaPipe's stateful video landmarker."""

    def detect_for_video(self, rgb_image: np.ndarray, timestamp_ms: int) -> Any:
        """Return a MediaPipe-compatible HandLandmarkerResult."""

    def close(self) -> None:
        """Release backend resources."""


class _MediaPipeTasksBackend:
    def __init__(self, mediapipe: Any, landmarker: Any) -> None:
        self._mediapipe = mediapipe
        self._landmarker = landmarker

    def detect_for_video(self, rgb_image: np.ndarray, timestamp_ms: int) -> Any:
        image = self._mediapipe.Image(
            image_format=self._mediapipe.ImageFormat.SRGB,
            data=rgb_image,
        )
        return self._landmarker.detect_for_video(image, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        integer = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if integer < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {integer}")
    return integer


def _confidence(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool")
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number") from exc
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    return confidence


def _create_mediapipe_backend(
    model_path: Path,
    *,
    num_hands: int,
    min_hand_detection_confidence: float,
    min_hand_presence_confidence: float,
    min_tracking_confidence: float,
) -> HandLandmarkerBackend:
    try:
        mediapipe = importlib.import_module("mediapipe")
    except (ImportError, ModuleNotFoundError) as exc:
        raise HandDetectorError(
            "MediaPipe is required for MediaPipeHandDetector but could not be imported. "
            "Install the locked project environment with `uv sync --frozen`."
        ) from exc

    try:
        options = mediapipe.tasks.vision.HandLandmarkerOptions(
            base_options=mediapipe.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mediapipe.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        landmarker = mediapipe.tasks.vision.HandLandmarker.create_from_options(options)
    except Exception as exc:
        raise HandDetectorError(
            f"Could not initialize MediaPipe Hand Landmarker with model '{model_path}': {exc}"
        ) from exc
    return _MediaPipeTasksBackend(mediapipe, landmarker)


def _category_name(category: Any) -> str:
    for field in ("category_name", "display_name"):
        value = getattr(category, field, None)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    raise HandDetectorError("MediaPipe handedness category has no Left/Right label")


def _category_score(category: Any) -> float:
    value = getattr(category, "score", None)
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise HandDetectorError(
            f"MediaPipe handedness category has an invalid score: {value!r}"
        ) from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise HandDetectorError(
            f"MediaPipe handedness score must be finite and in [0, 1], got {score!r}"
        )
    return score


def _handedness(result: Any, hand_index: int, *, swap_handedness: bool) -> tuple[float, float]:
    try:
        categories = result.handedness[hand_index]
    except (AttributeError, IndexError, TypeError) as exc:
        raise HandDetectorError(
            f"MediaPipe result has no handedness for detected hand {hand_index}"
        ) from exc
    if not categories:
        raise HandDetectorError(
            f"MediaPipe result has an empty handedness list for detected hand {hand_index}"
        )

    category = max(categories, key=_category_score)
    label = _category_name(category)
    label_score = _category_score(category)
    if label == "left":
        p_left = label_score
    elif label == "right":
        p_left = 1.0 - label_score
    else:
        raise HandDetectorError(
            f"Unsupported MediaPipe handedness label {label!r}; expected 'Left' or 'Right'"
        )
    if swap_handedness:
        p_left = 1.0 - p_left
    return label_score, p_left


def _optional_presence_score(result: Any, hand_index: int) -> float | None:
    """Read optional backend presence output without depending on a private MP API."""

    for field in ("hand_presence_scores", "hand_presence"):
        values = getattr(result, field, None)
        if values is None:
            continue
        try:
            value = values[hand_index]
        except (IndexError, KeyError, TypeError):
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            value = value[0]
        value = getattr(value, "score", value)
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score) and 0.0 <= score <= 1.0:
            return score
    return None


def detections_from_mediapipe_result(
    result: Any,
    *,
    image_width: int,
    image_height: int,
    view_index: int,
    swap_handedness: bool = False,
) -> tuple[HandDetection2D, ...]:
    """Convert a HandLandmarkerResult into the pipeline's 2D detection contract."""

    width = _integer(image_width, "image_width", minimum=1)
    height = _integer(image_height, "image_height", minimum=1)
    output_view = _integer(view_index, "view_index")
    landmarks_per_hand = getattr(result, "hand_landmarks", None)
    if landmarks_per_hand is None:
        raise HandDetectorError("MediaPipe result has no hand_landmarks field")

    detections = []
    for hand_index, landmarks in enumerate(landmarks_per_hand):
        if len(landmarks) != 21:
            raise HandDetectorError(
                f"MediaPipe hand {hand_index} has {len(landmarks)} landmarks; expected 21"
            )

        keypoints_uv = np.empty((21, 2), dtype=np.float64)
        for landmark_index, landmark in enumerate(landmarks):
            try:
                keypoints_uv[landmark_index] = (
                    float(landmark.x) * width,
                    float(landmark.y) * height,
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise HandDetectorError(
                    f"MediaPipe hand {hand_index} landmark {landmark_index} has invalid x/y"
                ) from exc

        finite = np.isfinite(keypoints_uv).all(axis=1)
        if not finite.any():
            raise HandDetectorError(f"MediaPipe hand {hand_index} has no finite 2D landmarks")
        finite_points = keypoints_uv[finite]
        bbox_xyxy = np.concatenate((finite_points.min(axis=0), finite_points.max(axis=0))).astype(
            np.float64, copy=False
        )

        handedness_score, p_left = _handedness(
            result,
            hand_index,
            swap_handedness=swap_handedness,
        )
        presence_score = _optional_presence_score(result, hand_index)
        score = (
            handedness_score if presence_score is None else min(handedness_score, presence_score)
        )
        keypoint_scores = np.full(21, score, dtype=np.float64)
        keypoint_scores[~finite] = 0.0
        detections.append(
            HandDetection2D(
                view_index=output_view,
                keypoints_uv=keypoints_uv,
                keypoint_scores=keypoint_scores,
                bbox_xyxy=bbox_xyxy,
                score=score,
                p_left=p_left,
            )
        )
    return tuple(detections)


class MediaPipeHandDetector:
    """Stateful MediaPipe Hand Landmarker configured for VIDEO mode."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        view_index: int = 0,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        swap_handedness: bool = False,
        backend: HandLandmarkerBackend | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "MediaPipe Hand Landmarker model does not exist or is not a file: "
                f"'{self.model_path}'"
            )
        self.view_index = _integer(view_index, "view_index")
        self.num_hands = _integer(num_hands, "num_hands", minimum=1)
        self.min_hand_detection_confidence = _confidence(
            min_hand_detection_confidence,
            "min_hand_detection_confidence",
        )
        self.min_hand_presence_confidence = _confidence(
            min_hand_presence_confidence,
            "min_hand_presence_confidence",
        )
        self.min_tracking_confidence = _confidence(
            min_tracking_confidence,
            "min_tracking_confidence",
        )
        if not isinstance(swap_handedness, bool):
            raise TypeError("swap_handedness must be a bool")
        self.swap_handedness = swap_handedness

        self._backend = (
            backend
            if backend is not None
            else _create_mediapipe_backend(
                self.model_path,
                num_hands=self.num_hands,
                min_hand_detection_confidence=self.min_hand_detection_confidence,
                min_hand_presence_confidence=self.min_hand_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
        )
        self._last_timestamp_us: int | None = None
        self._last_timestamp_ms: int | None = None
        self._closed = False

    def detect(
        self,
        rgb_image: np.ndarray,
        timestamp_us: int,
        *,
        view_index: int | None = None,
    ) -> tuple[HandDetection2D, ...]:
        if self._closed:
            raise HandDetectorError("MediaPipeHandDetector is closed")
        if not isinstance(rgb_image, np.ndarray):
            raise TypeError("rgb_image must be a numpy.ndarray")
        if rgb_image.dtype != np.uint8:
            raise TypeError(f"rgb_image must have dtype uint8, got {rgb_image.dtype}")
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(f"rgb_image must have shape (height, width, 3), got {rgb_image.shape}")
        if rgb_image.shape[0] == 0 or rgb_image.shape[1] == 0:
            raise ValueError("rgb_image height and width must be non-zero")
        output_view = self.view_index if view_index is None else _integer(view_index, "view_index")

        current_us = _integer(timestamp_us, "timestamp_us")
        if self._last_timestamp_us is not None and current_us <= self._last_timestamp_us:
            raise ValueError(
                "timestamp_us must be strictly increasing for MediaPipe VIDEO mode "
                f"(previous={self._last_timestamp_us}, current={current_us})"
            )
        timestamp_ms = current_us // 1_000
        if self._last_timestamp_ms is not None:
            timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)

        image = np.ascontiguousarray(rgb_image)
        result = self._backend.detect_for_video(image, timestamp_ms)
        self._last_timestamp_us = current_us
        self._last_timestamp_ms = timestamp_ms
        return detections_from_mediapipe_result(
            result,
            image_width=image.shape[1],
            image_height=image.shape[0],
            view_index=output_view,
            swap_handedness=self.swap_handedness,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._backend.close()

    def __enter__(self) -> Self:
        if self._closed:
            raise HandDetectorError("MediaPipeHandDetector is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
