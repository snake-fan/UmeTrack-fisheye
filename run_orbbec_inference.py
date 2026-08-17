"""Run the pretrained UmeTrack model on synchronized Orbbec stereo video.

UmeTrack is a crop-level pose regressor; the released model does not include a
full-frame hand detector.  This runner consumes finalized FHP21 estimates only
to initialize the per-view hand crops, then runs the UmeTrack checkpoint on the
original synchronized video frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from lib.common.hand import HandModel
from lib.fhp21_crops import FHP21CropProvider, resolve_fhp21_jsonl
from lib.models.model_loader import load_pretrained_model
from lib.orbbec_data import OrbbecDataError, OrbbecSession
from lib.tracker.perspective_crop import landmarks_from_hand_pose
from lib.tracker.tracker import HandTracker, HandTrackerOpts, InputFrame, ViewData

LOGGER = logging.getLogger("umetrack.orbbec")
REPO_ROOT = Path(__file__).resolve().parent
LANDMARK_NAMES = (
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "pinky_tip",
    "wrist",
    "thumb_intermediate",
    "thumb_distal",
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "pinky_proximal",
    "pinky_intermediate",
    "pinky_distal",
    "palm_center",
)
LANDMARK_EDGES = (
    (5, 20),
    (20, 6),
    (6, 7),
    (7, 0),
    (20, 8),
    (8, 9),
    (9, 10),
    (10, 1),
    (20, 11),
    (11, 12),
    (12, 13),
    (13, 2),
    (20, 14),
    (14, 15),
    (15, 16),
    (16, 3),
    (20, 17),
    (17, 18),
    (18, 19),
    (19, 4),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_hand_model(path: Path) -> HandModel:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Hand model must be a JSON object: {path}")
    values = {
        key: torch.tensor(value) if isinstance(value, list) else value for key, value in raw.items()
    }
    return HandModel(**values)


def _default_data_root() -> Path:
    candidates = (
        REPO_ROOT / "data",
        REPO_ROOT.parent / "data",
        REPO_ROOT.parent / "fisheye_data",
    )
    return next((path for path in candidates if path.is_dir()), candidates[0])


def _default_fhp_runs_root() -> Path:
    candidates = (
        REPO_ROOT.parent / "fisheye-handpose" / "runs",
        REPO_ROOT / "fisheye-handpose" / "runs",
    )
    return next((path for path in candidates if path.is_dir()), candidates[0])


def _resolve_session(data_root: Path, value: str) -> Path:
    requested = Path(value).expanduser()
    if requested.is_dir():
        return requested.resolve()
    candidate = data_root.expanduser() / value
    if candidate.is_dir():
        return candidate.resolve()
    raise OrbbecDataError(
        f"Session '{value}' was not found directly or below data root '{data_root}'"
    )


def _completed_fhp_run(runs_root: Path, session_name: str) -> Path:
    item_root = runs_root.expanduser() / session_name
    candidates: list[tuple[str, Path]] = []
    for summary_path in item_root.glob("*/run_summary.json"):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if summary.get("status") != "COMPLETED":
            continue
        details = summary.get("summary")
        if not isinstance(details, dict) or details.get("output_status") != "PRODUCED":
            continue
        finalized = summary.get("finalized_at_utc")
        sort_key = finalized if isinstance(finalized, str) else summary_path.parent.name
        candidates.append((sort_key, summary_path.parent))
    if not candidates:
        raise FileNotFoundError(
            "No completed FHP21 run with a produced output was found below "
            f"'{item_root}'. Pass --fhp-run explicitly."
        )
    return max(candidates, key=lambda item: (item[0], str(item[1])))[1].resolve()


def _device_metadata(device: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "requested": device,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        properties = torch.cuda.get_device_properties(index)
        metadata.update(
            {
                "index": index,
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
            }
        )
    return metadata


def _json_line(handle: Any, value: dict[str, Any]) -> None:
    handle.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


class _OverlayWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float = 30.0) -> None:
        self._source_width = width
        self._source_height = height
        self._scale = min(1.0, 800.0 / width)
        self._view_size = (
            round(width * self._scale),
            round(height * self._scale),
        )
        frame_size = (self._view_size[0] * 2, self._view_size[1])
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"OpenCV could not create overlay video: {path}")

    @staticmethod
    def _draw_hand(
        image: np.ndarray,
        points_uv: np.ndarray,
        visible: np.ndarray,
        hand_idx: int,
        scale: float,
    ) -> None:
        color = (60, 220, 80) if hand_idx == 0 else (40, 150, 255)
        points = np.rint(points_uv * scale).astype(np.int32)
        for start, end in LANDMARK_EDGES:
            if visible[start] and visible[end]:
                cv2.line(
                    image,
                    tuple(points[start]),
                    tuple(points[end]),
                    color,
                    2,
                    cv2.LINE_AA,
                )
        for point, is_visible in zip(points, visible):
            if is_visible:
                cv2.circle(image, tuple(point), 3, color, -1, cv2.LINE_AA)

    def write(
        self,
        left_gray: np.ndarray,
        right_gray: np.ndarray,
        predictions: dict[int, np.ndarray],
        cameras: Iterable[Any],
        label: str,
    ) -> None:
        camera_items = tuple(cameras)
        images = []
        for gray in (left_gray, right_gray):
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            images.append(cv2.resize(bgr, self._view_size, interpolation=cv2.INTER_AREA))
        for camera_idx, camera_model in enumerate(camera_items):
            for hand_idx, points_world in predictions.items():
                points_eye = camera_model.world_to_eye(points_world)
                points_uv = camera_model.eye_to_window(points_eye)
                visible = (
                    np.isfinite(points_uv).all(axis=-1)
                    & (points_eye[:, 2] > 0)
                    & (points_uv[:, 0] >= 0)
                    & (points_uv[:, 0] < self._source_width)
                    & (points_uv[:, 1] >= 0)
                    & (points_uv[:, 1] < self._source_height)
                )
                self._draw_hand(images[camera_idx], points_uv, visible, hand_idx, self._scale)
        cv2.putText(
            images[0],
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        self._writer.write(np.concatenate(images, axis=1))

    def close(self) -> None:
        self._writer.release()


def run(args: argparse.Namespace) -> dict[str, Any]:
    started_at = _utc_now()
    start_time = time.perf_counter()
    data_root = Path(args.data_root).expanduser()
    session_path = _resolve_session(data_root, args.session)
    LOGGER.info("Loading Orbbec session: %s", session_path)
    session = OrbbecSession.from_directory(session_path, max_delta_us=args.max_skew_us)

    fhp_run = (
        Path(args.fhp_run).expanduser().resolve()
        if args.fhp_run
        else _completed_fhp_run(Path(args.fhp_runs_root), session.files.name)
    )
    LOGGER.info("Using FHP21 crop source: %s", fhp_run)
    source_cameras = (session.left_camera, session.right_camera)
    crop_provider = FHP21CropProvider.from_run(
        fhp_run,
        source_cameras,
        fhp21_jsonl=args.fhp21_jsonl,
        focal_multiplier=args.crop_focal_multiplier,
        max_timestamp_delta_us=args.crop_timestamp_tolerance_us,
    )
    if not crop_provider:
        raise RuntimeError(f"FHP21 run contains no usable crop records: {fhp_run}")

    model_path = Path(args.model_path).expanduser().resolve()
    hand_model_path = Path(args.hand_model_path).expanduser().resolve()
    LOGGER.info("Loading UmeTrack checkpoint on CPU: %s", model_path)
    model = load_pretrained_model(str(model_path)).eval()
    tracker = HandTracker(model, HandTrackerOpts(device=args.device))
    hand_model = _load_hand_model(hand_model_path)

    pair_count = len(session.pairs)
    stop = (
        pair_count if args.max_frames == 0 else min(pair_count, args.start_pair + args.max_frames)
    )
    if args.start_pair >= pair_count:
        raise ValueError(
            f"--start-pair {args.start_pair} is outside session range 0..{pair_count - 1}"
        )
    pair_indices = range(args.start_pair, stop)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "run_summary.json"
    overlay_path = output_dir / "overlay.mp4"

    overlay: _OverlayWriter | None = None
    if not args.no_overlay:
        overlay = _OverlayWriter(
            overlay_path,
            session.left_camera.width,
            session.left_camera.height,
        )

    processed_frames = 0
    frames_with_crops = 0
    hands_predicted = 0
    inference_seconds = 0.0
    try:
        with predictions_path.open("x", encoding="utf-8") as output:
            for stereo in session.iter_stereo_frames(pair_indices):
                processed_frames += 1
                pair = stereo.pair
                timestamp_us = int(pair.timestamp_us)
                crops = crop_provider.cameras_at(timestamp_us)
                frame_record: dict[str, Any] = {
                    "schema_version": "umetrack-orbbec-prediction/v1",
                    "session_id": session.files.name,
                    "pair_index": args.start_pair + processed_frames - 1,
                    "left_frame_index": pair.left_index,
                    "right_frame_index": pair.right_index,
                    "left_timestamp_us": int(pair.left_timestamp_us),
                    "right_timestamp_us": int(pair.right_timestamp_us),
                    "pair_timestamp_us": timestamp_us,
                    "skew_us": pair.skew_us,
                    "coordinate_frame": "orbbec_cam_0",
                    "length_unit": "mm",
                    "landmark_schema": "umetrack21/v1",
                    "hands": [],
                }
                overlay_points: dict[int, np.ndarray] = {}
                if not crops:
                    tracker.reset_history()
                    frame_record["output_status"] = "NO_CROP"
                else:
                    frames_with_crops += 1
                    input_frame = InputFrame(
                        views=[
                            ViewData(stereo.left, session.left_camera, 0.0),
                            ViewData(stereo.right, session.right_camera, 0.0),
                        ]
                    )
                    inference_start = time.perf_counter()
                    result = tracker.track_frame(input_frame, hand_model, crops)
                    inference_seconds += time.perf_counter() - inference_start
                    for hand_idx, hand_pose in sorted(result.hand_poses.items()):
                        landmarks = landmarks_from_hand_pose(hand_model, hand_pose, hand_idx)
                        overlay_points[hand_idx] = landmarks
                        frame_record["hands"].append(
                            {
                                "hand_index": int(hand_idx),
                                "handedness": "left" if hand_idx == 0 else "right",
                                "num_views": int(result.num_views[hand_idx]),
                                "joint_angles_rad": hand_pose.joint_angles.tolist(),
                                "wrist_transform_mm": hand_pose.wrist_xform.tolist(),
                                "landmarks_xyz_mm": landmarks.tolist(),
                            }
                        )
                    hands_predicted += len(frame_record["hands"])
                    frame_record["output_status"] = (
                        "PRODUCED" if frame_record["hands"] else "NO_PREDICTION"
                    )
                _json_line(output, frame_record)
                if overlay is not None:
                    overlay.write(
                        stereo.left,
                        stereo.right,
                        overlay_points,
                        source_cameras,
                        f"pair {frame_record['pair_index']} | {frame_record['output_status']}",
                    )
                if processed_frames % args.log_every == 0:
                    LOGGER.info(
                        "Processed %d/%d frames; %d hands predicted",
                        processed_frames,
                        stop - args.start_pair,
                        hands_predicted,
                    )
    finally:
        if overlay is not None:
            overlay.close()

    elapsed_seconds = time.perf_counter() - start_time
    summary: dict[str, Any] = {
        "schema_version": "umetrack-orbbec-run/v1",
        "status": "COMPLETED" if hands_predicted else "NO_PREDICTIONS",
        "started_at_utc": started_at,
        "finished_at_utc": _utc_now(),
        "session_id": session.files.name,
        "session_path": str(session.files.directory),
        "fhp_run": str(fhp_run),
        "fhp21_jsonl": str(resolve_fhp21_jsonl(fhp_run, args.fhp21_jsonl)),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "hand_model_path": str(hand_model_path),
        "device": _device_metadata(args.device),
        "max_skew_us": args.max_skew_us,
        "paired_frame_count": pair_count,
        "selected_pair_range": [args.start_pair, stop],
        "processed_frame_count": processed_frames,
        "frames_with_crops": frames_with_crops,
        "hands_predicted": hands_predicted,
        "inference_seconds": inference_seconds,
        "wall_seconds": elapsed_seconds,
        "inference_fps": (frames_with_crops / inference_seconds if inference_seconds else 0.0),
        "landmark_names": list(LANDMARK_NAMES),
        "outputs": {
            "predictions": str(predictions_path),
            "overlay": None if args.no_overlay else str(overlay_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    LOGGER.info(
        "Completed: %d frames, %d hands, %.2f model FPS; outputs at %s",
        processed_frames,
        hands_predicted,
        summary["inference_fps"],
        output_dir,
    )
    if not hands_predicted:
        raise RuntimeError(
            "No UmeTrack predictions were produced; inspect crop timestamps and FHP21 output"
        )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run UmeTrack on timestamp-synchronized Orbbec stereo video."
    )
    parser.add_argument("--session", required=True, help="Session name or directory")
    parser.add_argument(
        "--data-root", default=str(_default_data_root()), help="Root containing sessions"
    )
    parser.add_argument("--fhp-run", help="Finalized fisheye-handpose run directory or trace.jsonl")
    parser.add_argument(
        "--fhp-runs-root",
        default=str(_default_fhp_runs_root()),
        help="Used to auto-select the latest completed crop-source run",
    )
    parser.add_argument(
        "--fhp21-jsonl", help="Optional explicit FHP21 output, relative to --fhp-run"
    )
    parser.add_argument(
        "--model-path",
        default=str(REPO_ROOT / "pretrained_models" / "pretrained_weights.torch"),
    )
    parser.add_argument(
        "--hand-model-path",
        default=str(REPO_ROOT / "dataset" / "generic_hand_model.json"),
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device, for example cuda:0 or cpu",
    )
    parser.add_argument("--max-skew-us", type=int, default=5_000)
    parser.add_argument("--crop-timestamp-tolerance-us", type=int, default=5_000)
    parser.add_argument("--crop-focal-multiplier", type=float, default=0.95)
    parser.add_argument("--start-pair", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes all paired frames")
    parser.add_argument(
        "--output-dir",
        default=str(
            REPO_ROOT / "outputs" / datetime.now(timezone.utc).strftime("orbbec-%Y%m%d-%H%M%S")
        ),
    )
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    parser = _parser()
    args = parser.parse_args(argv)
    if args.start_pair < 0:
        parser.error("--start-pair must be non-negative")
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    if args.log_every <= 0:
        parser.error("--log-every must be positive")
    if args.max_skew_us < 0 or args.crop_timestamp_tolerance_us < 0:
        parser.error("timestamp tolerances must be non-negative")
    if not 0.0 < args.crop_focal_multiplier <= 1.0:
        parser.error("--crop-focal-multiplier must be in (0, 1]")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
