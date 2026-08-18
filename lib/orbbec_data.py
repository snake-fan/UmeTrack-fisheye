"""Orbbec stereo-session discovery, calibration, synchronisation, and decoding.

The timestamps stored next to the videos are device timestamps in microseconds.
They are deliberately kept as ``numpy.int64`` values: converting them through a
floating-point representation can lose precision.  Camera extrinsics in the
Orbbec YAML are interpreted as reference-to-camera transforms whose translation
is already expressed in millimetres.  UmeTrack's camera class expects a
camera-to-world transform, so this module uses the reference camera as the world
frame and inverts each YAML transform without changing its units.
"""

from __future__ import annotations

import csv
import operator
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np

from lib.common.camera import Fisheye62CameraModel

DEFAULT_MAX_PAIR_DELTA_US = 5_000
PixelFormat = Literal["gray", "rgb24"]
_SUPPORTED_PIXEL_FORMATS = ("gray", "rgb24")


class OrbbecDataError(RuntimeError):
    """Raised when an Orbbec recording is missing, malformed, or undecodable."""


@dataclass(frozen=True)
class OrbbecSessionFiles:
    """Files belonging to one recording, ordered by video part number."""

    directory: Path
    calibration_yaml: Path
    left_videos: tuple[Path, ...]
    right_videos: tuple[Path, ...]
    left_timestamp_csvs: tuple[Path, ...]
    right_timestamp_csvs: tuple[Path, ...]

    @property
    def name(self) -> str:
        return self.directory.name

    # The recordings currently contain one part.  These convenience aliases
    # keep the common case pleasant while the tuple fields retain multipart
    # support.
    @property
    def left_video_path(self) -> Path:
        return self.left_videos[0]

    @property
    def right_video_path(self) -> Path:
        return self.right_videos[0]

    @property
    def left_timestamp_csv(self) -> Path:
        return self.left_timestamp_csvs[0]

    @property
    def right_timestamp_csv(self) -> Path:
        return self.right_timestamp_csvs[0]


# A short compatibility name for callers that do not need the vendor prefix.
SessionFiles = OrbbecSessionFiles


@dataclass(frozen=True)
class TimestampPair:
    """A monotonic, one-to-one pair of left and right video frames.

    ``skew_us`` is signed as ``right_timestamp_us - left_timestamp_us``.
    ``timestamp_us`` is the integer midpoint of the two device timestamps.
    """

    left_index: int
    right_index: int
    left_timestamp_us: np.int64
    right_timestamp_us: np.int64
    skew_us: int

    @property
    def timestamp_us(self) -> np.int64:
        left = int(self.left_timestamp_us)
        right = int(self.right_timestamp_us)
        return np.int64(left + (right - left) // 2)

    @property
    def abs_skew_us(self) -> int:
        return abs(self.skew_us)


class StereoCameraModels(NamedTuple):
    left: Fisheye62CameraModel
    right: Fisheye62CameraModel


class StereoFrame(NamedTuple):
    """One decoded synchronized stereo item.

    ``left`` and ``right`` are contiguous uint8 arrays.  Their shape is HxW
    for ``gray`` decoding and HxWx3 for ``rgb24`` decoding.
    """

    pair: TimestampPair
    left: np.ndarray
    right: np.ndarray

    @property
    def left_image(self) -> np.ndarray:
        return self.left

    @property
    def right_image(self) -> np.ndarray:
        return self.right


_PART_RE = re.compile(
    r"^(?P<prefix>.+)_camera_(?P<side>left|right)_part(?P<part>\d+)"
    r"(?P<suffix>\.mp4|_pts\.csv)$"
)


def _session_error(directory: Path, message: str) -> OrbbecDataError:
    return OrbbecDataError(f"Invalid Orbbec session '{directory}': {message}")


def _part_files(directory: Path) -> dict[tuple[str, str], dict[int, Path]]:
    files: dict[tuple[str, str], dict[int, Path]] = {
        ("left", "video"): {},
        ("right", "video"): {},
        ("left", "timestamps"): {},
        ("right", "timestamps"): {},
    }
    prefixes: set[str] = set()
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = _PART_RE.fullmatch(path.name)
        if match is None:
            continue
        side = match.group("side")
        kind = "video" if match.group("suffix") == ".mp4" else "timestamps"
        part = int(match.group("part"))
        key = (side, kind)
        if part in files[key]:
            raise _session_error(
                directory,
                f"duplicate {side} {kind} for part {part}: "
                f"'{files[key][part].name}' and '{path.name}'",
            )
        files[key][part] = path
        prefixes.add(match.group("prefix"))

    if len(prefixes) > 1:
        raise _session_error(
            directory,
            "camera files use inconsistent session prefixes: " + ", ".join(sorted(prefixes)),
        )
    return files


def discover_session_files(session_directory: str | Path) -> OrbbecSessionFiles:
    """Validate and return all files required for one Orbbec session."""

    directory = Path(session_directory).expanduser()
    if not directory.exists():
        raise _session_error(directory, "directory does not exist")
    if not directory.is_dir():
        raise _session_error(directory, "path is not a directory")

    calibrations = sorted(directory.glob("*_calibration_camera.yaml"))
    if not calibrations:
        raise _session_error(directory, "missing '*_calibration_camera.yaml'")
    if len(calibrations) != 1:
        names = ", ".join(path.name for path in calibrations)
        raise _session_error(directory, f"expected one camera calibration YAML, found: {names}")

    part_files = _part_files(directory)
    expected_parts: set[int] | None = None
    for (side, kind), paths in part_files.items():
        if not paths:
            pattern = (
                f"*_camera_{side}_part*.mp4"
                if kind == "video"
                else f"*_camera_{side}_part*_pts.csv"
            )
            raise _session_error(directory, f"missing '{pattern}'")
        parts = set(paths)
        if expected_parts is None:
            expected_parts = parts
        elif parts != expected_parts:
            raise _session_error(
                directory,
                "left/right video and timestamp part numbers do not match "
                f"(expected {sorted(expected_parts)}, got {side} {kind} {sorted(parts)})",
            )

    assert expected_parts is not None
    ordered_parts = sorted(expected_parts)

    # Ensure each timestamp sidecar actually belongs to the same video stem.
    for side in ("left", "right"):
        for part in ordered_parts:
            video = part_files[(side, "video")][part]
            timestamps = part_files[(side, "timestamps")][part]
            expected_name = f"{video.stem}_pts.csv"
            if timestamps.name != expected_name:
                raise _session_error(
                    directory,
                    f"timestamp sidecar '{timestamps.name}' does not match video '{video.name}' "
                    f"(expected '{expected_name}')",
                )

    def ordered(side: str, kind: str) -> tuple[Path, ...]:
        return tuple(part_files[(side, kind)][part] for part in ordered_parts)

    return OrbbecSessionFiles(
        directory=directory.resolve(),
        calibration_yaml=calibrations[0].resolve(),
        left_videos=ordered("left", "video"),
        right_videos=ordered("right", "video"),
        left_timestamp_csvs=ordered("left", "timestamps"),
        right_timestamp_csvs=ordered("right", "timestamps"),
    )


def discover_sessions(data_root: str | Path) -> list[OrbbecSessionFiles]:
    """Discover structurally valid Orbbec sessions below ``data_root``.

    A root that is itself a session is accepted.  Otherwise all directories
    containing an Orbbec camera/video artifact are considered candidates.  A
    partial candidate is reported as an error instead of being silently skipped.
    """

    root = Path(data_root).expanduser()
    if not root.exists():
        raise OrbbecDataError(f"Orbbec data root does not exist: '{root}'")
    if not root.is_dir():
        raise OrbbecDataError(f"Orbbec data root is not a directory: '{root}'")

    direct_artifacts = list(root.glob("*_calibration_camera.yaml"))
    direct_artifacts.extend(root.glob("*_camera_*_part*.mp4"))
    direct_artifacts.extend(root.glob("*_camera_*_part*_pts.csv"))
    if direct_artifacts:
        return [discover_session_files(root)]

    candidates: set[Path] = set()
    patterns = (
        "*_calibration_camera.yaml",
        "*_camera_*_part*.mp4",
        "*_camera_*_part*_pts.csv",
    )
    for pattern in patterns:
        candidates.update(path.parent for path in root.rglob(pattern))

    if not candidates:
        raise OrbbecDataError(f"No Orbbec sessions found under '{root}'")

    return [discover_session_files(path) for path in sorted(candidates, key=lambda item: str(item))]


def load_timestamps(csv_path: str | Path) -> np.ndarray:
    """Read a ``timestamp_us`` CSV column exactly as a one-dimensional int64 array."""

    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise OrbbecDataError(f"Timestamp CSV does not exist: '{path}'")

    values: list[int] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise OrbbecDataError(f"Timestamp CSV '{path}' is empty and has no header")
            normalized = {name.strip(): name for name in reader.fieldnames if name is not None}
            if "timestamp_us" not in normalized:
                fields = ", ".join(repr(name) for name in reader.fieldnames)
                raise OrbbecDataError(
                    f"Timestamp CSV '{path}' is missing required 'timestamp_us' column "
                    f"(found {fields})"
                )
            timestamp_field = normalized["timestamp_us"]
            for line_number, row in enumerate(reader, start=2):
                raw = row.get(timestamp_field)
                if raw is None or not raw.strip():
                    # Ignore a wholly blank trailing line, but reject a row whose
                    # timestamp cell is empty while other cells contain data.
                    if not any((item or "").strip() for item in row.values()):
                        continue
                    raise OrbbecDataError(
                        f"Timestamp CSV '{path}' has an empty timestamp_us at line {line_number}"
                    )
                token = raw.strip()
                try:
                    value = int(token, 10)
                except ValueError as exc:
                    raise OrbbecDataError(
                        f"Timestamp CSV '{path}' has non-integer timestamp_us "
                        f"{token!r} at line {line_number}"
                    ) from exc
                values.append(value)
    except UnicodeError as exc:
        raise OrbbecDataError(f"Timestamp CSV '{path}' is not valid UTF-8: {exc}") from exc
    except OSError as exc:
        raise OrbbecDataError(f"Could not read timestamp CSV '{path}': {exc}") from exc

    if not values:
        raise OrbbecDataError(f"Timestamp CSV '{path}' contains no timestamp rows")
    try:
        timestamps = np.asarray(values, dtype=np.int64)
    except (OverflowError, ValueError) as exc:
        raise OrbbecDataError(
            f"Timestamp CSV '{path}' contains a value outside int64 range"
        ) from exc
    if np.any(timestamps[1:] < timestamps[:-1]):
        first_bad = int(np.flatnonzero(timestamps[1:] < timestamps[:-1])[0] + 1)
        raise OrbbecDataError(
            f"Timestamp CSV '{path}' is not sorted at data rows {first_bad + 1} and {first_bad + 2}"
        )
    return timestamps


def _timestamp_array(values: Sequence[int] | np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{label} timestamps must be one-dimensional, got shape {array.shape}")
    if array.dtype.kind == "O":
        normalized: list[int] = []
        int64_info = np.iinfo(np.int64)
        for position, value in enumerate(array):
            try:
                integer = operator.index(value)
            except TypeError as exc:
                raise TypeError(
                    f"{label} timestamp at position {position} is not an integer: {value!r}"
                ) from exc
            if integer < int64_info.min or integer > int64_info.max:
                raise ValueError(f"{label} timestamps contain a value outside int64 range")
            normalized.append(integer)
        array = np.asarray(normalized, dtype=np.int64)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{label} timestamps must be integers, got dtype {array.dtype}")
    if array.dtype.kind == "u" and array.size and np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{label} timestamps contain a value outside int64 range")
    try:
        result = array.astype(np.int64, copy=False)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} timestamps contain a value outside int64 range") from exc
    if np.any(result[1:] < result[:-1]):
        raise ValueError(f"{label} timestamps must be sorted in nondecreasing order")
    return result


def pair_timestamps(
    left_timestamps_us: Sequence[int] | np.ndarray,
    right_timestamps_us: Sequence[int] | np.ndarray,
    max_delta_us: int = DEFAULT_MAX_PAIR_DELTA_US,
) -> tuple[TimestampPair, ...]:
    """Pair sorted streams by nearest timestamp, at most once per frame.

    The sparse dynamic program first maximizes the number of pairs inside the
    inclusive tolerance and then minimizes their total absolute timestamp
    skew.  Pairing is monotonic, so the selected frames can be decoded in one
    forward pass through each video.  Runtime is proportional to the number of
    candidate pairs within the tolerance rather than the product of both stream
    lengths.
    """

    try:
        tolerance = operator.index(max_delta_us)
    except TypeError as exc:
        raise TypeError("max_delta_us must be an integer") from exc
    if tolerance < 0:
        raise ValueError("max_delta_us must be non-negative")

    left = _timestamp_array(left_timestamps_us, "left")
    right = _timestamp_array(right_timestamps_us, "right")
    if left.size == 0 or right.size == 0:
        return ()

    # Nodes form persistent match chains.  Index zero is the empty chain.
    # Each Fenwick-tree entry stores the best chain ending at or before a right
    # index, ordered by maximum pair count and then minimum total skew.
    node_counts = [0]
    node_costs = [0]
    node_left_indices = [-1]
    node_right_indices = [-1]
    node_previous = [-1]
    fenwick = [0] * (len(right) + 1)

    def better(candidate: int, incumbent: int) -> bool:
        if node_counts[candidate] != node_counts[incumbent]:
            return node_counts[candidate] > node_counts[incumbent]
        if node_costs[candidate] != node_costs[incumbent]:
            return node_costs[candidate] < node_costs[incumbent]
        # Stable tie breaking makes repeated runs and tests deterministic.
        candidate_key = (
            node_right_indices[candidate],
            node_left_indices[candidate],
            candidate,
        )
        incumbent_key = (
            node_right_indices[incumbent],
            node_left_indices[incumbent],
            incumbent,
        )
        return candidate_key < incumbent_key

    def query(right_count: int) -> int:
        best = 0
        position = right_count
        while position > 0:
            candidate = fenwick[position]
            if better(candidate, best):
                best = candidate
            position -= position & -position
        return best

    def update(right_position: int, node: int) -> None:
        position = right_position
        while position < len(fenwick):
            if better(node, fenwick[position]):
                fenwick[position] = node
            position += position & -position

    for left_index, left_timestamp in enumerate(left):
        timestamp = int(left_timestamp)
        start = int(np.searchsorted(right, timestamp - tolerance, side="left"))
        stop = int(np.searchsorted(right, timestamp + tolerance, side="right"))
        pending_updates: list[tuple[int, int]] = []
        for right_index in range(start, stop):
            # query(j) covers right indices [0, j), hence every chain remains
            # strictly increasing on both sides.
            previous = query(right_index)
            skew = int(right[right_index]) - timestamp
            node = len(node_counts)
            node_counts.append(node_counts[previous] + 1)
            node_costs.append(node_costs[previous] + abs(skew))
            node_left_indices.append(left_index)
            node_right_indices.append(right_index)
            node_previous.append(previous)
            pending_updates.append((right_index + 1, node))
        # Delay updates until all candidates for this left frame are built, so
        # no chain can use the same left frame twice.
        for position, node in pending_updates:
            update(position, node)

    best = query(len(right))
    reverse_pairs: list[TimestampPair] = []
    while best:
        left_index = node_left_indices[best]
        right_index = node_right_indices[best]
        left_timestamp = left[left_index]
        right_timestamp = right[right_index]
        reverse_pairs.append(
            TimestampPair(
                left_index=left_index,
                right_index=right_index,
                left_timestamp_us=np.int64(left_timestamp),
                right_timestamp_us=np.int64(right_timestamp),
                skew_us=int(right_timestamp) - int(left_timestamp),
            )
        )
        best = node_previous[best]

    return tuple(reversed(reverse_pairs))


def _load_yaml(path: Path) -> Mapping[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - exercised only in broken environments
        raise OrbbecDataError(
            "PyYAML is required to read Orbbec calibration; install the project with 'uv sync'"
        ) from exc

    try:
        with path.open("r", encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise OrbbecDataError(f"Could not parse camera calibration YAML '{path}': {exc}") from exc
    if not isinstance(content, Mapping):
        raise OrbbecDataError(f"Camera calibration YAML '{path}' must contain a mapping")
    return content


def _camera_side(camera: Mapping[str, Any]) -> str | None:
    name = str(camera.get("name", "")).strip().lower()
    tokens = [token for token in re.split(r"[^a-z0-9]+", name) if token]
    if name in {"left", "ir_l", "camera_left", "cam_left"} or (
        tokens and tokens[-1] in {"l", "left"}
    ):
        return "left"
    if name in {"right", "ir_r", "camera_right", "cam_right"} or (
        tokens and tokens[-1] in {"r", "right"}
    ):
        return "right"
    return None


def _reference_to_camera(camera: Mapping[str, Any], path: Path) -> np.ndarray:
    raw: Any = camera.get("reference_to_camera")
    if raw is None:
        raw = camera.get("extrinsics")
    if isinstance(raw, Mapping) and "reference_to_camera" in raw:
        raw = raw["reference_to_camera"]
    if raw is None:
        raise OrbbecDataError(
            f"Camera {camera.get('id', camera.get('name', '<unknown>'))!r} in '{path}' "
            "is missing reference-to-camera extrinsics"
        )

    camera_label = camera.get("id", camera.get("name", "<unknown>"))
    try:
        if isinstance(raw, Mapping):
            if "matrix" in raw:
                transform = np.asarray(raw["matrix"], dtype=np.float64)
            else:
                rotation = np.asarray(raw["rotation"], dtype=np.float64)
                translation = np.asarray(raw["translation"], dtype=np.float64)
                if rotation.shape != (3, 3):
                    raise ValueError(f"rotation has shape {rotation.shape}, expected (3, 3)")
                if translation.shape != (3,):
                    raise ValueError(f"translation has shape {translation.shape}, expected (3,)")
                transform = np.eye(4, dtype=np.float64)
                transform[:3, :3] = rotation
                transform[:3, 3] = translation
        else:
            transform = np.asarray(raw, dtype=np.float64)
        if transform.shape == (3, 4):
            transform = np.vstack((transform, np.array((0.0, 0.0, 0.0, 1.0))))
        if transform.shape != (4, 4):
            raise ValueError(f"transform has shape {transform.shape}, expected (4, 4)")
        if not np.all(np.isfinite(transform)):
            raise ValueError("transform contains a non-finite value")
        if not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
            raise ValueError(f"invalid homogeneous last row {transform[3].tolist()}")
        return transform
    except (KeyError, TypeError, ValueError) as exc:
        raise OrbbecDataError(
            f"Invalid reference-to-camera extrinsics for camera {camera_label!r} in '{path}': {exc}"
        ) from exc


def _build_camera_model(camera: Mapping[str, Any], path: Path) -> Fisheye62CameraModel:
    camera_label = camera.get("id", camera.get("name", "<unknown>"))
    model_name = str(camera.get("distortion_model", "KB")).strip().lower()
    if model_name not in {"kb", "fisheye62", "fisheye_62", "fish_eye_62"}:
        raise OrbbecDataError(
            f"Unsupported distortion model {camera.get('distortion_model')!r} "
            f"for camera {camera_label!r} in '{path}'"
        )
    try:
        intrinsics = camera["intrinsics"]
        distortion = camera["distortion"]
        width = int(camera["image_width"])
        height = int(camera["image_height"])
        fx = float(intrinsics["fx"])
        fy = float(intrinsics["fy"])
        cx = float(intrinsics["cx"])
        cy = float(intrinsics["cy"])
        # Repository order is k1,k2,k3,k4,p1,p2,k5,k6.
        coefficients = tuple(
            float(distortion.get(name, 0.0))
            for name in ("k1", "k2", "k3", "k4", "p1", "p2", "k5", "k6")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise OrbbecDataError(
            f"Invalid intrinsics/distortion for camera {camera_label!r} in '{path}': {exc}"
        ) from exc

    if width <= 0 or height <= 0 or fx <= 0.0 or fy <= 0.0:
        raise OrbbecDataError(
            f"Invalid image size or focal length for camera {camera_label!r} in '{path}'"
        )
    reference_to_camera = _reference_to_camera(camera, path)
    try:
        # YAML translations are already millimetres; do not rescale here.
        camera_to_reference_mm = np.linalg.inv(reference_to_camera)
    except np.linalg.LinAlgError as exc:
        raise OrbbecDataError(
            f"Singular reference-to-camera transform for camera {camera_label!r} in '{path}'"
        ) from exc

    return Fisheye62CameraModel(
        width=width,
        height=height,
        f=(fx, fy),
        c=(cx, cy),
        distort_coeffs=coefficients,
        camera_to_world_xf=camera_to_reference_mm,
    )


def load_camera_models(calibration_yaml: str | Path) -> StereoCameraModels:
    """Build UmeTrack Fisheye62 camera models from an Orbbec calibration YAML."""

    path = Path(calibration_yaml).expanduser()
    if not path.is_file():
        raise OrbbecDataError(f"Camera calibration YAML does not exist: '{path}'")
    content = _load_yaml(path)
    cameras = content.get("cameras")
    if not isinstance(cameras, list) or len(cameras) != 2:
        count = len(cameras) if isinstance(cameras, list) else 0
        raise OrbbecDataError(
            f"Camera calibration YAML '{path}' must contain exactly two cameras (found {count})"
        )
    if not all(isinstance(camera, Mapping) for camera in cameras):
        raise OrbbecDataError(f"Camera entries in '{path}' must be mappings")

    by_side: dict[str, Mapping[str, Any]] = {}
    unresolved: list[Mapping[str, Any]] = []
    for camera in cameras:
        side = _camera_side(camera)
        if side is None:
            unresolved.append(camera)
        elif side in by_side:
            raise OrbbecDataError(f"Camera calibration YAML '{path}' has two {side} cameras")
        else:
            by_side[side] = camera

    # Some firmware only labels cameras cam_0/cam_1.  In Orbbec stereo
    # recordings cam_0 is the reference/left camera and cam_1 is right.
    if unresolved:
        reference_id = str(content.get("calibration_info", {}).get("reference_camera", "cam_0"))
        for camera in unresolved:
            camera_id = str(camera.get("id", ""))
            preferred = "left" if camera_id == reference_id else "right"
            if preferred in by_side:
                preferred = "right" if preferred == "left" else "left"
            if preferred in by_side:
                raise OrbbecDataError(
                    f"Could not determine left/right camera roles in calibration '{path}'"
                )
            by_side[preferred] = camera

    if set(by_side) != {"left", "right"}:
        raise OrbbecDataError(f"Could not find one left and one right camera in '{path}'")
    return StereoCameraModels(
        left=_build_camera_model(by_side["left"], path),
        right=_build_camera_model(by_side["right"], path),
    )


def _video_paths(video_paths: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    if isinstance(video_paths, (str, Path)):
        paths = (Path(video_paths).expanduser(),)
    else:
        paths = tuple(Path(path).expanduser() for path in video_paths)
    if not paths:
        raise OrbbecDataError("At least one video path is required")
    for path in paths:
        if not path.is_file():
            raise OrbbecDataError(f"Video file does not exist: '{path}'")
    return paths


def _selected_indices(frame_indices: Iterable[int]) -> tuple[int, ...]:
    indices: list[int] = []
    for position, value in enumerate(frame_indices):
        try:
            index = operator.index(value)
        except TypeError as exc:
            raise TypeError(
                f"Frame index at position {position} is not an integer: {value!r}"
            ) from exc
        if index < 0:
            raise ValueError(f"Frame index at position {position} is negative: {index}")
        if indices and index <= indices[-1]:
            raise ValueError("Selected frame indices must be strictly increasing")
        indices.append(index)
    return tuple(indices)


def _validate_pixel_format(pixel_format: str) -> PixelFormat:
    if not isinstance(pixel_format, str):
        raise TypeError(f"pixel_format must be a string, got {type(pixel_format).__name__}")
    if pixel_format not in _SUPPORTED_PIXEL_FORMATS:
        supported = ", ".join(repr(value) for value in _SUPPORTED_PIXEL_FORMATS)
        raise ValueError(f"Unsupported pixel_format {pixel_format!r}; expected one of: {supported}")
    return pixel_format


def decode_selected_frames(
    video_paths: str | Path | Sequence[str | Path],
    frame_indices: Iterable[int],
    pixel_format: PixelFormat = "gray",
) -> Iterator[np.ndarray]:
    """Stream-decode selected global frame indices as gray or RGB arrays.

    Multiple video parts are treated as one concatenated stream.  Decoding stops
    immediately after the last selected frame instead of materialising a whole
    video in memory.
    """

    pixel_format = _validate_pixel_format(pixel_format)
    paths = _video_paths(video_paths)
    indices = _selected_indices(frame_indices)
    if not indices:
        return

    try:
        import av
    except ImportError as exc:  # pragma: no cover - exercised only in broken environments
        raise OrbbecDataError(
            "PyAV is required to decode Orbbec videos; install the project with 'uv sync'"
        ) from exc

    target_position = 0
    global_index = 0
    for path in paths:
        container: Any = None
        try:
            container = av.open(str(path))
            video_streams = container.streams.video
            if not video_streams:
                raise OrbbecDataError(f"Video '{path}' contains no video stream")
            for frame in container.decode(video_streams[0]):
                if global_index == indices[target_position]:
                    image = np.asarray(frame.to_ndarray(format=pixel_format))
                    if pixel_format == "gray":
                        if image.ndim == 3 and image.shape[0] == 1:
                            image = image[0]
                        if image.ndim == 3 and image.shape[-1] == 1:
                            image = image[..., 0]
                        expected_shape = image.ndim == 2
                        shape_description = "grayscale HxW"
                    else:
                        expected_shape = image.ndim == 3 and image.shape[-1] == 3
                        shape_description = "RGB HxWx3"
                    if not expected_shape:
                        raise OrbbecDataError(
                            f"Decoded frame {global_index} from '{path}' has unexpected "
                            f"{pixel_format} shape {image.shape}; expected {shape_description}"
                        )
                    if image.dtype != np.uint8:
                        image = image.astype(np.uint8, copy=False)
                    yield np.ascontiguousarray(image)
                    target_position += 1
                    if target_position == len(indices):
                        return
                global_index += 1
        except OrbbecDataError:
            raise
        except Exception as exc:
            raise OrbbecDataError(
                f"Failed while decoding video '{path}' near global frame {global_index}: {exc}"
            ) from exc
        finally:
            if container is not None:
                container.close()

    next_index = indices[target_position]
    joined_paths = ", ".join(str(path) for path in paths)
    raise OrbbecDataError(
        f"Video stream(s) [{joined_paths}] ended after {global_index} frames, "
        f"before requested frame index {next_index}"
    )


def iter_stereo_frames(
    left_video_paths: str | Path | Sequence[str | Path],
    right_video_paths: str | Path | Sequence[str | Path],
    pairs: Sequence[TimestampPair],
    pixel_format: PixelFormat = "gray",
) -> Iterator[StereoFrame]:
    """Decode synchronized left/right frames in one forward pass per stream."""

    pixel_format = _validate_pixel_format(pixel_format)
    pair_items = tuple(pairs)
    left_decoder = decode_selected_frames(
        left_video_paths,
        (pair.left_index for pair in pair_items),
        pixel_format=pixel_format,
    )
    right_decoder = decode_selected_frames(
        right_video_paths,
        (pair.right_index for pair in pair_items),
        pixel_format=pixel_format,
    )
    try:
        for pair in pair_items:
            try:
                left = next(left_decoder)
            except StopIteration as exc:
                raise OrbbecDataError(
                    f"Left video did not yield paired frame index {pair.left_index}"
                ) from exc
            try:
                right = next(right_decoder)
            except StopIteration as exc:
                raise OrbbecDataError(
                    f"Right video did not yield paired frame index {pair.right_index}"
                ) from exc
            yield StereoFrame(pair=pair, left=left, right=right)
    finally:
        left_decoder.close()
        right_decoder.close()


def _load_timestamp_parts(paths: Sequence[Path]) -> np.ndarray:
    parts = [load_timestamps(path) for path in paths]
    if len(parts) == 1:
        return parts[0]
    combined = np.concatenate(parts).astype(np.int64, copy=False)
    if np.any(combined[1:] < combined[:-1]):
        raise OrbbecDataError(
            "Timestamp values decrease across video-part boundaries: "
            + ", ".join(str(path) for path in paths)
        )
    return combined


@dataclass(frozen=True)
class OrbbecSession:
    """Validated metadata and synchronized frame indices for one recording."""

    files: OrbbecSessionFiles
    camera_models: StereoCameraModels
    left_timestamps_us: np.ndarray
    right_timestamps_us: np.ndarray
    pairs: tuple[TimestampPair, ...]
    max_delta_us: int = DEFAULT_MAX_PAIR_DELTA_US

    @classmethod
    def from_directory(
        cls,
        session_directory: str | Path,
        max_delta_us: int = DEFAULT_MAX_PAIR_DELTA_US,
    ) -> OrbbecSession:
        files = discover_session_files(session_directory)
        left_timestamps = _load_timestamp_parts(files.left_timestamp_csvs)
        right_timestamps = _load_timestamp_parts(files.right_timestamp_csvs)
        pairs = pair_timestamps(left_timestamps, right_timestamps, max_delta_us)
        if not pairs:
            raise _session_error(
                files.directory,
                f"no left/right timestamp pairs are within {max_delta_us} us",
            )
        camera_models = load_camera_models(files.calibration_yaml)
        return cls(
            files=files,
            camera_models=camera_models,
            left_timestamps_us=left_timestamps,
            right_timestamps_us=right_timestamps,
            pairs=pairs,
            max_delta_us=max_delta_us,
        )

    @property
    def left_camera(self) -> Fisheye62CameraModel:
        return self.camera_models.left

    @property
    def right_camera(self) -> Fisheye62CameraModel:
        return self.camera_models.right

    def iter_stereo_frames(
        self,
        pair_indices: Iterable[int] | None = None,
        pixel_format: PixelFormat = "gray",
    ) -> Iterator[StereoFrame]:
        """Stream all pairs, or an increasing subset, as gray or RGB arrays."""

        pixel_format = _validate_pixel_format(pixel_format)
        if pair_indices is None:
            selected_pairs = self.pairs
        else:
            indices = _selected_indices(pair_indices)
            try:
                selected_pairs = tuple(self.pairs[index] for index in indices)
            except IndexError as exc:
                raise IndexError(
                    f"Pair index is out of range for session with {len(self.pairs)} pairs"
                ) from exc
        return iter_stereo_frames(
            self.files.left_videos,
            self.files.right_videos,
            selected_pairs,
            pixel_format=pixel_format,
        )

    # Concise alias for interactive callers.
    iter_frames = iter_stereo_frames


__all__ = [
    "DEFAULT_MAX_PAIR_DELTA_US",
    "OrbbecDataError",
    "OrbbecSession",
    "OrbbecSessionFiles",
    "PixelFormat",
    "SessionFiles",
    "StereoCameraModels",
    "StereoFrame",
    "TimestampPair",
    "decode_selected_frames",
    "discover_session_files",
    "discover_sessions",
    "iter_stereo_frames",
    "load_camera_models",
    "load_timestamps",
    "pair_timestamps",
]
