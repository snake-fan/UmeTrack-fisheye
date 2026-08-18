from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lib.common.camera import Fisheye62CameraModel
from lib.orbbec_data import (
    OrbbecDataError,
    OrbbecSession,
    StereoFrame,
    TimestampPair,
    decode_selected_frames,
    discover_session_files,
    discover_sessions,
    iter_stereo_frames,
    load_camera_models,
    load_timestamps,
    pair_timestamps,
)


def _camera_entry(
    camera_id: str,
    name: str,
    rotation: list[list[float]] | None = None,
    translation: list[float] | None = None,
) -> dict:
    if rotation is None:
        rotation = np.eye(3).tolist()
    if translation is None:
        translation = [0.0, 0.0, 0.0]
    return {
        "id": camera_id,
        "name": name,
        "distortion_model": "KB",
        "image_width": 1600,
        "image_height": 1300,
        "intrinsics": {"fx": 500.0, "fy": 501.0, "cx": 800.0, "cy": 650.0},
        "distortion": {
            "k1": 0.1,
            "k2": 0.2,
            "k3": 0.3,
            "k4": 0.4,
            "p1": 0.5,
            "p2": 0.6,
            "k5": 0.7,
            "k6": 0.8,
        },
        "extrinsics": {"rotation": rotation, "translation": translation},
    }


def _write_calibration(path: Path) -> dict:
    right_rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    content = {
        "calibration_info": {"reference_camera": "cam_0"},
        "cameras": [
            _camera_entry("cam_0", "IR_L"),
            _camera_entry("cam_1", "IR_R", right_rotation, [-120.0, -2.0, 3.0]),
        ],
    }
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return content


def _make_session_files(session: Path, parts: tuple[int, ...] = (1,)) -> None:
    session.mkdir(parents=True)
    prefix = "recording"
    _write_calibration(session / f"{prefix}_calibration_camera.yaml")
    for part in parts:
        part_name = f"part{part:04d}"
        for side in ("left", "right"):
            stem = f"{prefix}_camera_{side}_{part_name}"
            (session / f"{stem}.mp4").touch()
            (session / f"{stem}_pts.csv").write_text(
                "timestamp_us\n100000\n133333\n166666\n", encoding="utf-8"
            )


def test_discover_session_files_orders_parts_and_exposes_common_aliases(tmp_path: Path) -> None:
    session = tmp_path / "session_b"
    _make_session_files(session, parts=(2, 1))

    files = discover_session_files(session)

    assert files.directory == session.resolve()
    assert [path.name for path in files.left_videos] == [
        "recording_camera_left_part0001.mp4",
        "recording_camera_left_part0002.mp4",
    ]
    assert files.left_video_path == files.left_videos[0]
    assert files.right_timestamp_csv == files.right_timestamp_csvs[0]
    assert files.calibration_yaml.name == "recording_calibration_camera.yaml"


def test_discover_sessions_is_sorted_and_rejects_partial_candidates(tmp_path: Path) -> None:
    _make_session_files(tmp_path / "z_session")
    _make_session_files(tmp_path / "a_session")

    sessions = discover_sessions(tmp_path)

    assert [session.name for session in sessions] == ["a_session", "z_session"]

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "broken_calibration_camera.yaml").touch()
    with pytest.raises(OrbbecDataError, match="missing.*camera_left"):
        discover_sessions(tmp_path)


def test_discover_session_files_reports_mismatched_parts(tmp_path: Path) -> None:
    session = tmp_path / "session"
    _make_session_files(session)
    (session / "recording_camera_right_part0002.mp4").touch()
    (session / "recording_camera_right_part0002_pts.csv").touch()

    with pytest.raises(OrbbecDataError, match="part numbers do not match"):
        discover_session_files(session)


def test_load_timestamps_preserves_large_integer_precision(tmp_path: Path) -> None:
    path = tmp_path / "timestamps.csv"
    values = [9_007_199_254_740_993, 9_007_199_254_741_001]
    path.write_text("timestamp_us\n" + "\n".join(map(str, values)) + "\n", encoding="utf-8")

    timestamps = load_timestamps(path)

    assert timestamps.dtype == np.int64
    np.testing.assert_array_equal(timestamps, np.asarray(values, dtype=np.int64))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("timestamp_us\n", "contains no timestamp rows"),
        ("pts\n123\n", "missing required 'timestamp_us'"),
        ("timestamp_us\nabc\n", "non-integer timestamp_us"),
        ("timestamp_us\n2\n1\n", "not sorted"),
    ],
)
def test_load_timestamps_reports_bad_csv(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(OrbbecDataError, match=message):
        load_timestamps(path)


def test_pair_timestamps_is_one_to_one_nearest_and_uses_inclusive_5ms() -> None:
    left = np.asarray([0, 10_000, 20_000, 30_000], dtype=np.int64)
    right = np.asarray([5_000, 10_001, 20_100, 35_001], dtype=np.int64)

    pairs = pair_timestamps(left, right)

    # The first two left frames compete for right[0]/right[1].  The global,
    # monotonic assignment keeps both and minimizes total skew.
    assert [(pair.left_index, pair.right_index) for pair in pairs] == [
        (0, 0),
        (1, 1),
        (2, 2),
    ]
    assert pairs[0].skew_us == 5_000
    assert pairs[0].abs_skew_us == 5_000
    assert pairs[0].timestamp_us == np.int64(2_500)
    assert all(abs(pair.skew_us) <= 5_000 for pair in pairs)
    assert len({pair.left_index for pair in pairs}) == len(pairs)
    assert len({pair.right_index for pair in pairs}) == len(pairs)


def test_pair_timestamps_gives_a_contested_frame_to_the_closest_timestamp() -> None:
    pairs = pair_timestamps(
        np.asarray([0, 1], dtype=np.int64),
        np.asarray([1], dtype=np.int64),
    )

    assert [(pair.left_index, pair.right_index, pair.skew_us) for pair in pairs] == [(1, 0, 0)]


def test_pair_timestamps_rejects_unsorted_or_noninteger_values() -> None:
    with pytest.raises(ValueError, match="sorted"):
        pair_timestamps(np.asarray([2, 1]), np.asarray([1, 2]))
    with pytest.raises(TypeError, match="integers"):
        pair_timestamps(np.asarray([1.0]), np.asarray([1]))
    with pytest.raises(ValueError, match="outside int64 range"):
        pair_timestamps(np.asarray([2**63], dtype=np.uint64), np.asarray([1]))


def test_load_camera_models_maps_coefficients_and_inverts_mm_extrinsics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calibration.yaml"
    content = _write_calibration(path)
    reference_to_right = np.eye(4)
    reference_to_right[:3, :3] = np.asarray(content["cameras"][1]["extrinsics"]["rotation"])
    reference_to_right[:3, 3] = content["cameras"][1]["extrinsics"]["translation"]

    cameras = load_camera_models(path)

    assert isinstance(cameras.left, Fisheye62CameraModel)
    assert isinstance(cameras.right, Fisheye62CameraModel)
    assert cameras.left.width == 1600
    assert cameras.left.height == 1300
    assert cameras.left.f == (500.0, 501.0)
    assert cameras.left.c == (800.0, 650.0)
    assert tuple(cameras.left.distort) == pytest.approx((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8))
    np.testing.assert_allclose(cameras.left.camera_to_world_xf, np.eye(4))
    np.testing.assert_allclose(cameras.right.camera_to_world_xf, np.linalg.inv(reference_to_right))
    # No metre conversion: the inverse baseline remains on the order of 120 mm.
    assert np.linalg.norm(cameras.right.camera_to_world_xf[:3, 3]) > 100.0


def test_load_camera_models_accepts_nested_reference_to_camera(tmp_path: Path) -> None:
    path = tmp_path / "calibration.yaml"
    content = _write_calibration(path)
    for camera in content["cameras"]:
        camera["extrinsics"] = {"reference_to_camera": camera["extrinsics"]}
    path.write_text(yaml.safe_dump(content), encoding="utf-8")

    cameras = load_camera_models(path)

    assert cameras.left.camera_to_world_xf.shape == (4, 4)
    assert cameras.right.camera_to_world_xf.shape == (4, 4)


class _FakeFrame:
    def __init__(self, value: int) -> None:
        self.value = value

    def to_ndarray(self, format: str) -> np.ndarray:
        if format == "gray":
            return np.full((2, 3), self.value, dtype=np.uint8)
        if format == "rgb24":
            # Return a strided view to exercise the contiguous-array contract.
            storage = np.empty((2, 6, 3), dtype=np.uint8)
            storage[..., 0] = self.value
            storage[..., 1] = self.value + 1
            storage[..., 2] = self.value + 2
            return storage[:, ::2, :]
        raise AssertionError(f"unexpected pixel format: {format}")


class _FakeContainer:
    def __init__(self, values: list[int], decoded: list[int]) -> None:
        self.values = values
        self.decoded = decoded
        self.streams = SimpleNamespace(video=[object()])
        self.closed = False

    def decode(self, stream: object):
        assert stream is self.streams.video[0]
        for value in self.values:
            self.decoded.append(value)
            yield _FakeFrame(value)

    def close(self) -> None:
        self.closed = True


def _install_fake_av(
    monkeypatch: pytest.MonkeyPatch, values_by_path: dict[str, list[int]]
) -> tuple[list[_FakeContainer], list[int]]:
    containers: list[_FakeContainer] = []
    decoded: list[int] = []

    def open_video(path: str) -> _FakeContainer:
        container = _FakeContainer(values_by_path[Path(path).name], decoded)
        containers.append(container)
        return container

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_video))
    return containers, decoded


def test_decode_selected_frames_streams_to_last_index_and_returns_gray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "left.mp4"
    video.touch()
    containers, decoded = _install_fake_av(monkeypatch, {video.name: [0, 1, 2, 3, 4, 5]})

    frames = list(decode_selected_frames(video, [1, 3]))

    assert [int(frame[0, 0]) for frame in frames] == [1, 3]
    assert all(frame.shape == (2, 3) for frame in frames)
    assert all(frame.dtype == np.uint8 for frame in frames)
    assert decoded == [0, 1, 2, 3]
    assert containers[0].closed


def test_decode_selected_frames_reports_truncated_video_and_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "short.mp4"
    video.touch()
    containers, _ = _install_fake_av(monkeypatch, {video.name: [0, 1]})

    with pytest.raises(OrbbecDataError, match="ended after 2 frames.*frame index 3"):
        list(decode_selected_frames(video, [3]))
    assert containers[0].closed


def test_decode_selected_frames_returns_contiguous_rgb24(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "rgb.mp4"
    video.touch()
    containers, decoded = _install_fake_av(monkeypatch, {video.name: [4, 7, 9]})

    frames = list(decode_selected_frames(video, [1], pixel_format="rgb24"))

    assert len(frames) == 1
    assert frames[0].shape == (2, 3, 3)
    assert frames[0].dtype == np.uint8
    assert frames[0].flags.c_contiguous
    np.testing.assert_array_equal(frames[0][0, 0], np.asarray([7, 8, 9]))
    assert decoded == [4, 7]
    assert containers[0].closed


@pytest.mark.parametrize("pixel_format", ["RGB24", "bgr24", "", "gray "])
def test_decode_selected_frames_rejects_unsupported_pixel_format(
    tmp_path: Path, pixel_format: str
) -> None:
    video = tmp_path / "left.mp4"
    video.touch()

    with pytest.raises(ValueError, match="Unsupported pixel_format"):
        list(decode_selected_frames(video, [], pixel_format=pixel_format))


def test_decode_selected_frames_rejects_non_string_pixel_format(tmp_path: Path) -> None:
    video = tmp_path / "left.mp4"
    video.touch()

    with pytest.raises(TypeError, match="pixel_format must be a string"):
        list(decode_selected_frames(video, [], pixel_format=1))  # type: ignore[arg-type]


def test_iter_stereo_frames_decodes_both_streams_with_pair_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left_video = tmp_path / "left.mp4"
    right_video = tmp_path / "right.mp4"
    left_video.touch()
    right_video.touch()
    containers, _ = _install_fake_av(
        monkeypatch,
        {
            left_video.name: [10, 11, 12, 13, 14],
            right_video.name: [20, 21, 22, 23],
        },
    )
    pairs = (
        TimestampPair(1, 0, np.int64(100), np.int64(101), 1),
        TimestampPair(3, 2, np.int64(200), np.int64(199), -1),
    )

    frames = list(iter_stereo_frames(left_video, right_video, pairs))

    assert all(isinstance(frame, StereoFrame) for frame in frames)
    assert [frame.pair for frame in frames] == list(pairs)
    assert [int(frame.left[0, 0]) for frame in frames] == [11, 13]
    assert [int(frame.right[0, 0]) for frame in frames] == [20, 22]
    assert all(container.closed for container in containers)


def test_iter_stereo_frames_forwards_rgb24_to_both_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left_video = tmp_path / "left.mp4"
    right_video = tmp_path / "right.mp4"
    left_video.touch()
    right_video.touch()
    containers, _ = _install_fake_av(
        monkeypatch,
        {left_video.name: [10, 11], right_video.name: [20, 21]},
    )
    pair = TimestampPair(1, 0, np.int64(100), np.int64(101), 1)

    frames = list(
        iter_stereo_frames(
            left_video,
            right_video,
            (pair,),
            pixel_format="rgb24",
        )
    )

    assert frames[0].left.shape == (2, 3, 3)
    assert frames[0].right.shape == (2, 3, 3)
    np.testing.assert_array_equal(frames[0].left[0, 0], np.asarray([11, 12, 13]))
    np.testing.assert_array_equal(frames[0].right[0, 0], np.asarray([20, 21, 22]))
    assert frames[0].left.flags.c_contiguous
    assert frames[0].right.flags.c_contiguous
    assert all(container.closed for container in containers)


def test_orbbec_session_builds_pairs_and_supports_pair_subset(tmp_path: Path) -> None:
    session_path = tmp_path / "session"
    _make_session_files(session_path)

    session = OrbbecSession.from_directory(session_path)

    assert session.files.directory == session_path.resolve()
    assert len(session.pairs) == 3
    assert session.left_timestamps_us.dtype == np.int64
    assert session.right_timestamps_us.dtype == np.int64
    assert session.left_camera is session.camera_models.left
    assert session.right_camera is session.camera_models.right


def test_orbbec_session_iter_stereo_frames_forwards_pixel_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_path = tmp_path / "session"
    _make_session_files(session_path)
    session = OrbbecSession.from_directory(session_path)
    values_by_path = {
        session.files.left_video_path.name: [10, 11, 12],
        session.files.right_video_path.name: [20, 21, 22],
    }
    _install_fake_av(monkeypatch, values_by_path)

    frames = list(session.iter_stereo_frames([1], pixel_format="rgb24"))

    assert len(frames) == 1
    assert frames[0].pair == session.pairs[1]
    assert frames[0].left.shape == (2, 3, 3)
    assert frames[0].right.shape == (2, 3, 3)


def test_iter_stereo_frames_apis_reject_invalid_pixel_format(tmp_path: Path) -> None:
    session_path = tmp_path / "session"
    _make_session_files(session_path)
    session = OrbbecSession.from_directory(session_path)

    with pytest.raises(ValueError, match="Unsupported pixel_format"):
        list(
            iter_stereo_frames(
                session.files.left_videos,
                session.files.right_videos,
                (),
                pixel_format="rgba",
            )
        )
    with pytest.raises(ValueError, match="Unsupported pixel_format"):
        session.iter_stereo_frames(pixel_format="rgba")


def test_orbbec_session_reports_empty_timestamp_sidecar(tmp_path: Path) -> None:
    session_path = tmp_path / "empty_session"
    _make_session_files(session_path)
    left_csv = session_path / "recording_camera_left_part0001_pts.csv"
    left_csv.write_text("timestamp_us\n", encoding="utf-8")

    with pytest.raises(OrbbecDataError, match="contains no timestamp rows"):
        OrbbecSession.from_directory(session_path)


def test_orbbec_session_reports_when_no_frames_synchronize(tmp_path: Path) -> None:
    session_path = tmp_path / "unsynchronized"
    _make_session_files(session_path)
    right_csv = session_path / "recording_camera_right_part0001_pts.csv"
    right_csv.write_text("timestamp_us\n200000\n233333\n266666\n", encoding="utf-8")

    with pytest.raises(OrbbecDataError, match="no left/right timestamp pairs"):
        OrbbecSession.from_directory(session_path)
