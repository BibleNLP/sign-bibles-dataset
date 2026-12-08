"""Tests for the non-square-pixel (sample aspect ratio) report, issue #45."""

import csv
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from sign_bibles_dataset.data_analysis.check_sample_aspect_ratio import (
    ProbeError,
    VideoGeometry,
    find_videos,
    main,
    parse_sample_aspect_ratio,
    probe_video,
    scan,
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)


def make_video(path: Path, size: str, sar: str | None) -> Path:
    """Write a short test video. ``sar`` like "4/3" is stored in the stream; None leaves 1:1."""
    video_filter = ["-vf", f"setsar={sar}"] if sar else []
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10:duration=0.5"]
    command += [*video_filter, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, check=True)
    return path


@pytest.fixture(scope="module")
def videos(tmp_path_factory) -> Path:
    """A folder with one anamorphic video (the CBS-099-anp-3 shape, scaled down) and one square one."""
    folder = tmp_path_factory.mktemp("videos")
    (folder / "nested").mkdir()
    make_video(folder / "anamorphic.mp4", "144x108", "4/3")
    make_video(folder / "nested" / "square.mp4", "192x108", None)
    (folder / "broken.mp4").write_text("this is not a video", encoding="utf-8")
    (folder / "notes.txt").write_text("ignore me", encoding="utf-8")
    return folder


# --- pure logic ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("4:3", (Fraction(4, 3), True)),
        ("1:1", (Fraction(1), True)),
        ("16:11", (Fraction(16, 11), True)),
        ("8:6", (Fraction(4, 3), True)),
        ("0:1", (Fraction(1), False)),
        ("N/A", (Fraction(1), False)),
        ("", (Fraction(1), False)),
        (None, (Fraction(1), False)),
    ],
)
def test_parse_sample_aspect_ratio(value, expected):
    assert parse_sample_aspect_ratio(value) == expected


def test_parse_sample_aspect_ratio_rejects_garbage():
    with pytest.raises(ValueError, match="Unrecognised"):
        parse_sample_aspect_ratio("wide")


def test_geometry_of_the_issue_45_video():
    geometry = VideoGeometry(1440, 1080, Fraction(4, 3))
    assert not geometry.square_pixels
    assert (geometry.display_width, geometry.display_height) == (1920, 1080)
    assert geometry.x_scale == pytest.approx(4 / 3)
    # An x coordinate at the right edge of the stored frame lands on the right edge of the display frame.
    assert 1440 * geometry.x_scale == pytest.approx(1920)


def test_square_geometry_needs_no_scaling():
    geometry = VideoGeometry(1920, 1080)
    assert geometry.square_pixels
    assert geometry.x_scale == 1.0
    assert geometry.display_width == 1920


# --- against real files ----------------------------------------------------------------


@needs_ffmpeg
def test_probe_reads_stored_size_and_sar(videos):
    geometry = probe_video(videos / "anamorphic.mp4")
    assert (geometry.width, geometry.height) == (144, 108)
    assert geometry.sample_aspect_ratio == Fraction(4, 3)
    assert geometry.sar_declared
    assert geometry.display_width == 192


@needs_ffmpeg
def test_probe_square_video(videos):
    geometry = probe_video(videos / "nested" / "square.mp4")
    assert (geometry.width, geometry.height) == (192, 108)
    assert geometry.square_pixels


@needs_ffmpeg
def test_opencv_ignores_the_sar(videos):
    """The reason this report exists: OpenCV hands back the stored, squeezed frame."""
    cv2 = pytest.importorskip("cv2")
    capture = cv2.VideoCapture(str(videos / "anamorphic.mp4"))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    assert ok
    assert frame.shape[:2] == (108, 144)  # not the 192-wide display frame


@needs_ffmpeg
def test_probe_rejects_a_non_video(videos):
    with pytest.raises(ProbeError):
        probe_video(videos / "broken.mp4")


def test_probe_missing_file(tmp_path):
    if shutil.which("ffprobe") is None:
        pytest.skip("needs ffprobe")
    with pytest.raises(ProbeError):
        probe_video(tmp_path / "missing.mp4")


@needs_ffmpeg
def test_find_videos(videos):
    found = [path.relative_to(videos).as_posix() for path in find_videos(videos)]
    assert found == ["anamorphic.mp4", "broken.mp4", "nested/square.mp4"]
    assert find_videos(videos / "anamorphic.mp4") == [videos / "anamorphic.mp4"]
    assert [path.name for path in find_videos(videos, "*.mp4")] == ["anamorphic.mp4", "broken.mp4"]


def test_find_videos_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_videos(tmp_path / "nowhere")


@needs_ffmpeg
def test_scan_separates_unreadable_files(videos):
    rows, failed = scan(find_videos(videos), progress=False)
    assert [Path(row["path"]).name for row in rows] == ["anamorphic.mp4", "square.mp4"]
    assert [path.name for path in failed] == ["broken.mp4"]
    anamorphic = rows[0]
    assert anamorphic["sample_aspect_ratio"] == "4:3"
    assert anamorphic["x_scale"] == pytest.approx(1.333333)
    assert anamorphic["square_pixels"] is False


@needs_ffmpeg
def test_main_writes_csv_and_flags_unreadable_files(videos, tmp_path):
    output = tmp_path / "report.csv"
    exit_code = main([str(videos), "--output-csv", str(output)])
    assert exit_code == 1  # broken.mp4 could not be probed

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [Path(row["path"]).name for row in rows] == ["anamorphic.mp4", "square.mp4"]
    assert rows[0]["display_width"] == "192"
    assert rows[1]["square_pixels"] == "True"
    assert b"\r\n" not in output.read_bytes()


@needs_ffmpeg
def test_main_only_non_square(videos, tmp_path):
    output = tmp_path / "report.csv"
    assert main([str(videos / "nested"), "--output-csv", str(output), "--only-non-square"]) == 0
    assert output.read_text(encoding="utf-8").splitlines() == [
        "path,width,height,sample_aspect_ratio,sar_declared,display_width,display_height,x_scale,square_pixels"
    ]
