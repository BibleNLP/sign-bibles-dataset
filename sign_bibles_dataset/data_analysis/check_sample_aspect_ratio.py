"""
Report videos whose pixels are not square (sample aspect ratio != 1:1).

Some source videos store fewer columns than they display: ``CBS-099-anp-3`` is
stored as 1440x1080 with a 4:3 sample aspect ratio (SAR) and is meant to be
shown at 1920x1080. OpenCV ignores the SAR and returns the stored 1440x1080
frames, so anything computed from those frames (extracted images, pose
keypoints in pixel coordinates) is squeezed to 3/4 width. See issue #45.

pose-format's ``video_to_pose`` does the same: the ``.pose`` files for these
videos have header width 1440 and squeezed x-coordinates. Reported upstream as
https://github.com/sign-language-processing/pose/issues/244.

For each video this reports the stored size, the SAR, the display size and
``x_scale``: the factor to multiply x coordinates (or frame width) by to get
true proportions.

Usage:
    python check_sample_aspect_ratio.py path/to/videos --output-csv sar_report.csv
"""

import argparse
import csv
import json
import logging
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger(__name__)

FFPROBE_TIMEOUT_SECONDS = 60
CSV_COLUMNS = [
    "path",
    "width",
    "height",
    "sample_aspect_ratio",
    "sar_declared",
    "display_width",
    "display_height",
    "x_scale",
    "square_pixels",
]


class ProbeError(RuntimeError):
    """ffprobe could not read a video stream from the file."""


@dataclass(frozen=True)
class VideoGeometry:
    """Stored size and sample aspect ratio of a video's first video stream."""

    width: int
    height: int
    sample_aspect_ratio: Fraction = Fraction(1)
    sar_declared: bool = True  # False when the file does not state a SAR (treated as 1:1)

    @property
    def square_pixels(self) -> bool:
        return self.sample_aspect_ratio == 1

    @property
    def x_scale(self) -> float:
        """Multiply stored x coordinates by this to get display proportions."""
        return float(self.sample_aspect_ratio)

    @property
    def display_width(self) -> int:
        return round(self.width * self.sample_aspect_ratio)

    @property
    def display_height(self) -> int:
        return self.height


def parse_sample_aspect_ratio(value: str | None) -> tuple[Fraction, bool]:
    """
    Parse ffprobe's ``sample_aspect_ratio`` ("4:3", "1:1", "0:1", "N/A" or missing).

    Returns (ratio, declared). An absent or undefined ratio is 1:1, not declared.
    """
    if not value or value == "N/A":
        return Fraction(1), False
    numerator, _, denominator = value.partition(":")
    try:
        numerator, denominator = int(numerator), int(denominator or 1)
    except ValueError as error:
        raise ValueError(f"Unrecognised sample aspect ratio: {value!r}") from error
    if numerator <= 0 or denominator <= 0:
        return Fraction(1), False
    return Fraction(numerator, denominator), True


def probe_video(path: Path) -> VideoGeometry:
    """Read the geometry of the first video stream with ffprobe."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,sample_aspect_ratio",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=FFPROBE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as error:
        raise ProbeError(f"ffprobe timed out on {path}") from error
    if result.returncode != 0:
        raise ProbeError(f"ffprobe failed on {path}: {result.stderr.strip()}")

    streams = json.loads(result.stdout).get("streams", [])
    if not streams or "width" not in streams[0] or "height" not in streams[0]:
        raise ProbeError(f"No video stream found in {path}")
    stream = streams[0]
    ratio, declared = parse_sample_aspect_ratio(stream.get("sample_aspect_ratio"))
    return VideoGeometry(int(stream["width"]), int(stream["height"]), ratio, declared)


def find_videos(input_path: Path, pattern: str = "**/*.mp4") -> list[Path]:
    """Return the file itself, or every match of ``pattern`` under a directory, sorted."""
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(input_path)
    return sorted(path for path in input_path.glob(pattern) if path.is_file())


def report_row(path: Path, geometry: VideoGeometry) -> dict[str, object]:
    row = asdict(geometry)
    ratio = geometry.sample_aspect_ratio
    row.update(
        path=str(path),
        sample_aspect_ratio=f"{ratio.numerator}:{ratio.denominator}",
        display_width=geometry.display_width,
        display_height=geometry.display_height,
        x_scale=round(geometry.x_scale, 6),
        square_pixels=geometry.square_pixels,
    )
    return {column: row[column] for column in CSV_COLUMNS}


def scan(videos: Iterable[Path], progress: bool = True) -> tuple[list[dict[str, object]], list[Path]]:
    """Probe each video. Returns (report rows, files that could not be probed)."""
    rows, failed = [], []
    for path in tqdm(list(videos), desc="Probing videos", unit="video", disable=not progress):
        try:
            rows.append(report_row(path, probe_video(path)))
        except ProbeError as error:
            logger.warning("%s", error)
            failed.append(path)
    return rows, failed


def write_csv(rows: Sequence[dict[str, object]], output_csv: Path) -> None:
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report videos with non-square pixels (SAR != 1:1)")
    parser.add_argument("input", type=Path, help="A video file or a directory to search")
    parser.add_argument("--glob", default="**/*.mp4", help="Pattern for videos inside a directory (default: **/*.mp4)")
    parser.add_argument("--output-csv", type=Path, help="Write the full report here")
    parser.add_argument("--only-non-square", action="store_true", help="Leave square-pixel videos out of the CSV")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    videos = find_videos(args.input, args.glob)
    rows, failed = scan(videos)
    non_square = [row for row in rows if not row["square_pixels"]]

    logger.info("%d videos probed, %d with non-square pixels, %d unreadable", len(rows), len(non_square), len(failed))
    for row in non_square:
        logger.info(
            "%s: stored %dx%d, SAR %s, display %dx%d, x_scale %.4f",
            row["path"],
            row["width"],
            row["height"],
            row["sample_aspect_ratio"],
            row["display_width"],
            row["display_height"],
            row["x_scale"],
        )

    if args.output_csv:
        write_csv(non_square if args.only_non_square else rows, args.output_csv)
        logger.info("Wrote %s", args.output_csv.resolve())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
