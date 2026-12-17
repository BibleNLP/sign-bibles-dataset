"""
Guard against truncating the frame rate of videos derived from a source video.

``int(cap.get(cv2.CAP_PROP_FPS))`` turns 29.97 fps into 29 fps. A pose or mask
video written at that rate has the same frames but runs 3.3% longer than its
source (300 frames: 10.01 s -> 10.34 s), so the two drift apart.

The writers need pose models to run, so this checks the source instead.
"""

import re
from pathlib import Path

PACKAGE = Path(__file__).parent.parent / "sign_bibles_dataset"
TRUNCATED_FPS = re.compile(r"int\(\s*\w+\.get\(\s*cv2\.CAP_PROP_FPS\s*\)\s*\)")


def test_frame_rate_is_not_truncated_to_an_integer():
    offenders = [
        f"{path.relative_to(PACKAGE.parent)}:{number}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if TRUNCATED_FPS.search(line)
    ]
    assert not offenders, f"Frame rate truncated with int() at: {', '.join(offenders)}"
