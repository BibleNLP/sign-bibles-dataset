"""
Patch the live README.md of the bible-nlp/sign-bibles dataset without re-uploading shards.

Regenerating the card with ``upload_to_huggingface.py`` needs every shard locally. This script
instead downloads the current README.md from the Hub, applies the same fixes as
``build_dataset_card.py`` (idempotently), writes the result and a diff for review, and with
``--upload`` pushes only README.md.

Example:
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.update_dataset_card
    python -m sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.update_dataset_card --upload

"""

import argparse
import difflib
import logging
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.build_dataset_card import EXTRA_SECTIONS

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "bible-nlp/sign-bibles"
SECTIONS_ANCHOR = "## License and Attribution"
SECTIONS_MARKER = "## Known Issues"


class CardPatchError(ValueError):
    """Raised when the card does not look like the generated card this script expects."""


@dataclass(frozen=True)
class Replacement:
    """One exact-text replacement; ``applied_marker`` is present only once it has been applied."""

    description: str
    old: str
    new: str
    applied_marker: str


REPLACEMENTS: tuple[Replacement, ...] = (
    Replacement(
        description="remove stale 'still being generated' banner",
        old="**This dataset is still being generated and currently includes only test files**\n\n",
        new="",
        applied_marker="",
    ),
    Replacement(
        description="remove orphaned 'Usage (In Progress, untested)' header and code fence",
        old="## Usage (In Progress, untested)\n\n```python\n\n## Usage (Tested on Linux)",
        new="## Usage (Tested on Linux)",
        applied_marker="## Usage (Tested on Linux)\n\nRequires installing",
    ),
    Replacement(
        description="guard DWPose access in the usage example",
        old=(
            "        # DWPose\n"
            '        dwpose = sample["pose-dwpose.npz"]\n'
            '        print("DWPose Format")\n'
            '        print(type(dwpose))  # dictionary with "frames" as the key, sometimes also "confidences"\n'
        ),
        new=(
            "        # DWPose (not present for every sample)\n"
            '        if "pose-dwpose.npz" in sample:\n'
            '            dwpose = sample["pose-dwpose.npz"]\n'
            '            print("DWPose Format")\n'
            '            print(type(dwpose))  # dictionary with "frames" as the key, sometimes also "confidences"\n'
        ),
        applied_marker="# DWPose (not present for every sample)",
    ),
    Replacement(
        description="use an existing config ('ase') as the usage example default",
        old='default="ase_small",\n        help="Language subset to download (default: ase_small)",',
        new='default="ase",\n        help="Language subset to download (default: ase)",',
        applied_marker='help="Language subset to download (default: ase)"',
    ),
)


def _apply_replacement(text: str, replacement: Replacement) -> str:
    occurrences = text.count(replacement.old)
    if occurrences == 1:
        logger.info("Applied: %s", replacement.description)
        return text.replace(replacement.old, replacement.new)
    if occurrences > 1:
        raise CardPatchError(f"Found {occurrences} matches, expected 1: {replacement.description}")
    already_applied = (
        replacement.applied_marker in text if replacement.applied_marker else replacement.old.strip() not in text
    )
    if already_applied:
        logger.info("Already applied: %s", replacement.description)
        return text
    raise CardPatchError(f"Could not find the text to change: {replacement.description}")


def _insert_extra_sections(text: str) -> str:
    if SECTIONS_MARKER in text:
        logger.info("Already applied: Known Issues / Gloss Annotations / Citation sections")
        return text
    anchor_count = text.count(SECTIONS_ANCHOR)
    if anchor_count != 1:
        raise CardPatchError(f"Expected exactly one '{SECTIONS_ANCHOR}' heading, found {anchor_count}")
    logger.info("Applied: insert Known Issues / Gloss Annotations / Citation sections")
    return text.replace(SECTIONS_ANCHOR, f"{EXTRA_SECTIONS}\n{SECTIONS_ANCHOR}")


def patch_card(text: str) -> str:
    """Return the card with all fixes applied. Safe to run on an already-patched card."""
    for replacement in REPLACEMENTS:
        text = _apply_replacement(text, replacement)
    return _insert_extra_sections(text)


def _write_diff(before: str, after: str, diff_path: Path) -> int:
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="README.md (Hub)",
            tofile="README.md (patched)",
        )
    )
    diff_path.write_text("".join(diff_lines), encoding="utf-8")
    return len(diff_lines)


def main() -> None:
    """Download, patch, and optionally upload the dataset card."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help=f"Dataset repo (default: {DEFAULT_REPO_ID})")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Patch this local README instead of downloading the current one from the Hub",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("README.patched.md"),
        help="Where to write the patched card (a .diff is written next to it)",
    )
    parser.add_argument("--upload", action="store_true", help="Upload the patched card as README.md")
    parser.add_argument("--token", default=None, help="HF token (default: cached login or HF_TOKEN)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.input is None:
        input_path = Path(
            hf_hub_download(repo_id=args.repo_id, filename="README.md", repo_type="dataset", token=args.token)
        )
        logger.info("Downloaded current card from %s", args.repo_id)
    else:
        input_path = args.input

    before = input_path.read_text(encoding="utf-8")
    after = patch_card(before)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(after, encoding="utf-8")
    diff_path = args.output.with_suffix(".diff")
    diff_line_count = _write_diff(before, after, diff_path)
    logger.info("Wrote %s and %s (%d diff lines)", args.output.resolve(), diff_path.resolve(), diff_line_count)

    if after == before:
        logger.info("Card is already up to date; nothing to upload")
        return

    if args.upload:
        commit = HfApi(token=args.token).upload_file(
            path_or_fileobj=str(args.output),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message="Update dataset card: remove stale banner, fix usage, add known issues, glosses, citation",
        )
        logger.info("Uploaded README.md: %s", commit)
    else:
        logger.info("Review the diff, then rerun with --upload to push README.md only")


if __name__ == "__main__":
    main()
