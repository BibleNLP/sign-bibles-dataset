"""
Merge the hand-label review sheet's CSV into ``hand_labels.csv``.

The review page ("Copy CSV") gives one row per pair: ``query``, ``negative_verse``,
``proposed_relevance``, ``relevance`` (the reviewer's 0-3 level, empty if they kept the proposal),
``low_information`` (``yes``/``no``) and ``note``. Every pair takes the reviewer's level, or the
proposal where the reviewer left it empty; ``relevance_status`` says which. Notes go to
``relevance_note``. The old A-D columns are kept for the record.

Usage: ``python -m sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.import_review REVIEW_CSV
[--labels hand_labels.csv]``
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.compare_models import HAND_LABELS

logger = logging.getLogger(__name__)
LEVELS = {"0", "1", "2", "3"}
PAIR = ["query", "negative_verse"]
REVIEW_COLUMNS = [*PAIR, "proposed_relevance", "relevance", "low_information", "note"]


def merge_review(labels: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    """``labels`` with ``relevance``, ``low_information``, ``relevance_status`` and ``relevance_note`` set."""
    missing = set(REVIEW_COLUMNS) - set(review.columns)
    if missing:
        raise ValueError(f"Review CSV lacks columns {sorted(missing)}")
    if review.duplicated(PAIR).any():
        raise ValueError("Review CSV lists a pair twice")
    keys = list(zip(labels["query"], labels["negative_verse"], strict=True))
    by_pair = review.set_index(PAIR)
    if set(keys) != set(by_pair.index):
        raise ValueError(
            f"Review CSV pairs differ from hand_labels.csv: {len(set(keys) ^ set(by_pair.index))} not in both"
        )
    rows = by_pair.loc[keys]
    chosen = rows["relevance"].str.strip()
    proposed = rows["proposed_relevance"].str.strip()
    level = chosen.where(chosen != "", proposed)
    bad = sorted(set(level) - LEVELS)
    if bad:
        raise ValueError(f"Relevance levels must be 0-3, got {bad}")
    low = rows["low_information"].str.strip().str.lower()
    if not set(low) <= {"yes", "no"}:
        raise ValueError("low_information must be yes or no")

    merged = labels.copy()
    merged["relevance"] = level.to_numpy()
    merged["low_information"] = low.to_numpy()
    merged["relevance_status"] = ["reviewed" if c else "proposed" for c in (chosen != "").to_numpy()]
    merged["relevance_note"] = rows["note"].to_numpy()
    return merged


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("review_csv", type=Path)
    parser.add_argument("--labels", type=Path, default=Path(str(HAND_LABELS)), help="hand_labels.csv to update")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    labels = pd.read_csv(args.labels, dtype=str, keep_default_na=False)
    review = pd.read_csv(args.review_csv, dtype=str, keep_default_na=False)
    merged = merge_review(labels, review)
    merged.to_csv(args.labels, index=False, lineterminator="\n")
    reviewed = int((merged["relevance_status"] == "reviewed").sum())
    changed = int((merged["relevance"] != labels.get("relevance", merged["relevance"])).sum())
    logger.info("%s: %d of %d pairs reviewed, %d levels changed", args.labels, reviewed, len(merged), changed)


if __name__ == "__main__":
    main()
