"""
Add graded relevance to the retrieval tasks' candidate files.

``relevance`` is on the 0-3 scale of LABELLING.md: 3 for the candidate that contains the query verse,
2 for a negative that tells the same event (an Aland synopsis parallel, in another Gospel) or has nearly
the same wording (a verse at text similarity ``--min-similarity`` or more), and 0 otherwise. Where the
hand labels (``hand_labels.csv``) judge the query verse against the negative's closest verse, their
level replaces the automatic one, up or down. ``evaluate.py`` uses it for nDCG@10. The candidates
themselves do not change.

Run ``measure.py`` first; its ``negatives_<model>.parquet`` holds the flags.

Usage: ``python -m sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.grade
--tasks-dir tasks --negatives fn_out/negatives_bge-base-en-v1.5.parquet --output-dir tasks_graded``
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from sign_bibles_dataset.tasks.text2video.retrieval.build_tasks import TASKS
from sign_bibles_dataset.tasks.text2video.retrieval.evaluate import CONTAINS_VERSE, RELEVANCE
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.compare_models import HAND_LABELS

logger = logging.getLogger(__name__)
FLAGGED, OTHER = 2, 0
# With bge-base-en-v1.5, of 12 hand-checked pairs at 0.85 or more, 7 were level 3 (real false negatives),
# 4 level 2 and 1 level 1; none below 0.80 was level 3 (REPORT.md). Other models put random pairs elsewhere
# on their scale.
DEFAULT_MIN_SIMILARITY = 0.85


def load_hand_levels(path=HAND_LABELS) -> dict[tuple[str, str], int]:
    """(query verse, negative verse) -> the reviewed relevance level, from ``hand_labels.csv``."""
    labels = pd.read_csv(path)
    return {
        (q, n): int(r) for q, n, r in zip(labels["query"], labels["negative_verse"], labels["relevance"], strict=True)
    }


def grade(
    candidates: pd.DataFrame,
    negatives: pd.DataFrame,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    hand_levels: dict[tuple[str, str], int] | None = None,
) -> pd.Series:
    """
    The ``relevance`` of each candidate row, from ``measure.py``'s flags for the negatives.

    ``hand_levels`` maps (query verse, negative verse) to a hand-judged level; it applies to a negative
    whose closest verse (``max_sim_vref``) is that negative verse, and wins over the automatic flags.
    """
    flagged = negatives["aland_vref"].notna() | (negatives["max_sim"] >= min_similarity)
    levels = dict.fromkeys(
        zip(negatives.loc[flagged, "query_id"], negatives.loc[flagged, "candidate_id"], strict=True), FLAGGED
    )
    for row in negatives.itertuples(index=False) if hand_levels else ():
        hand = hand_levels.get((row.vref, row.max_sim_vref))
        if hand is not None:
            levels[row.query_id, row.candidate_id] = hand
    relevance = pd.Series(
        [levels.get(key, OTHER) for key in zip(candidates["query_id"], candidates["candidate_id"], strict=True)],
        index=candidates.index,
        name=RELEVANCE,
    )
    relevance[candidates["relevant"].astype(bool)] = CONTAINS_VERSE
    return relevance


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--tasks-dir", type=Path, required=True, help="build_tasks output directory")
    parser.add_argument("--negatives", type=Path, required=True, help="measure.py's negatives_<model>.parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--no-hand-labels", action="store_true", help="use only the automatic flags")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    negatives = pd.read_parquet(
        args.negatives, columns=["task", "query_id", "candidate_id", "vref", "aland_vref", "max_sim", "max_sim_vref"]
    )
    hand_levels = None if args.no_hand_labels else load_hand_levels()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        candidates = pd.read_csv(args.tasks_dir / f"{task}_ranking_candidates.csv")
        candidates[RELEVANCE] = grade(
            candidates, negatives[negatives["task"] == task], args.min_similarity, hand_levels
        )
        output = args.output_dir / f"{task}_ranking_candidates.csv"
        candidates.to_csv(output, index=False)
        negative = candidates[~candidates["relevant"].astype(bool)]
        graded = negative.groupby("query_id")[RELEVANCE].max().reindex(candidates["query_id"].unique(), fill_value=0)
        logger.info("%s task: %d of %d queries have a negative graded 1 or more -> %s",
                    task, (graded > 0).sum(), len(graded), output)  # fmt: skip


if __name__ == "__main__":
    main()
