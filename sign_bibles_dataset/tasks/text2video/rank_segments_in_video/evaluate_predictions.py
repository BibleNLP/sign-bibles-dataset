"""
Evaluate ranked segment predictions against ground truth.

A query is a (video_id, query_text) pair: ``seg_idx`` restarts at 0 in every
video, so the query text alone does not identify which segments are relevant.

Metrics are computed directly from the ranked lists, one value per query,
then averaged over every query in the ground truth:

* ``precision_at_k``: relevant segments in the top k, divided by k.
* ``recall_at_k``: relevant segments in the top k, divided by the number of
  relevant segments in the ground truth (not the number that were predicted).
* ``MRR``: 1 / position of the first relevant segment (0 if none was predicted).
* ``MAP``: average precision, normalised by the number of relevant segments
  in the ground truth.
* ``NDCG``: binary gain, log2 discount, over the full predicted list.

A ground-truth query with no predictions scores 0 on every metric. Predictions
for queries that are not in the ground truth are ignored.

These are the standard TREC definitions: per query, the values equal
``trec_eval``'s ``P_k``, ``recall_k``, ``recip_rank``, ``map`` and ``ndcg``, and
averaging over every ground-truth query matches ``trec_eval -c``. The tests
check this against pytrec_eval.
"""

import argparse
import logging
import math
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

QUERY_KEY = ["video_id", "query_text"]
GROUND_TRUTH_COLUMNS = [*QUERY_KEY, "seg_idx"]
PREDICTION_COLUMNS = [*QUERY_KEY, "rank", "seg_idx"]
DEFAULT_KS = (1, 5, 10)

Query = tuple[str, str]


def _require_columns(df: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{what} is missing required column(s): {', '.join(missing)}")


def prepare_references(df: pd.DataFrame) -> dict[Query, set[int]]:
    """Relevant ``seg_idx`` values for each (video_id, query_text)."""
    _require_columns(df, GROUND_TRUTH_COLUMNS, "Ground truth")
    return {query: set(segments) for query, segments in df.groupby(QUERY_KEY)["seg_idx"]}


def prepare_predictions(df: pd.DataFrame) -> dict[Query, list[int]]:
    """
    Predicted ``seg_idx`` values for each query, best first.

    Rows are ordered by ``rank`` (lower is better); rows with equal rank keep
    their order in the file. A segment listed twice for one query is kept at
    its best position only.
    """
    _require_columns(df, PREDICTION_COLUMNS, "Predictions")
    tied = df.duplicated([*QUERY_KEY, "rank"]).groupby([df[column] for column in QUERY_KEY]).any().sum()
    if tied:
        logger.warning("%d queries have tied ranks; ties are broken by row order in the file", tied)

    ordered = df.sort_values("rank", kind="stable")
    repeated = ordered.duplicated([*QUERY_KEY, "seg_idx"])
    if repeated.any():
        logger.warning("Dropping %d repeated (query, seg_idx) prediction rows", repeated.sum())
        ordered = ordered[~repeated]
    return {query: list(segments) for query, segments in ordered.groupby(QUERY_KEY, sort=False)["seg_idx"]}


def load_predictions(pred_path: Path) -> dict[Query, list[int]]:
    """Load a flat prediction CSV: one row per (video_id, query_text, rank, seg_idx)."""
    return prepare_predictions(pd.read_csv(pred_path))


def score_query(ranked: Sequence[int], relevant: set[int], ks: Sequence[int]) -> dict[str, float]:
    """Metrics for one query. ``ranked`` is best first, without repeats."""
    if not relevant:
        raise ValueError("A query needs at least one relevant segment")
    hits = [segment in relevant for segment in ranked]
    hit_positions = [position for position, hit in enumerate(hits, start=1) if hit]

    scores = {}
    for k in ks:
        hits_in_top_k = sum(hits[:k])
        scores[f"precision_at_{k}"] = hits_in_top_k / k
        scores[f"recall_at_{k}"] = hits_in_top_k / len(relevant)

    scores["MRR"] = 1 / hit_positions[0] if hit_positions else 0.0
    scores["MAP"] = sum(hit_number / position for hit_number, position in enumerate(hit_positions, start=1)) / len(
        relevant
    )
    dcg = sum(1 / math.log2(position + 1) for position in hit_positions)
    ideal_dcg = sum(1 / math.log2(position + 1) for position in range(1, len(relevant) + 1))
    scores["NDCG"] = dcg / ideal_dcg
    return scores


def evaluate(
    references: dict[Query, set[int]],
    predictions: dict[Query, list[int]],
    ks: Sequence[int] = DEFAULT_KS,
    progress: bool = False,
) -> pd.DataFrame:
    """One-row DataFrame of metrics averaged over every query in ``references``."""
    if not references:
        raise ValueError("Ground truth contains no queries")

    unknown = predictions.keys() - references.keys()
    if unknown:
        logger.warning("Ignoring predictions for %d queries that are not in the ground truth", len(unknown))
    unanswered = references.keys() - predictions.keys()
    if unanswered:
        logger.warning("%d ground-truth queries have no predictions and score 0", len(unanswered))

    per_query = [
        score_query(predictions.get(query, []), relevant, ks)
        for query, relevant in tqdm(references.items(), desc="Scoring queries", disable=not progress)
    ]
    results = pd.DataFrame(per_query).mean().to_frame().T

    answered = [len(predictions[query]) for query in references if query in predictions]
    results["avg_segments_ranked"] = sum(answered) / len(answered) if answered else 0.0
    results["queries"] = len(references)
    results["queries_without_predictions"] = len(unanswered)
    return results


def evaluate_prediction(
    ground_truth_csv_path: Path,
    predictions_csv_path: Path,
    ks: Sequence[int] | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Evaluate a predictions CSV against a ground-truth CSV."""
    references = prepare_references(pd.read_csv(ground_truth_csv_path))
    predictions = load_predictions(predictions_csv_path)
    return evaluate(references, predictions, ks or DEFAULT_KS, progress=progress)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate ranked segment predictions")
    parser.add_argument("ground_truth_csv", type=Path, help="CSV with video_id, query_text, seg_idx")
    parser.add_argument("predictions_csv", type=Path, help="CSV with video_id, query_text, rank, seg_idx")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument(
        "--output_csv",
        type=Path,
        help="Where to save results (default: evaluation_results.csv next to the predictions)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    output_csv = args.output_csv or args.predictions_csv.parent / "evaluation_results.csv"
    results_df = evaluate_prediction(args.ground_truth_csv, args.predictions_csv, args.ks, progress=True)
    results_df.to_csv(output_csv, index=False)
    logger.info("Results:\n%s", results_df.to_string(index=False))
    logger.info("Saved evaluation results to %s", output_csv.resolve())


if __name__ == "__main__":
    main()
