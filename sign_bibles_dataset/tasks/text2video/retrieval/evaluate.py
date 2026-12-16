"""
Score rankings of the published candidate sets, and produce the random baseline.

Predictions are a CSV with ``query_id``, ``rank`` (0 = best) and
``candidate_id``, ranking the candidates listed for that query in the
candidates file. Metrics are the same as for the within-video task; see
``rank_segments_in_video/evaluate_predictions.py``. They count only the candidate
that contains the query verse as relevant.

``NDCG@10`` also uses graded relevance when the candidates file has a ``relevance``
column, on the 0-3 scale of ``false_negatives/LABELLING.md`` (3 = contains the verse;
see ``false_negatives/grade.py``), so that ranking a parallel passage highly is not
scored as a miss. Without that column it uses 3 for the relevant candidate and 0 for
the rest. trec_eval's gain is linear: a candidate's gain is its grade.

Usage:
    python -m sign_bibles_dataset.tasks.text2video.retrieval.evaluate candidates.csv predictions.csv --split test
    python -m sign_bibles_dataset.tasks.text2video.retrieval.evaluate candidates.csv --random-baseline random.csv
"""

import argparse
import logging
import random
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytrec_eval

from sign_bibles_dataset.tasks.text2video.rank_segments_in_video.evaluate_predictions import DEFAULT_KS, score_query

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = ["query_id", "rank", "candidate_id"]
RELEVANCE = "relevance"
NDCG_CUTOFF = 10
CONTAINS_VERSE = 3  # the top relevance level, given to the candidate that contains the query verse


def graded_ndcg(
    rankings: Sequence[Sequence[str]], gains: Sequence[dict[str, int]], k: int = NDCG_CUTOFF
) -> list[float]:
    """
    nDCG@k of each query, computed by trec_eval from graded relevance.

    ``rankings[i]`` is query i's candidates, best first, without repeats; ``gains[i]`` maps each of its
    candidates to a relevance grade. A query with an empty ranking scores 0.
    """
    # Candidates are named by position, as trec_eval breaks score ties by document id.
    qrels, run = {}, {}
    for i, (ranked, grades) in enumerate(zip(rankings, gains, strict=True)):
        names = {candidate: f"c{j}" for j, candidate in enumerate(grades)}
        qrels[str(i)] = {names[candidate]: int(grade) for candidate, grade in grades.items()}
        if ranked:
            run[str(i)] = {names[candidate]: float(len(ranked) - position) for position, candidate in enumerate(ranked)}
    measured = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{k}"}).evaluate(run)
    return [measured[str(i)][f"ndcg_cut_{k}"] if str(i) in measured else 0.0 for i in range(len(gains))]


def random_predictions(candidates: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Rank each query's candidates in random order."""
    rng = random.Random(seed)
    rows = []
    for query_id, group in candidates.groupby("query_id", sort=True):
        ranked = sorted(group["candidate_id"])
        rng.shuffle(ranked)
        rows.extend(
            {"query_id": query_id, "rank": rank, "candidate_id": candidate} for rank, candidate in enumerate(ranked)
        )
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def evaluate_rankings(
    candidates: pd.DataFrame, predictions: pd.DataFrame, ks: Sequence[int] = DEFAULT_KS, split: str | None = None
) -> pd.DataFrame:
    """
    One row of metrics per (task, subset, split), averaged over that group's queries.

    A query with no predictions scores 0. Predicted candidates that are not in
    the query's candidate set are ignored; a candidate ranked twice counts once.
    """
    missing = [column for column in PREDICTION_COLUMNS if column not in predictions.columns]
    if missing:
        raise ValueError(f"Predictions are missing required column(s): {', '.join(missing)}")
    if split is not None:
        candidates = candidates[candidates["split"] == split]
    if candidates.empty:
        raise ValueError("No queries to evaluate")

    ordered = predictions.sort_values("rank", kind="stable").drop_duplicates(["query_id", "candidate_id"])
    ranked_by_query = {query_id: list(group) for query_id, group in ordered.groupby("query_id")["candidate_id"]}

    graded = RELEVANCE in candidates.columns
    if graded and candidates[RELEVANCE].isna().any():
        raise ValueError(f"The {RELEVANCE!r} column has empty rows; rerun false_negatives/grade.py on this file")
    rows, rankings, gains = [], [], []
    for query_id, group in candidates.groupby("query_id", sort=True):
        allowed = set(group["candidate_id"])
        relevant = set(group.loc[group["relevant"], "candidate_id"])
        ranked = [candidate for candidate in ranked_by_query.get(query_id, []) if candidate in allowed]
        grades = group[RELEVANCE] if graded else group["relevant"].astype(int) * CONTAINS_VERSE
        rankings.append(ranked)
        gains.append(dict(zip(group["candidate_id"], grades, strict=True)))
        first = group.iloc[0]
        rows.append(
            {"task": first["task"], "subset": first["subset"], "split": first["split"],
             "answered": query_id in ranked_by_query, **score_query(ranked, relevant, ks)}
        )  # fmt: skip
    per_query = pd.DataFrame(rows)
    per_query[f"NDCG@{NDCG_CUTOFF}"] = graded_ndcg(rankings, gains)
    unanswered = int((~per_query["answered"]).sum())
    if unanswered:
        logger.warning("%d queries have no predictions and score 0", unanswered)

    grouped = per_query.groupby(["task", "subset", "split"], sort=True)
    results = grouped.mean(numeric_only=True).drop(columns="answered")
    results["queries"] = grouped.size()
    results["queries_without_predictions"] = grouped["answered"].apply(lambda answered: int((~answered).sum()))
    return results.reset_index()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate rankings of retrieval candidate sets")
    parser.add_argument("candidates_csv", type=Path)
    parser.add_argument("predictions_csv", type=Path, nargs="?")
    parser.add_argument("--split", help="Only evaluate this split (train, validation, test or test_unseen_language)")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--random-baseline", type=Path, help="Write random predictions here and evaluate them")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    candidates = pd.read_csv(args.candidates_csv)
    if args.random_baseline:
        predictions = random_predictions(candidates, args.seed)
        predictions.to_csv(args.random_baseline, index=False)
    elif args.predictions_csv:
        predictions = pd.read_csv(args.predictions_csv)
    else:
        parser.error("give predictions_csv or --random-baseline")

    results = evaluate_rankings(candidates, predictions, args.ks, args.split)
    logger.info("Results:\n%s", results.to_string(index=False))
    if args.output_csv:
        results.to_csv(args.output_csv, index=False)
        logger.info("Saved results to %s", args.output_csv.resolve())


if __name__ == "__main__":
    main()
