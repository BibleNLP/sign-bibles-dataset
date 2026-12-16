"""
Flag every (query verse, negative candidate) pair of the retrieval tasks that shares content.

For each negative, against every verse it covers:

* ``xref_votes``: the highest OpenBible vote count of a cross-reference to the query verse
* ``aland_vref``: a verse from another Gospel that tells the same event (the same pericope, or story
  unit, in Aland's synopsis)
* ``max_sim``: the highest cosine similarity of the query verse's text to a verse's text (BSB)

Writes ``negatives_<model>.parquet`` (one row per pair), ``summary_<model>.csv`` (share of queries
with a flagged negative, per task and split group) and ``calibration_<model>.json`` (similarity of
random verse pairs and of known parallels) to the output directory.

Usage: ``python -m sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.measure
--metadata metadata.parquet --tasks-dir tasks --data-dir fn_data --out fn_out``
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from sign_bibles_dataset.tasks.text2video.retrieval.build_tasks import TASKS, UNSEEN_LANGUAGE, units_from_metadata
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.embeddings import (
    DEFAULT_MODEL,
    embed_verses,
    model_tag,
)
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import Relations, load_relations
from sign_bibles_dataset.tasks.text2video.retrieval.splits import VREF_PATH, load_vref_books

logger = logging.getLogger(__name__)
CROSS_REFERENCE_THRESHOLDS = (1, 5, 10, 20, 50)
SIMILARITY_THRESHOLDS = (0.80, 0.85)
RANDOM_PAIRS = 20_000


def unit_vrefs(metadata: pd.DataFrame) -> dict[str, dict[str, frozenset[int]]]:
    """Task -> candidate id -> the verses it covers."""
    videos, segments = units_from_metadata(metadata)
    return {
        "video": dict(zip(videos["candidate_id"], videos["vrefs"], strict=True)),
        "segment": dict(zip(segments["candidate_id"], segments["vrefs"], strict=True)),
    }


def flag_negatives(
    candidates: dict[str, pd.DataFrame],
    units: dict[str, dict[str, frozenset[int]]],
    embeddings: dict[int, np.ndarray],
    relations: Relations,
    vref_names: list[str],
    vref_books: list[str],
) -> pd.DataFrame:
    """One row per (query, negative) pair, with the flags described in the module docstring."""
    rows = []
    for task, df in candidates.items():
        for row in df[~df["relevant"]].itertuples(index=False):
            query = int(row.vref_index)
            verses = sorted(units[task][row.candidate_id])
            if not verses or query not in embeddings:
                continue
            # Similarity needs verse text; Aland and cross-references do not (MRK 9:44 has no BSB text).
            with_text = [v for v in verses if v in embeddings]
            closest = None
            if with_text:
                similarity = np.stack([embeddings[v] for v in with_text]) @ embeddings[query]
                closest = int(np.argmax(similarity))
            votes = relations.cross_reference_votes.get(query, {})
            linked = max((v for v in verses if v in votes), key=votes.__getitem__, default=None)
            parallel = next((v for v in verses if v in relations.aland.get(query, ())), None)
            rows.append(
                {"task": task, "query_id": row.query_id, "subset": row.subset, "split": row.split,
                 "vref_index": query, "vref": row.vref, "candidate_id": row.candidate_id, "n_verses": len(verses),
                 "max_sim": float(similarity[closest]) if closest is not None else np.nan,
                 "max_sim_vref": vref_names[with_text[closest]] if closest is not None else None,
                 "xref_votes": votes[linked] if linked is not None else None,
                 "xref_vref": vref_names[linked] if linked is not None else None,
                 "aland_vref": vref_names[parallel] if parallel is not None else None,
                 "same_book": any(vref_books[v] == vref_books[query] for v in verses)}
            )  # fmt: skip
    return pd.DataFrame(rows)


def split_group(split: pd.Series) -> pd.Series:
    """Test and test_unseen_language as they are; train and validation together."""
    return split.where(split.isin(["test", UNSEEN_LANGUAGE]), "train+validation")


def summarise(negatives: pd.DataFrame) -> pd.DataFrame:
    """Percent of queries with at least one flagged negative, per task and split group."""
    flags = pd.DataFrame(
        {
            "task": negatives["task"],
            "group": split_group(negatives["split"]),
            "query_id": negatives["query_id"],
            "aland": negatives["aland_vref"].notna(),
            **{f"sim>={t:.2f}": negatives["max_sim"] >= t for t in SIMILARITY_THRESHOLDS},
            **{f"xref>={t}": negatives["xref_votes"].fillna(-np.inf) >= t for t in (20, 5, 1)},
        }
    )
    per_query = flags.groupby(["task", "group", "query_id"]).any()
    table = per_query.groupby(["task", "group"]).mean().mul(100).round(2)
    table.insert(0, "queries", per_query.groupby(["task", "group"]).size())
    return table


def calibrate(embeddings: dict[int, np.ndarray], relations: Relations, seed: int = 0) -> dict[str, list[float]]:
    """
    Similarity percentiles of random verse pairs (50/90/99/99.9th) and of known parallels (10/50/90th, count).

    Shows where a model puts unrelated verses, so that a fixed cutoff can be read against it.
    """
    vrefs = np.array(sorted(embeddings))
    rng = np.random.default_rng(seed)
    a, b = rng.choice(vrefs, RANDOM_PAIRS), rng.choice(vrefs, RANDOM_PAIRS)
    random_pairs = np.array([embeddings[x] @ embeddings[y] for x, y in zip(a, b, strict=True) if x != y])

    def similarities(pairs) -> list[float]:
        return [
            float(embeddings[x] @ embeddings[y]) for x, y in map(tuple, pairs) if x in embeddings and y in embeddings
        ]

    result = {"random_pairs": np.percentile(random_pairs, [50, 90, 99, 99.9]).round(3).tolist()}
    groups = {
        f"xref>={t}": [p for p, v in relations.cross_references.items() if v >= t] for t in CROSS_REFERENCE_THRESHOLDS
    }
    groups["aland"] = list(relations.aland_pairs)
    for name, pairs in groups.items():
        values = similarities(pairs)
        if values:
            result[name] = [*np.percentile(values, [10, 50, 90]).round(3).tolist(), len(values)]
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--metadata", type=Path, required=True, help="metadata.parquet (hub_metadata)")
    parser.add_argument("--tasks-dir", type=Path, required=True, help="build_tasks output directory")
    parser.add_argument("--data-dir", type=Path, required=True, help="data.py download directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a fastembed text model")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    vref_names = VREF_PATH.read_text(encoding="utf-8").splitlines()
    vref_books = load_vref_books()
    relations = load_relations(args.data_dir, vref_books)
    logger.info("%d cross-reference pairs, %d Aland parallel pairs", len(relations.cross_references),
                len(relations.aland_pairs))  # fmt: skip
    units = unit_vrefs(pd.read_parquet(args.metadata, columns=["key", "subset", "transcripts_json"]))
    candidates = {task: pd.read_csv(args.tasks_dir / f"{task}_ranking_candidates.csv") for task in TASKS}

    # Every verse of every unit, not only those in the candidate sets, so that mined.py can reuse the cache.
    needed = {int(v) for df in candidates.values() for v in df["vref_index"].unique()}
    needed.update(v for task_units in units.values() for vrefs in task_units.values() for v in vrefs)
    embeddings = embed_verses(needed, args.model, args.out)

    tag = model_tag(args.model)
    negatives = flag_negatives(candidates, units, embeddings, relations, vref_names, vref_books)
    negatives.to_parquet(args.out / f"negatives_{tag}.parquet", index=False)
    summary = summarise(negatives)
    summary.to_csv(args.out / f"summary_{tag}.csv")
    calibration = calibrate(embeddings, relations)
    (args.out / f"calibration_{tag}.json").write_text(json.dumps(calibration, indent=2) + "\n")
    logger.info("%d negative pairs -> %s", len(negatives), args.out)
    print(f"Percent of queries with a flagged negative ({args.model}):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
