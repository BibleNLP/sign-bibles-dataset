"""
What hard negatives mined by text similarity would look like, and parallels that cross splits (video task).

Hard negatives are wrong answers chosen to resemble the query; mining picks them automatically.

For each query, the 9 videos of its pool (same language and split, without the query verse) whose
verses are most similar to the query verse stand in for mined hard negatives; their flags are compared
with the random negatives' (``measure.py``). For each test verse, it also checks whether the same
language's train videos contain a parallel of it: semantic leakage across splits, not a false negative.
(test_unseen_language subsets have no train videos, so they have no such leakage.)

Pools are rebuilt with the book splits in ``--tasks-dir/book_splits.csv`` and ``build_tasks``' other
defaults (CBT passages only, the unseen-language split), so use tasks built with those defaults.

Run ``measure.py`` first with the same ``--out`` and ``--model``, for the cached embeddings.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from sign_bibles_dataset.tasks.text2video.retrieval.build_tasks import (
    SCRIPTURE_VIDEO_TYPES,
    add_splits,
    move_to_unseen_language,
    units_from_metadata,
    unseen_language_subsets,
)
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.embeddings import (
    DEFAULT_MODEL,
    load_embeddings,
    model_tag,
)
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.measure import split_group
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import load_relations
from sign_bibles_dataset.tasks.text2video.retrieval.splits import load_vref_books

logger = logging.getLogger(__name__)
MINED_NEGATIVES = 9
MIN_TEST_VIDEOS = 10  # build_tasks' default --candidates


def candidate_videos(metadata: pd.DataFrame, vref_books: list[str], book_splits: dict[str, str]) -> pd.DataFrame:
    """The video task's candidates with their splits, as ``build_tasks`` makes them by default."""
    videos, _ = units_from_metadata(metadata)
    videos = videos[videos["video_type"].isin(SCRIPTURE_VIDEO_TYPES)]
    videos = add_splits(videos, vref_books, book_splits)
    return move_to_unseen_language(videos, unseen_language_subsets(videos, MIN_TEST_VIDEOS))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    vref_books = load_vref_books()
    relations = load_relations(args.data_dir, vref_books)
    embeddings = load_embeddings(args.model, args.out)
    book_splits = pd.read_csv(args.tasks_dir / "book_splits.csv").set_index("book")["split"].to_dict()
    metadata = pd.read_parquet(args.metadata, columns=["key", "subset", "transcripts_json"])
    videos = candidate_videos(metadata, vref_books, book_splits)
    queries = pd.read_csv(args.tasks_dir / "video_ranking_candidates.csv").drop_duplicates("query_id")

    def matrix(vrefs: frozenset[int]) -> tuple[list[int], np.ndarray | None]:
        verses = [v for v in vrefs if v in embeddings]
        return verses, (np.stack([embeddings[v] for v in verses]) if verses else None)

    mined, leakage = [], []
    for (subset, split), group in queries.groupby(["subset", "split"]):
        pool = videos[(videos["subset"] == subset) & (videos["split"] == split)]
        pool_matrices = [(vrefs, *matrix(vrefs)) for vrefs in pool["vrefs"]]
        train_verses = set().union(*videos[(videos["subset"] == subset) & (videos["split"] == "train")]["vrefs"])
        _, train_matrix = matrix(frozenset(train_verses))
        for query in group.itertuples(index=False):
            verse = int(query.vref_index)
            if verse not in embeddings:
                continue
            votes = relations.cross_reference_votes.get(verse, {})
            parallels = relations.aland.get(verse, set())
            scored = sorted(
                ((float((m @ embeddings[verse]).max()), verses) for vrefs, verses, m in pool_matrices
                 if verse not in vrefs and m is not None),
                key=lambda item: -item[0],
            )  # fmt: skip
            mined.extend(
                {"subset": subset, "split": split, "query_id": query.query_id, "max_sim": similarity,
                 "aland": any(v in parallels for v in verses),
                 "xref_votes": max((votes[v] for v in verses if v in votes), default=None)}
                for similarity, verses in scored[:MINED_NEGATIVES]
            )  # fmt: skip
            if split == "test" and train_matrix is not None:
                leakage.append(
                    {"subset": subset, "split": split, "vref_index": verse,
                     "max_train_sim": float((train_matrix @ embeddings[verse]).max()),
                     "aland_in_train": bool(parallels & train_verses),
                     "xref20_in_train": any(n >= 20 and v in train_verses for v, n in votes.items())}
                )  # fmt: skip

    tag = model_tag(args.model)
    mined_df = pd.DataFrame(mined)
    leakage_df = pd.DataFrame(leakage)
    mined_df.to_parquet(args.out / f"mined_video_{tag}.parquet", index=False)
    leakage_df.to_parquet(args.out / f"cross_split_{tag}.parquet", index=False)

    flags = pd.DataFrame(
        {
            "group": split_group(mined_df["split"]),
            "query_id": mined_df["query_id"],
            "aland": mined_df["aland"],
            "sim>=0.85": mined_df["max_sim"] >= 0.85,
            "xref>=20": mined_df["xref_votes"].fillna(-np.inf) >= 20,
            "xref>=5": mined_df["xref_votes"].fillna(-np.inf) >= 5,
        }
    )
    per_query = flags.groupby(["group", "query_id"]).any().groupby("group").mean().mul(100).round(2)
    print("Mined negatives: percent of queries with a flagged negative")
    print(per_query.to_string())
    random_df = pd.read_parquet(args.out / f"negatives_{tag}.parquet").query("task == 'video'")
    print("Mean similarity of a negative's closest verse to the query, mined:",
          mined_df.groupby(split_group(mined_df["split"]))["max_sim"].mean().round(3).to_dict(),
          "random:", random_df.groupby(split_group(random_df["split"]))["max_sim"].mean().round(3).to_dict())  # fmt: skip
    if leakage_df.empty:
        print("No test query has same-language train videos to compare with.")
        return
    leak = leakage_df.groupby("split")[["aland_in_train", "xref20_in_train"]].mean().mul(100).round(1)
    leak["max_train_sim>=0.85"] = leakage_df.groupby("split")["max_train_sim"].apply(lambda s: (s >= 0.85).mean() * 100)
    print("Held-out verses with a parallel in the same language's train videos (percent):")
    print(leak.round(1).to_string())


if __name__ == "__main__":
    main()
