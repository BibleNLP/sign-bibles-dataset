"""
Compare embedding models: how well verse similarity separates known parallels from random verse pairs.

For each model (``measure.py`` run first with it, into the same ``--out``), reports the similarity of
random verse pairs, AUC (the chance a pair from the group outscores a random pair) of Aland parallels, of cross-references and of hand-labelled same-content
pairs (``hand_labels.csv``: level 3 against the other labelled pairs), the share of queries
with a negative at 0.85 or more, and how much the models agree on which queries they flag.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.embeddings import load_embeddings, model_tag
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import load_relations
from sign_bibles_dataset.tasks.text2video.retrieval.splits import VREF_PATH, load_vref_books

RANDOM_PAIRS = 50_000
HAND_LABELS = files(__package__) / "hand_labels.csv"
# hand_labels.csv `relevance` (LABELLING.md): 3 = the negative says everything the query says.
SAME_CONTENT_LEVEL = 3


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """The chance that a positive pair scores above a negative pair (Mann-Whitney U / n1 n2; ties count half)."""
    ranks = pd.Series(np.concatenate([positive, negative])).rank().to_numpy()
    n_pos, n_neg = len(positive), len(negative)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("models", nargs="+", help="fastembed model names, as passed to measure.py")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    relations = load_relations(args.data_dir, load_vref_books())
    line = {name: i for i, name in enumerate(VREF_PATH.read_text(encoding="utf-8").splitlines())}
    labels = pd.read_csv(HAND_LABELS)
    labels["pair"] = [(line[q], line[n]) for q, n in zip(labels["query"], labels["negative_verse"], strict=True)]

    rows, flagged = [], {}
    for model in args.models:
        tag = model_tag(model)
        embeddings = load_embeddings(model, args.out)

        def similarities(pairs, embeddings=embeddings) -> np.ndarray:
            return np.array([embeddings[a] @ embeddings[b] for a, b in map(tuple, pairs)
                             if a in embeddings and b in embeddings])  # fmt: skip

        vrefs = np.array(sorted(embeddings))
        rng = np.random.default_rng(0)
        a, b = rng.choice(vrefs, RANDOM_PAIRS), rng.choice(vrefs, RANDOM_PAIRS)
        random_pairs = similarities([(x, y) for x, y in zip(a, b, strict=True) if x != y])
        cutoff = float(np.percentile(random_pairs, 99.9))
        # Only the labelled pairs this model has both verses of, so that scores and labels stay aligned.
        usable = labels[[a in embeddings and b in embeddings for a, b in labels["pair"]]]
        hand = similarities(usable["pair"])
        same_content = (usable["relevance"].astype(int) >= SAME_CONTENT_LEVEL).to_numpy()
        negatives = pd.read_parquet(args.out / f"negatives_{tag}.parquet", columns=["task", "query_id", "max_sim"])
        per_query = negatives[negatives["task"] == "video"].groupby("query_id")["max_sim"].max()
        flagged[tag] = set(per_query[per_query >= cutoff].index)
        rows.append(
            {"model": tag, "random median": np.median(random_pairs), "random 99.9th pct": cutoff,
             "AUC Aland vs random": auc(similarities(relations.aland_pairs), random_pairs),
             "AUC xref20 vs random": auc(
                 similarities([p for p, v in relations.cross_references.items() if v >= 20]), random_pairs),
             "AUC xref5 vs random": auc(
                 similarities([p for p, v in relations.cross_references.items() if v >= 5]), random_pairs),
             "AUC hand level 3 vs rest": auc(hand[same_content], hand[~same_content]),
             "% video queries with a negative >= 0.85": 100 * (per_query >= 0.85).mean()}
        )  # fmt: skip
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    tags = list(flagged)
    for i, first in enumerate(tags):
        for second in tags[i + 1 :]:
            union = flagged[first] | flagged[second]
            shared = flagged[first] & flagged[second]
            print(f"Queries above each model's random 99.9th pct, {first} vs {second}: "
                  f"{len(shared)} shared, Jaccard {len(shared) / max(1, len(union)):.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
