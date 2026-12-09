"""
Verse-level train/validation/test splits, by Bible book, shared across languages.

The same verse appears in up to 20 sign languages. Splitting by video within a
language puts a test verse's text into another language's training data, so
the split is made on verses instead: every book of the Bible belongs to one
split, and a video or segment takes the split of the verses it covers.

Books are shuffled with a seed and dealt to test, then validation, until each
holds its share of the verses; the rest are train. The assignment depends only
on ``vref.txt``, the seed and the fractions.
"""

import random
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import BUNDLED_BIBLE_PATH

VREF_PATH = BUNDLED_BIBLE_PATH.parent / "vref.txt"

SPLITS = ("train", "validation", "test")
MIXED = "mixed"
DEFAULT_SEED = 0
DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_TEST_FRACTION = 0.1


def load_vref_books(vref_path: Path = VREF_PATH) -> list[str]:
    """Book code for each line of ``vref.txt`` (index = vref index), e.g. ``GEN``."""
    with Path(vref_path).open(encoding="utf-8") as handle:
        return [line.split(" ", 1)[0] for line in handle.read().splitlines()]


def assign_book_splits(
    vref_books: list[str],
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
) -> dict[str, str]:
    """Map each book to a split so that test and validation get about their share of verses."""
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must be non-negative and sum to less than 1")
    verse_counts = pd.Series(vref_books).value_counts(sort=False)
    books = sorted(verse_counts.index)
    random.Random(seed).shuffle(books)

    total = int(verse_counts.sum())
    targets = {"test": test_fraction * total, "validation": validation_fraction * total}
    filled = dict.fromkeys(targets, 0)
    splits = {}
    for book in books:
        split = next((name for name in targets if filled[name] < targets[name]), "train")
        splits[book] = split
        if split in filled:
            filled[split] += int(verse_counts[book])
    return splits


def book_split_table(vref_books: list[str], book_splits: dict[str, str]) -> pd.DataFrame:
    """One row per book in canonical (vref.txt) order: book, split, verses."""
    verse_counts = pd.Series(vref_books).value_counts(sort=False)
    return pd.DataFrame(
        {
            "book": verse_counts.index,
            "split": [book_splits[b] for b in verse_counts.index],
            "verses": verse_counts.values,
        }
    )


def split_for_vrefs(vref_indices: Iterable[int], vref_books: list[str], book_splits: dict[str, str]) -> str | None:
    """
    Split of a video or segment covering these verses.

    ``"mixed"`` if its verses fall in more than one split; None if it has no verses.
    """
    splits = {book_splits[vref_books[index]] for index in vref_indices}
    if not splits:
        return None
    return splits.pop() if len(splits) == 1 else MIXED
