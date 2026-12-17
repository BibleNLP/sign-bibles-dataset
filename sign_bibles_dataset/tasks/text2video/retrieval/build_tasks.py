"""
Build the retrieval tasks as files: verse-level splits plus fixed candidate sets.

Input is the ``metadata.parquet`` written by ``webdataset_to_videofolder.py``
(columns ``key``, ``subset``, ``transcripts_json``); no video is read.

Two tasks, both with a verse of text as the query and ``--candidates``
candidates (default 10) of which exactly one is relevant:

* ``video``: which video contains this verse? Candidates are whole videos of
  the same language subset and split (issue #35).
* ``segment``: which segment contains this verse? Candidates are segments taken
  from different videos of the same subset and split (issue #34).

The negatives never contain the query verse. Candidate sets are sampled with a
seed and written out, so every system is evaluated on the same sets.

Usage:
    python -m sign_bibles_dataset.tasks.text2video.retrieval.build_tasks metadata.parquet --output-dir tasks_v1
"""

import argparse
import json
import logging
import random
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import get_bible_verse_by_vref_index
from sign_bibles_dataset.tasks.text2video.retrieval.splits import (
    DEFAULT_SEED,
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
    MIXED,
    VREF_PATH,
    assign_book_splits,
    book_split_table,
    load_vref_books,
    split_for_vrefs,
)

logger = logging.getLogger(__name__)

VREF_KEY = "biblenlp-vref"
TASKS = ("video", "segment")
CANDIDATE_COLUMNS = [
    "task", "query_id", "subset", "split", "vref_index", "vref", "query_text",
    "candidate_id", "video_key", "video_name", "video_type", "start_frame", "end_frame", "relevant",
]  # fmt: skip

# Chronological Bible Translation (CBT) stories come as numbered parts: 1 topic, 2 intro, 3 passage,
# 4 more info, 5 dialogue (part 0 is an overview such as a Bible timeline). DBL gives the verse
# reference per story, so every part carries the whole passage's verses, but only the passage
# translates them. Keys name the part ("..._cbs-036-rsl-3-passage _ three men"), some projects call
# it "story" or "bible", and a few give only its number ("..._cbt-053-nsp-3-the birth of jesus").
_CBT_PART_NAME = re.compile(r"-\d[-_ ]+(topic|intro|passage|story|bible|more[_ ]info|dialogue)(?![a-z])")
_CBT_PART_NUMBER = re.compile(r"-\d{2,3}-[a-z]+-(\d)(?!\d)")
# Two ASL videos per story for stories 58 and 59 put the part number first ("..._2-cbt58-introduction").
_ASL_PART_FIRST = re.compile(r"_(\d)-cbt\d+-")
_PART_NAMES = {"story": "passage", "bible": "passage", "more info": "more_info"}
_PART_NUMBERS = {"0": "overview", "1": "topic", "2": "intro", "3": "passage", "4": "more_info", "5": "dialogue"}
# Videos that translate the verses they are labelled with: CBT passages, and videos that are not CBT
# story parts at all (e.g. a Gospel translated verse by verse).
SCRIPTURE_VIDEO_TYPES = frozenset({"passage", ""})


def video_type(key: str) -> str:
    """
    The CBT story part of a video ("topic", "intro", "passage", "more_info", "dialogue" or "overview").

    Returns "" for a video that is not part of a CBT story.
    """
    number = _CBT_PART_NUMBER.search(key) or _ASL_PART_FIRST.search(key)
    if number and number.group(1) == "0":
        return "overview"
    name = _CBT_PART_NAME.search(key)
    if name:
        return _PART_NAMES.get(name.group(1), name.group(1))
    return _PART_NUMBERS.get(number.group(1), "") if number else ""


# A story's series, number and language ("cbs-024-ker", "kgh-22-sssl", "cbt-bt-085-mis" in West
# Bengal, "cbt-091" and "cbt58" in ASL).
_CBT_STORY = re.compile(r"(?<![a-z])([a-z]{3})(?:-bt)?-?(\d{2,3})(?:-([a-z]{2,4})-)?")
# Ethiopian story 42's dialogue has no series ("..._042-5_dialogue-etsl").
_BARE_STORY = re.compile(r"_(\d{3})-\d[-_]")
# A Bible passage as the key's end ("..._mrk_8_31-1" in Estonian).
_PASSAGE_KEY = re.compile(r"_([a-z0-9]{3})_(\d+)_(\d+(?:-\d+)?)$")
_EXPANDED_ASL = "expanded_with_more_information"


def video_name(key: str) -> str:
    """
    A short, readable name for a video, for display: "rsl cbs 036 passage", "eso MRK 3:1-6".

    The language is the subset, or the project's own code inside a subset that holds several
    projects ("ker cbs 024 dialogue" in ``mis``). ASL's videos expanded with more information end
    in "expanded". Falls back to the whole key when the key has no recognisable story or passage.
    """
    subset = key.split("_", 1)[0]
    passage = _PASSAGE_KEY.search(key)
    if passage and not _CBT_STORY.search(key):
        book, chapter, verses = passage.groups()
        return f"{subset} {book.upper()} {chapter}:{verses}"
    story = _CBT_STORY.search(key)
    if story:
        series, number, language = story.groups()
        words = [language or subset, series, number.zfill(3)]
    elif bare := _BARE_STORY.search(key):
        words = [subset, bare.group(1)]
    else:
        return key
    words.append(video_type(key) or "video")
    if _EXPANDED_ASL in key:
        words.append("expanded")
    return " ".join(words)


def _bible_ref(row: object) -> str | None:
    """The video's DBL Bible reference string, if the metadata has the sample's ``json`` member."""
    metadata_json = getattr(row, "metadata_json", None)
    return json.loads(metadata_json).get("bible-ref") if isinstance(metadata_json, str) else None


def _valid_vrefs(values: object, n_vrefs: int) -> tuple[set[int], bool]:
    """
    The usable ``vref.txt`` line numbers in a transcript's verse list, and whether any entry was not one.

    Python would accept a negative index silently (counting from the end of ``vref.txt``), so it is
    rejected here along with indices past the end, non-integers and a verse list that is not a list.
    """
    if values is None:
        return set(), False
    if not isinstance(values, list):
        return set(), True
    valid = [v for v in values if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n_vrefs]
    return set(valid), len(valid) < len(values)


def units_from_metadata(metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Videos and segments with the verses each one covers.

    Returns (videos, segments). ``candidate_id`` is the video key, or
    ``<key>#<seg_idx>`` with segments numbered by start frame within a video.

    Malformed annotations are skipped with a warning rather than trusted: a verse entry that is not a
    line number of ``vref.txt`` (out of range, negative, or not an integer), a transcript without start
    or end frame, and a transcript that ends before it starts (its verses still count for the video).
    A video with no usable verse is left out. That is expected for videos without a Bible reference
    (introductions), and logged for one that has a reference, such as the published Estonian
    "MRK 8:31-1", whose reference could not be parsed and so has an empty transcript list.
    """
    duplicated = metadata["key"].duplicated()
    if duplicated.any():
        # The published shards repeat some samples (same key, same files) in more than one shard.
        logger.warning("Dropping %d repeated metadata rows (same key)", int(duplicated.sum()))
        metadata = metadata[~duplicated]

    n_vrefs = len(load_vref_books())
    problems: dict[str, list[str]] = {"bad verse entries": [], "backwards frame spans": [], "no usable verses": []}
    video_rows, segment_rows = [], []
    for row in metadata.itertuples(index=False):
        transcripts = json.loads(row.transcripts_json) if isinstance(row.transcripts_json, str) else []
        spans: dict[tuple[int, int], set[int]] = {}
        video_vrefs: set[int] = set()
        for transcript in transcripts:
            vrefs, bad = _valid_vrefs(transcript.get(VREF_KEY, []), n_vrefs)
            if bad:
                problems["bad verse entries"].append(row.key)
            video_vrefs |= vrefs
            if transcript.get("start_frame") is None or transcript.get("end_frame") is None:
                continue
            span = (int(transcript["start_frame"]), int(transcript["end_frame"]))
            if span[1] < span[0]:
                problems["backwards frame spans"].append(row.key)
                continue
            spans.setdefault(span, set()).update(vrefs)

        if video_vrefs:
            video_rows.append(
                {"candidate_id": row.key, "video_key": row.key, "video_type": video_type(row.key), "subset": row.subset,
                 "start_frame": pd.NA, "end_frame": pd.NA, "vrefs": frozenset(video_vrefs)}
            )  # fmt: skip
        elif transcripts or _bible_ref(row):  # has a reference (e.g. intros have none) but no usable verse
            problems["no usable verses"].append(row.key)
        for seg_idx, (span, vrefs) in enumerate(sorted(spans.items())):
            if vrefs:
                segment_rows.append(
                    {"candidate_id": f"{row.key}#{seg_idx}", "video_key": row.key, "video_type": video_type(row.key),
                     "subset": row.subset,
                     "start_frame": span[0], "end_frame": span[1], "vrefs": frozenset(vrefs)}
                )  # fmt: skip
    for problem, keys in problems.items():
        if keys:
            unique = sorted(set(keys))
            logger.warning("Skipped %s in %d videos, e.g. %s", problem, len(unique), ", ".join(unique[:3]))
    columns = ["candidate_id", "video_key", "video_type", "subset", "start_frame", "end_frame", "vrefs"]
    return pd.DataFrame(video_rows, columns=columns), pd.DataFrame(segment_rows, columns=columns)


UNSEEN_LANGUAGE = "test_unseen_language"


def unseen_language_subsets(videos: pd.DataFrame, min_test_videos: int) -> set[str]:
    """Subsets with too few videos in the test books for one candidate set of ``min_test_videos``."""
    test_counts = videos[videos["split"] == "test"].groupby("subset").size()
    return {subset for subset in videos["subset"].unique() if test_counts.get(subset, 0) < min_test_videos}


def move_to_unseen_language(units: pd.DataFrame, subsets: set[str]) -> pd.DataFrame:
    """
    Put every unit of ``subsets`` in the ``test_unseen_language`` split, whatever its books.

    Their verses are in train for other languages, so this tests a sign language no model was
    trained on, not unseen verses: report it apart from the regular test split.
    """
    units = units.copy()
    units.loc[units["subset"].isin(subsets) & units["split"].notna(), "split"] = UNSEEN_LANGUAGE
    return units


def add_splits(units: pd.DataFrame, vref_books: list[str], book_splits: dict[str, str]) -> pd.DataFrame:
    units = units.copy()
    units["split"] = [split_for_vrefs(vrefs, vref_books, book_splits) for vrefs in units["vrefs"]]
    return units


def build_candidate_sets(
    units: pd.DataFrame,
    task: str,
    vref_names: list[str],
    num_candidates: int = 10,
    max_queries_per_group: int | None = 1000,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """
    One row per (query, candidate) for every subset and split.

    For each verse in a (subset, split) group one unit containing it is the
    relevant candidate and ``num_candidates - 1`` units without it are the
    negatives. For the ``segment`` task every candidate comes from a different
    video. Verses with no English text, or without enough negatives, are skipped.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    rng = random.Random(seed)
    rows, skipped, without_text = [], 0, 0
    vrefs_without_text: set[int] = set()
    usable = units[units["split"].notna() & (units["split"] != MIXED)]

    for (subset, split), group in tqdm(usable.groupby(["subset", "split"], sort=True), desc=f"{task} task"):
        records = group.sort_values("candidate_id").to_dict("records")
        by_vref: dict[int, list[dict]] = {}
        for record in records:
            for vref in record["vrefs"]:
                by_vref.setdefault(vref, []).append(record)

        vrefs = sorted(by_vref)
        if max_queries_per_group is not None and len(vrefs) > max_queries_per_group:
            vrefs = sorted(rng.sample(vrefs, max_queries_per_group))

        for vref in vrefs:
            query_text = get_bible_verse_by_vref_index(vref)
            if not query_text:  # the English Bible has no text for it, e.g. ACT 8:37
                without_text += 1
                vrefs_without_text.add(vref)
                continue
            positive = rng.choice(by_vref[vref])
            negatives = [record for record in records if vref not in record["vrefs"]]
            if task == "segment":
                negatives = _one_per_video(negatives, exclude=positive["video_key"], rng=rng)
            if len(negatives) < num_candidates - 1:
                skipped += 1
                continue
            candidates = [positive, *rng.sample(negatives, num_candidates - 1)]
            rng.shuffle(candidates)
            rows.extend(
                {"task": task, "query_id": f"{task}/{subset}/{split}/{vref}", "subset": subset, "split": split,
                 "vref_index": vref, "vref": vref_names[vref], "query_text": query_text,
                 "candidate_id": candidate["candidate_id"], "video_key": candidate["video_key"],
                 "video_name": video_name(candidate["video_key"]), "video_type": candidate["video_type"],
                 "start_frame": candidate["start_frame"], "end_frame": candidate["end_frame"],
                 "relevant": candidate is positive}
                for candidate in candidates
            )  # fmt: skip
    if without_text:
        logger.info(
            "%s task: skipped %d queries for %d verses with no English text",
            task, without_text, len(vrefs_without_text),
        )  # fmt: skip
    if skipped:
        logger.info("%s task: skipped %d verses with fewer than %d negatives", task, skipped, num_candidates - 1)
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


def _one_per_video(records: list[dict], exclude: str, rng: random.Random) -> list[dict]:
    """Pick one record per video, leaving out the video ``exclude``."""
    by_video: dict[str, list[dict]] = {}
    for record in records:
        if record["video_key"] != exclude:
            by_video.setdefault(record["video_key"], []).append(record)
    return [rng.choice(by_video[video]) for video in sorted(by_video)]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build verse-level splits and retrieval candidate sets")
    parser.add_argument("metadata", type=Path, help="metadata.parquet from webdataset_to_videofolder.py")
    parser.add_argument("--output-dir", type=Path, default=Path("retrieval_tasks"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--candidates", type=int, default=10, help="Candidates per query, one of them relevant")
    parser.add_argument("--max-queries-per-group", type=int, default=1000, help="Per subset and split; 0 = no limit")
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument(
        "--all-story-parts",
        action="store_true",
        help="Use every CBT story part as a candidate, not only the passages that translate the verses",
    )
    parser.add_argument(
        "--no-unseen-language-split",
        action="store_true",
        help=f"Keep subsets with too few test-book videos in the book splits, not in {UNSEEN_LANGUAGE}",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    vref_names = VREF_PATH.read_text(encoding="utf-8").splitlines()
    vref_books = load_vref_books()
    book_splits = assign_book_splits(vref_books, args.seed, args.validation_fraction, args.test_fraction)

    metadata = pd.read_parquet(args.metadata, columns=["key", "subset", "transcripts_json"])
    videos, segments = units_from_metadata(metadata)
    logger.info("%d videos and %d segments with verse references", len(videos), len(segments))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    book_split_table(vref_books, book_splits).to_csv(args.output_dir / "book_splits.csv", index=False)
    if not args.all_story_parts:
        videos = videos[videos["video_type"].isin(SCRIPTURE_VIDEO_TYPES)]
        segments = segments[segments["video_type"].isin(SCRIPTURE_VIDEO_TYPES)]
        logger.info("Kept %d CBT passages and non-CBT videos as candidates", len(videos))
    videos = add_splits(videos, vref_books, book_splits)
    segments = add_splits(segments, vref_books, book_splits)
    if not args.no_unseen_language_split:
        unseen = unseen_language_subsets(videos, args.candidates)
        logger.info("Test-only (%s) subsets: %s", UNSEEN_LANGUAGE, ", ".join(sorted(unseen)) or "none")
        videos, segments = move_to_unseen_language(videos, unseen), move_to_unseen_language(segments, unseen)

    for task, units in (("video", videos), ("segment", segments)):
        mixed = int((units["split"] == MIXED).sum())
        if mixed:
            logger.info("%s task: %d of %d units span more than one split and are left out", task, mixed, len(units))
        candidates = build_candidate_sets(
            units, task, vref_names, args.candidates, args.max_queries_per_group or None, args.seed
        )
        output = args.output_dir / f"{task}_ranking_candidates.csv"
        candidates.to_csv(output, index=False)
        logger.info("%s task: %d queries -> %s", task, candidates["query_id"].nunique(), output)


if __name__ == "__main__":
    main()
