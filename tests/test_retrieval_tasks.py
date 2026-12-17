"""Tests for verse-level splits, candidate-set generation and candidate-ranking evaluation."""

import json
from pathlib import Path

import pandas as pd
import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import get_bible_verse_by_vref_index
from sign_bibles_dataset.tasks.text2video.retrieval import build_tasks, evaluate
from sign_bibles_dataset.tasks.text2video.retrieval.build_tasks import (
    add_splits,
    build_candidate_sets,
    units_from_metadata,
    video_name,
    video_type,
)
from sign_bibles_dataset.tasks.text2video.retrieval.evaluate import evaluate_rankings, random_predictions
from sign_bibles_dataset.tasks.text2video.retrieval.splits import (
    MIXED,
    VREF_PATH,
    assign_book_splits,
    book_split_table,
    load_vref_books,
    split_for_vrefs,
)

VREF_NAMES = VREF_PATH.read_text(encoding="utf-8").splitlines()
VREF_BOOKS = load_vref_books()
GEN, EXO, MAT = (VREF_NAMES.index(f"{book} 1:1") for book in ("GEN", "EXO", "MAT"))
# GEN in train, MAT in test, EXO in validation: fixed here so the tests do not depend on the default seed.
BOOK_SPLITS = dict.fromkeys(set(VREF_BOOKS), "train") | {"MAT": "test", "EXO": "validation"}


def transcripts(*segments: tuple[int, int, list[int]]) -> str:
    return json.dumps([{"start_frame": s, "end_frame": e, "biblenlp-vref": v, "text": "x"} for s, e, v in segments])


def video(key: str, first_vref: int, segments: int = 3, verses_per_segment: int = 2) -> dict:
    """A video whose segments cover consecutive verses starting at ``first_vref``."""
    spans = [
        (
            i * 100,
            i * 100 + 100,
            list(range(first_vref + i * verses_per_segment, first_vref + (i + 1) * verses_per_segment)),
        )
        for i in range(segments)
    ]
    return {"key": key, "subset": key.split("_")[0], "transcripts_json": transcripts(*spans)}


@pytest.fixture
def metadata() -> pd.DataFrame:
    """Two languages; 12 videos each in Matthew (test) and 12 in Genesis (train), 6 verses per video."""
    rows = []
    for subset in ("ase", "ins"):
        rows += [video(f"{subset}_mat_{i:02d}", MAT + i * 6) for i in range(12)]
        rows += [video(f"{subset}_gen_{i:02d}", GEN + i * 6) for i in range(12)]
    rows.append({"key": "ase_no_transcript", "subset": "ase", "transcripts_json": None})
    rows.append({"key": "ase_gen_and_mat", "subset": "ase", "transcripts_json": transcripts((0, 50, [GEN, MAT]))})
    return pd.DataFrame(rows)


# --- splits ----------------------------------------------------------------------------


def test_every_book_gets_exactly_one_split():
    splits = assign_book_splits(VREF_BOOKS)
    assert set(splits) == set(VREF_BOOKS)
    assert set(splits.values()) == {"train", "validation", "test"}


def test_split_sizes_are_close_to_the_requested_fractions():
    table = book_split_table(VREF_BOOKS, assign_book_splits(VREF_BOOKS, seed=0))
    share = table.groupby("split")["verses"].sum() / table["verses"].sum()
    # Whole books are assigned, so a split can overshoot by at most one book (Psalms is 6% of the verses).
    assert 0.10 <= share["test"] <= 0.17
    assert 0.10 <= share["validation"] <= 0.17
    assert share["train"] >= 0.66


def test_splits_are_deterministic_and_seeded():
    assert assign_book_splits(VREF_BOOKS, seed=1) == assign_book_splits(VREF_BOOKS, seed=1)
    assert assign_book_splits(VREF_BOOKS, seed=1) != assign_book_splits(VREF_BOOKS, seed=2)


def test_zero_fractions_put_everything_in_train():
    splits = assign_book_splits(VREF_BOOKS, validation_fraction=0, test_fraction=0)
    assert set(splits.values()) == {"train"}


@pytest.mark.parametrize(("validation", "test"), [(0.6, 0.5), (0.3, -0.1), (-0.1, 0.3)])
def test_bad_fractions_are_rejected(validation, test):
    with pytest.raises(ValueError, match="non-negative and sum to less than 1"):
        assign_book_splits(VREF_BOOKS, validation_fraction=validation, test_fraction=test)


def test_book_table_is_in_canonical_order_and_complete():
    table = book_split_table(VREF_BOOKS, assign_book_splits(VREF_BOOKS))
    assert table["book"].iloc[0] == "GEN"
    assert table["verses"].sum() == len(VREF_BOOKS)
    assert table.loc[table["book"] == "GEN", "verses"].item() == 1533


def test_split_for_vrefs():
    assert split_for_vrefs([GEN, GEN + 1], VREF_BOOKS, BOOK_SPLITS) == "train"
    assert split_for_vrefs([MAT], VREF_BOOKS, BOOK_SPLITS) == "test"
    assert split_for_vrefs([GEN, MAT], VREF_BOOKS, BOOK_SPLITS) == MIXED
    assert split_for_vrefs([], VREF_BOOKS, BOOK_SPLITS) is None


def test_the_same_verse_is_in_the_same_split_for_every_language(metadata):
    """The point of verse-level splits: no verse is test in one language and train in another."""
    videos, _ = units_from_metadata(metadata)
    videos = add_splits(videos, VREF_BOOKS, BOOK_SPLITS)
    verse_splits = videos[videos["split"] != MIXED].explode("vrefs").groupby("vrefs")["split"].nunique()
    assert (verse_splits == 1).all()
    assert videos.explode("vrefs").groupby("vrefs")["subset"].nunique().max() == 2


# --- units -----------------------------------------------------------------------------


def test_units_from_metadata(metadata):
    videos, segments = units_from_metadata(metadata)
    assert len(videos) == 49  # 48 regular + the mixed one; the video without transcripts is left out
    assert "ase_no_transcript" not in set(videos["video_key"])
    first = segments[segments["video_key"] == "ase_mat_00"]
    assert list(first["candidate_id"]) == ["ase_mat_00#0", "ase_mat_00#1", "ase_mat_00#2"]
    assert list(first["start_frame"]) == [0, 100, 200]
    assert first["vrefs"].iloc[1] == frozenset({MAT + 2, MAT + 3})


def test_repeated_metadata_rows_are_dropped(metadata, caplog):
    """The published shards repeat some samples; a repeat must not become a second candidate."""
    repeated = pd.concat([metadata, metadata.iloc[:3]], ignore_index=True)
    with caplog.at_level("WARNING"):
        videos, segments = units_from_metadata(repeated)
    assert "Dropping 3 repeated metadata rows" in caplog.text
    expected_videos, expected_segments = units_from_metadata(metadata)
    assert videos["candidate_id"].tolist() == expected_videos["candidate_id"].tolist()
    assert segments["candidate_id"].tolist() == expected_segments["candidate_id"].tolist()


def test_segments_are_numbered_by_start_frame_and_merge_duplicate_spans():
    row = {
        "key": "ase_x",
        "subset": "ase",
        "transcripts_json": transcripts((200, 300, [5]), (0, 100, [1]), (0, 100, [2])),
    }
    _, segments = units_from_metadata(pd.DataFrame([row]))
    assert list(segments["candidate_id"]) == ["ase_x#0", "ase_x#1"]
    assert segments["vrefs"].iloc[0] == frozenset({1, 2})
    assert segments["start_frame"].iloc[1] == 200


# Malformed annotations seen in, or possible in, the published data. Reference strings are parsed into
# vref.txt line numbers when the dataset is built (prepare_webdataset); these tests cover what reaches
# the retrieval code when that went wrong.


@pytest.mark.parametrize(
    "transcripts_json",
    [
        pytest.param("[]", id="no transcripts, as published"),
        pytest.param(transcripts((0, 100, [])), id="transcript with empty verse list"),
    ],
)
def test_video_with_a_reference_but_no_verses_is_left_out(transcripts_json, caplog):
    """The Estonian "MRK 8:31-1" (a range ending before it starts) was published with an empty transcript list."""
    rows = [
        {
            "key": "eso_mrk_8_31-1",
            "subset": "eso",
            "transcripts_json": transcripts_json,
            "metadata_json": json.dumps({"bible-ref": "MRK 8:31-1"}),
        },
        {"key": "eso_intro", "subset": "eso", "transcripts_json": "[]", "metadata_json": json.dumps({})},
        video("eso_mrk_ok", MAT, segments=1) | {"metadata_json": json.dumps({"bible-ref": "MAT 1:1"})},
    ]
    with caplog.at_level("WARNING"):
        videos, segments = units_from_metadata(pd.DataFrame(rows))
    assert videos["video_key"].tolist() == segments["video_key"].tolist() == ["eso_mrk_ok"]
    assert "no usable verses in 1 videos, e.g. eso_mrk_8_31-1" in caplog.text


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(-1, id="negative, would wrap to the last verse of vref.txt"),
        pytest.param(len(VREF_NAMES), id="past the end"),
        pytest.param("5", id="string"),
        pytest.param(5.0, id="float"),
        pytest.param(None, id="null"),
        pytest.param(True, id="bool"),
    ],
)
def test_bad_verse_entries_are_dropped_and_the_rest_kept(bad, caplog):
    row = {"key": "ase_x", "subset": "ase", "transcripts_json": transcripts((0, 100, [MAT, bad]))}
    with caplog.at_level("WARNING"):
        videos, segments = units_from_metadata(pd.DataFrame([row]))
    assert videos["vrefs"].tolist() == segments["vrefs"].tolist() == [frozenset({MAT})]
    assert "bad verse entries in 1 videos" in caplog.text


def test_verse_list_that_is_not_a_list_is_dropped(caplog):
    row = {"key": "ase_x", "subset": "ase", "transcripts_json": transcripts((0, 100, MAT))}
    with caplog.at_level("WARNING"):
        videos, segments = units_from_metadata(pd.DataFrame([row]))
    assert videos.empty and segments.empty
    assert "bad verse entries in 1 videos" in caplog.text


def test_backwards_frame_span_is_not_a_segment_but_its_verses_count_for_the_video(caplog):
    row = {"key": "ase_x", "subset": "ase", "transcripts_json": transcripts((0, 100, [MAT]), (300, 200, [MAT + 1]))}
    with caplog.at_level("WARNING"):
        videos, segments = units_from_metadata(pd.DataFrame([row]))
    assert segments["vrefs"].tolist() == [frozenset({MAT})]
    assert videos["vrefs"].tolist() == [frozenset({MAT, MAT + 1})]
    assert "backwards frame spans in 1 videos, e.g. ase_x" in caplog.text


def test_published_metadata_shape_raises_no_warnings(metadata, caplog):
    with caplog.at_level("WARNING"):
        units_from_metadata(metadata.drop(index=metadata.index[-2]))  # all but the video without transcripts
    assert caplog.text == ""


# --- candidate sets --------------------------------------------------------------------


@pytest.fixture
def units(metadata) -> tuple[pd.DataFrame, pd.DataFrame]:
    videos, segments = units_from_metadata(metadata)
    return add_splits(videos, VREF_BOOKS, BOOK_SPLITS), add_splits(segments, VREF_BOOKS, BOOK_SPLITS)


@pytest.mark.parametrize("task", ["video", "segment"])
def test_each_query_has_ten_candidates_and_one_relevant(units, task):
    candidates = build_candidate_sets(units[0] if task == "video" else units[1], task, VREF_NAMES)
    per_query = candidates.groupby("query_id")
    assert (per_query.size() == 10).all()
    assert (per_query["relevant"].sum() == 1).all()
    assert (per_query["candidate_id"].nunique() == 10).all()
    assert (per_query["subset"].nunique() == 1).all()
    assert (per_query["split"].nunique() == 1).all()
    # 2 subsets x 2 splits x 72 verses
    assert candidates["query_id"].nunique() == 288


@pytest.mark.parametrize("task", ["video", "segment"])
def test_relevant_candidate_contains_the_verse_and_negatives_do_not(units, task):
    table = units[0] if task == "video" else units[1]
    vrefs_of = dict(zip(table["candidate_id"], table["vrefs"], strict=True))
    candidates = build_candidate_sets(table, task, VREF_NAMES)
    contains = [row.vref_index in vrefs_of[row.candidate_id] for row in candidates.itertuples()]
    assert contains == list(candidates["relevant"])


def test_segment_candidates_come_from_different_videos(units):
    candidates = build_candidate_sets(units[1], "segment", VREF_NAMES)
    assert (candidates.groupby("query_id")["video_key"].nunique() == 10).all()


def test_candidates_stay_inside_the_query_split(units):
    candidates = build_candidate_sets(units[0], "video", VREF_NAMES)
    test_rows = candidates[candidates["split"] == "test"]
    assert test_rows["candidate_id"].str.contains("_mat_").all()
    assert not candidates["candidate_id"].eq("ase_gen_and_mat").any()  # spans two splits


def test_query_text_is_the_verse(units):
    candidates = build_candidate_sets(units[0], "video", VREF_NAMES)
    row = candidates[candidates["vref_index"] == GEN].iloc[0]
    assert row["vref"] == "GEN 1:1"
    assert row["query_text"].startswith("In the beginning")
    assert row["query_id"] == f"video/{row['subset']}/train/{GEN}"


def test_verses_without_english_text_are_skipped(units, caplog):
    """ACT 8:37 is cited by sign videos but has no text in the bundled English Bible."""
    act_8_37 = VREF_NAMES.index("ACT 8:37")
    assert get_bible_verse_by_vref_index(act_8_37) == ""
    videos = units[0].copy()
    first = videos.index[videos["split"] == "train"][0]
    videos.at[first, "vrefs"] = videos.at[first, "vrefs"] | {act_8_37}
    with caplog.at_level("INFO"):
        candidates = build_candidate_sets(videos, "video", VREF_NAMES)
    assert act_8_37 not in set(candidates["vref_index"])
    assert candidates["query_text"].str.len().gt(0).all()
    assert "skipped 1 queries for 1 verses with no English text" in caplog.text


def test_candidate_sets_are_reproducible(units):
    first = build_candidate_sets(units[1], "segment", VREF_NAMES, seed=4)
    second = build_candidate_sets(units[1], "segment", VREF_NAMES, seed=4)
    other = build_candidate_sets(units[1], "segment", VREF_NAMES, seed=5)
    pd.testing.assert_frame_equal(first, second)
    assert not first["candidate_id"].equals(other["candidate_id"])


def test_relevant_candidate_position_is_shuffled(units):
    candidates = build_candidate_sets(units[0], "video", VREF_NAMES)
    positions = candidates.groupby("query_id")["relevant"].apply(lambda relevant: list(relevant).index(True))
    assert positions.nunique() == 10


def test_verses_without_enough_negatives_are_skipped(units, caplog):
    few = units[0][units[0]["candidate_id"].str.contains("ase_mat_0[0-4]")]  # five videos: at most 4 negatives
    with caplog.at_level("INFO"):
        candidates = build_candidate_sets(few, "video", VREF_NAMES)
    assert candidates.empty
    assert "skipped 30 verses" in caplog.text
    assert len(build_candidate_sets(few, "video", VREF_NAMES, num_candidates=5)) == 30 * 5


def test_max_queries_per_group(units):
    candidates = build_candidate_sets(units[0], "video", VREF_NAMES, max_queries_per_group=7)
    assert (candidates.groupby(["subset", "split"])["query_id"].nunique() == 7).all()


def test_unknown_task_is_rejected(units):
    with pytest.raises(ValueError, match="Unknown task"):
        build_candidate_sets(units[0], "audio", VREF_NAMES)


# --- evaluation ------------------------------------------------------------------------


@pytest.fixture
def candidates(units) -> pd.DataFrame:
    return build_candidate_sets(units[0], "video", VREF_NAMES)


def oracle(candidates: pd.DataFrame, relevant_first: bool) -> pd.DataFrame:
    ordered = candidates.sort_values(["query_id", "relevant"], ascending=[True, not relevant_first], kind="stable")
    ordered = ordered.assign(rank=ordered.groupby("query_id").cumcount())
    return ordered[["query_id", "rank", "candidate_id"]]


def test_oracle_scores_one_and_reverse_scores_one_tenth(candidates):
    best = evaluate_rankings(candidates, oracle(candidates, relevant_first=True))
    worst = evaluate_rankings(candidates, oracle(candidates, relevant_first=False))
    assert (best["MRR"] == 1.0).all()
    assert (best["recall_at_1"] == 1.0).all()
    assert worst["MRR"].tolist() == pytest.approx([0.1] * 4)
    assert (worst["recall_at_5"] == 0.0).all()


def test_results_are_reported_per_subset_and_split(candidates):
    results = evaluate_rankings(candidates, oracle(candidates, relevant_first=True))
    assert results[["task", "subset", "split"]].values.tolist() == [
        ["video", "ase", "test"], ["video", "ase", "train"], ["video", "ins", "test"], ["video", "ins", "train"],
    ]  # fmt: skip
    assert (results["queries"] == 72).all()
    only_test = evaluate_rankings(candidates, oracle(candidates, relevant_first=True), split="test")
    assert only_test["split"].tolist() == ["test", "test"]


def test_random_baseline_is_about_harmonic_number_over_n(candidates):
    results = evaluate_rankings(candidates, random_predictions(candidates, seed=0))
    queries = results["queries"].sum()
    mrr = (results["MRR"] * results["queries"]).sum() / queries
    expected = sum(1 / position for position in range(1, 11)) / 10  # 0.2929
    assert mrr == pytest.approx(expected, abs=0.04)
    recall_at_5 = (results["recall_at_5"] * results["queries"]).sum() / queries
    assert recall_at_5 == pytest.approx(0.5, abs=0.07)


def test_random_baseline_ranks_every_candidate_once(candidates):
    predictions = random_predictions(candidates, seed=3)
    assert len(predictions) == len(candidates)
    assert not predictions.duplicated(["query_id", "candidate_id"]).any()
    pd.testing.assert_frame_equal(predictions, random_predictions(candidates, seed=3))


def test_candidates_outside_the_set_cannot_help(candidates):
    """Ranking something that is not one of the query's candidates must not push the answer up."""
    worst = oracle(candidates, relevant_first=False)
    padded = pd.concat(
        [worst.assign(rank=-1, candidate_id="not_a_candidate").drop_duplicates("query_id"), worst], ignore_index=True
    )
    results = evaluate_rankings(candidates, padded)
    assert results["MRR"].tolist() == pytest.approx([0.1] * 4)


def test_unanswered_queries_score_zero(candidates, caplog):
    predictions = oracle(candidates, relevant_first=True)
    answered = predictions[predictions["query_id"].str.startswith("video/ase/test/")]
    with caplog.at_level("WARNING"):
        results = evaluate_rankings(candidates, answered).set_index(["subset", "split"])
    assert results.loc[("ase", "test"), "MRR"] == 1.0
    assert results.loc[("ins", "train"), "MRR"] == 0.0
    assert results.loc[("ins", "train"), "queries_without_predictions"] == 72
    assert "no predictions" in caplog.text


def test_missing_prediction_column_is_a_clear_error(candidates):
    with pytest.raises(ValueError, match="candidate_id"):
        evaluate_rankings(candidates, pd.DataFrame({"query_id": [], "rank": []}))


def test_empty_split_is_an_error(candidates):
    with pytest.raises(ValueError, match="No queries"):
        evaluate_rankings(candidates, oracle(candidates, True), split="validation")


# --- command line ----------------------------------------------------------------------


def test_build_and_evaluate_from_the_command_line(metadata, tmp_path: Path):
    metadata_path = tmp_path / "metadata.parquet"
    metadata.assign(file_name="videos/x.mp4", metadata_json="{}").to_parquet(metadata_path)
    output_dir = tmp_path / "tasks"
    build_tasks.main([str(metadata_path), "--output-dir", str(output_dir), "--seed", "0"])

    assert sorted(path.name for path in output_dir.iterdir()) == [
        "book_splits.csv", "segment_ranking_candidates.csv", "video_ranking_candidates.csv",
    ]  # fmt: skip
    book_splits = pd.read_csv(output_dir / "book_splits.csv")
    assert set(book_splits["split"]) == {"train", "validation", "test"}

    candidates_csv = output_dir / "segment_ranking_candidates.csv"
    results_csv = tmp_path / "results.csv"
    evaluate.main(
        [str(candidates_csv), "--random-baseline", str(tmp_path / "random.csv"), "--output-csv", str(results_csv)]
    )
    results = pd.read_csv(results_csv)
    assert set(results["task"]) == {"segment"}
    assert results["queries"].sum() == pd.read_csv(candidates_csv)["query_id"].nunique()
    assert results["MRR"].between(0.1, 0.6).all()


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("ase_chronological_bible_translation_in_american_sign_language_cbt-049-ase-2-intro _ john announces", "intro"),
        ("ase_chronological_bible_translation_in_american_sign_language_cbt-027-ase-2-passage _ israel", "passage"),
        (
            "rsl_chronological_bible_translation_in_russian_sign_language_cbs-087-rsl-4-more_info the  church",
            "more_info",
        ),
        ("rsl_chronological_bible_translation_in_russian_sign_language_cbs-002-rsl-5-dialogue_x", "dialogue"),
        (
            "mis_chronological_bible_translation_in_kerala_sign_language_cbs-024-ker-4-more info _ golden calf",
            "more_info",
        ),
        ("mis_chronological_bible_translation_in_south_sudanese_sign_language_fgh-04-sssl-3-story _ cain", "passage"),
        ("esl_chronological_bible_translation_in_egyptian_sign_language_cbt-001-esl-3_bible_god creates", "passage"),
        ("esl_chronological_bible_translation_in_egyptian_sign_language_cbt-001-esl-1_topic_god creates", "topic"),
        ("nsp_chronological_bible_translation_in_nepali_sign_language_cbt-053-nsp-3-the birth of jesus", "passage"),
        ("nsp_chronological_bible_translation_in_nepali_sign_language_cbt-053-nsp-2-the birth of jesus", "intro"),
        ("bqn_chronological_bible_translation_in_bulgarian_sign_language_cbt-000-bqn-0 _bible timeline", "overview"),
        ("eso_the_bible_in_estonian_sign_language_luk_1_1-4", ""),
        (
            "ase_chronological_bible_translation_in_american_sign_language_119_introductions_and_passages_"
            "expanded_with_more_information_2-cbt58-introduction",
            "intro",
        ),
    ],
)
def test_video_type_reads_the_story_part_from_the_key(key, expected):
    assert video_type(key) == expected


def test_candidates_carry_the_video_type():
    metadata = pd.DataFrame([video("ase_cbt-001-ase-3-passage _ x", MAT), video("ase_mat_01", MAT + 10)])
    videos, segments = units_from_metadata(metadata)
    assert videos["video_type"].tolist() == ["passage", ""]
    assert set(segments["video_type"]) == {"passage", ""}


def test_only_scripture_videos_are_candidates_by_default(tmp_path):
    rows = [video(f"ase_cbt-{i:03d}-ase-3-passage _ x", MAT + 10 * i) for i in range(12)]
    rows += [video(f"ase_cbt-{i:03d}-ase-2-intro _ x", MAT + 10 * i) for i in range(12)]
    pd.DataFrame(rows).to_parquet(tmp_path / "metadata.parquet")

    build_tasks.main([str(tmp_path / "metadata.parquet"), "--output-dir", str(tmp_path / "default")])
    build_tasks.main([str(tmp_path / "metadata.parquet"), "--output-dir", str(tmp_path / "all"), "--all-story-parts"])

    default = pd.read_csv(tmp_path / "default" / "video_ranking_candidates.csv")
    every_part = pd.read_csv(tmp_path / "all" / "video_ranking_candidates.csv")
    assert set(default["video_type"]) == {"passage"}
    assert set(every_part["video_type"]) == {"passage", "intro"}
    assert default["video_name"].str.fullmatch(r"ase cbt \d{3} passage").all()


def test_subsets_without_enough_test_videos_become_test_only():
    videos = pd.DataFrame(
        {
            "subset": ["big"] * 12 + ["small"] * 3,
            "split": ["test"] * 10 + ["train"] * 2 + ["test", "train", None],
        }
    )
    assert build_tasks.unseen_language_subsets(videos, min_test_videos=10) == {"small"}

    moved = build_tasks.move_to_unseen_language(videos, {"small"})
    assert moved["split"].tolist()[:12] == videos["split"].tolist()[:12]
    assert moved["split"].tolist()[12:14] == [build_tasks.UNSEEN_LANGUAGE] * 2
    assert pd.isna(moved["split"].iloc[14])


def test_build_tasks_puts_a_small_language_in_the_unseen_language_split(tmp_path):
    jhn = VREF_NAMES.index("JHN 1:1")  # a test book with the default seed
    rows = [video(f"ase_jhn_{i:02d}", jhn + 10 * i) for i in range(12)]
    rows += [video(f"mzy_gen_{i:02d}", GEN + 10 * i) for i in range(12)]  # no test-book videos
    pd.DataFrame(rows).to_parquet(tmp_path / "metadata.parquet")

    build_tasks.main([str(tmp_path / "metadata.parquet"), "--output-dir", str(tmp_path / "default")])
    build_tasks.main(
        [str(tmp_path / "metadata.parquet"), "--output-dir", str(tmp_path / "off"), "--no-unseen-language-split"]
    )

    default = pd.read_csv(tmp_path / "default" / "video_ranking_candidates.csv")
    off = pd.read_csv(tmp_path / "off" / "video_ranking_candidates.csv")
    assert set(default.loc[default["subset"] == "mzy", "split"]) == {build_tasks.UNSEEN_LANGUAGE}
    assert build_tasks.UNSEEN_LANGUAGE not in set(off["split"])
    assert set(default.loc[default["subset"] == "ase", "split"]) == set(off.loc[off["subset"] == "ase", "split"])


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (
            "mzy_chronological_bible_translation_in_mozambican_sign_language_cbt-035-mzy-2_intro_jesus is born",
            "mzy cbt 035 intro",
        ),
        (
            "rsl_chronological_bible_translation_in_russian_sign_language_cbs-036-rsl-3-passage _ three men",
            "rsl cbs 036 passage",
        ),
        (
            "mis_chronological_bible_translation_in_kerala_sign_language_cbs-024-ker-5-dialogue _ golden calf",
            "ker cbs 024 dialogue",
        ),
        (
            "mis_chronological_bible_translation_in_south_sudanese_sign_language_kgh-22-sssl-4-more info _ x",
            "sssl kgh 022 more_info",
        ),
        (
            "mis_chronological_bible_translation_in_west_bengal_sign_language_cbt-bt-085-mis-3_bible_pilate",
            "mis cbt 085 passage",
        ),
        (
            "ase_chronological_bible_translation_in_american_sign_language_119_introductions_and_passages_cbt-063-ase-3-passage _ x",
            "ase cbt 063 passage",
        ),
        (
            "ase_chronological_bible_translation_in_american_sign_language_119_introductions_and_passages_"
            "expanded_with_more_information_cbt-091-2-intro _ stephen",
            "ase cbt 091 intro expanded",
        ),
        (
            "ase_chronological_bible_translation_in_american_sign_language_119_introductions_and_passages_"
            "expanded_with_more_information_3-cbt58-passage",
            "ase cbt 058 passage expanded",
        ),
        ("eth_chronological_bible_translation_in_ethiopian_sign_language_042-5_dialogue-etsl", "eth 042 dialogue"),
        ("eso_the_bible_in_estonian_sign_language_mrk_8_31-1", "eso MRK 8:31-1"),
        ("eso_the_bible_in_estonian_sign_language_luk_1_1-4", "eso LUK 1:1-4"),
        ("xyz_something_else", "xyz_something_else"),
    ],
)
def test_video_name_is_short_and_readable(key, expected):
    assert video_name(key) == expected


def test_transcripts_with_null_frames_are_not_segments():
    metadata = pd.DataFrame(
        [{"key": "ase_x", "subset": "ase", "transcripts_json": json.dumps(
            [{"start_frame": None, "end_frame": None, "biblenlp-vref": [MAT]},
             {"start_frame": 0, "end_frame": 9, "biblenlp-vref": [MAT + 1]}]
        )}]
    )  # fmt: skip
    videos, segments = units_from_metadata(metadata)
    assert videos["vrefs"].tolist() == [frozenset({MAT, MAT + 1})]
    assert segments["vrefs"].tolist() == [frozenset({MAT + 1})]
