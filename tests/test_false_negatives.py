import numpy as np
import pandas as pd
import pytest

from sign_bibles_dataset.tasks.text2video.retrieval.evaluate import evaluate_rankings, graded_ndcg
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.compare_models import HAND_LABELS, auc
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.grade import grade
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.import_review import merge_review
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.measure import summarise
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import (
    aland_parallel_pairs,
    expand_range,
    load_openbible_cross_references,
    neighbours,
    osis_label,
    read_text_fabric_feature,
)

ORDER = ["GEN 1:1", "GEN 1:2", "GEN 1:3", "JHN 1:1"]
ENGLISH_MAP = {label: (i,) for i, label in enumerate(ORDER)}
POSITION = {label: i for i, label in enumerate(ORDER)}


def test_osis_label():
    assert osis_label("1Sam.31.4") == "1SA 31:4"
    assert osis_label("John.3.16") == "JHN 3:16"


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("GEN 1:1", "GEN 1:3", ["GEN 1:1", "GEN 1:2", "GEN 1:3"]),
        ("GEN 1:2", "GEN 1:2", ["GEN 1:2"]),
        ("GEN 1:3", "GEN 1:1", ["GEN 1:3"]),  # backwards: the start only
        ("GEN 1:2", "GEN 9:9", ["GEN 1:2"]),  # unknown end
        ("GEN 9:9", "GEN 1:2", []),  # unknown start
    ],
)
def test_expand_range(start, end, expected):
    assert expand_range(start, end, ORDER, POSITION) == expected


def test_cross_references_are_undirected_expanded_and_keep_the_highest_votes(tmp_path):
    path = tmp_path / "cross_references.txt"
    path.write_text(
        "From Verse\tTo Verse\tVotes\t#header\n"
        "Gen.1.1\tGen.1.2-Gen.1.3\t5\n"
        "Gen.1.2\tGen.1.1\t9\n"
        "Gen.1.1\tGen.1.1\t50\n"  # a verse to itself is dropped
        "John.1.1\tGen.1.1\t-3\n"
        "Rev.1.1\tGen.1.1\t7\n",  # not in the map
        encoding="utf-8",
    )
    pairs = load_openbible_cross_references(path, ENGLISH_MAP)
    assert pairs == {frozenset({0, 1}): 9, frozenset({0, 2}): 5, frozenset({3, 0}): -3}


def test_read_text_fabric_feature(tmp_path):
    path = tmp_path / "f.tf"
    path.write_text("@node\n@valueType=str\n\n1\tMatthew\nMatthew\n5-6,8\tMark\nLuke\n", encoding="utf-8")
    assert read_text_fabric_feature(path) == {1: "Matthew", 2: "Matthew", 5: "Mark", 6: "Mark", 8: "Mark", 9: "Luke"}


def test_aland_pairs_only_join_different_gospels():
    books = ["MAT", "MAT", "MRK", "LUK"]
    pairs = aland_parallel_pairs({0: {10}, 1: {10}, 2: {10}, 3: {11}}, books)
    assert pairs == {frozenset({0, 2}), frozenset({1, 2})}
    assert neighbours(pairs) == {0: {2}, 1: {2}, 2: {0, 1}}


def test_summary_counts_queries_with_any_flagged_negative():
    negatives = pd.DataFrame(
        {
            "task": ["video"] * 4,
            "split": ["test", "test", "test", "train"],
            "query_id": ["q1", "q1", "q2", "q3"],
            "aland_vref": [None, "MRK 1:1", None, None],
            "max_sim": [0.9, 0.1, 0.1, 0.82],
            "xref_votes": [None, 3, None, 30],
        }
    )
    table = summarise(negatives).loc["video"]
    assert table.loc["test", "queries"] == 2
    assert table.loc["test", "aland"] == 50
    assert table.loc["test", "sim>=0.85"] == 50
    assert table.loc["train+validation", "sim>=0.80"] == 100
    assert table.loc["train+validation", "xref>=20"] == 100
    assert table.loc["test", "xref>=1"] == 50


def test_auc():
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0]), np.array([1.0])) == 0.5


def test_hand_labels_ship_with_the_package():
    labels = pd.read_csv(HAND_LABELS, dtype=str, keep_default_na=False)
    assert len(labels) == 48
    assert set(labels["label"]) == {"A", "B", "C", "D"}  # the earlier scale, kept for the record
    assert set(labels["relevance"]) <= {"0", "1", "2", "3"}
    assert set(labels["low_information"]) <= {"yes", "no"}
    assert set(labels["relevance_status"]) <= {"proposed", "reviewed"}


def _review(labels, **changes):
    """A review-page CSV for ``labels``: proposals kept, except ``changes`` (row index -> level)."""
    review = pd.DataFrame(
        {
            "query": labels["query"],
            "negative_verse": labels["negative_verse"],
            "proposed_relevance": labels["relevance"],
            "relevance": "",
            "low_information": labels["low_information"],
            "note": "",
        }
    )
    for index, level in changes.items():
        review.loc[int(index.removeprefix("row")), ["relevance", "note"]] = [level, "changed"]
    return review.iloc[::-1]  # order must not matter


def test_import_review_takes_reviewer_levels_and_keeps_proposals():
    labels = pd.read_csv(HAND_LABELS, dtype=str, keep_default_na=False)
    merged = merge_review(labels, _review(labels, row0="0", row1=labels.loc[1, "relevance"]))
    assert merged.loc[0, "relevance"] == "0"
    assert merged.loc[0, "relevance_note"] == "changed"
    assert list(merged.loc[:1, "relevance_status"]) == ["reviewed", "reviewed"]  # confirming counts as reviewed
    assert (merged.loc[2:, "relevance_status"] == "proposed").all()
    assert (merged.loc[2:, "relevance"] == labels.loc[2:, "relevance"]).all()
    assert list(merged.columns[: len(labels.columns)]) == list(labels.columns)


@pytest.mark.parametrize(
    "spoil",
    [
        lambda r: r.iloc[1:],  # a pair missing
        lambda r: pd.concat([r, r.iloc[:1]]),  # a pair twice
        lambda r: r.assign(relevance=["4"] + [""] * (len(r) - 1)),  # not a level
        lambda r: r.drop(columns="note"),
    ],
)
def test_import_review_rejects_bad_sheets(spoil):
    labels = pd.read_csv(HAND_LABELS, dtype=str, keep_default_na=False)
    with pytest.raises(ValueError):
        merge_review(labels, spoil(_review(labels)))


def _candidates(relevance=None):
    df = pd.DataFrame(
        {
            "task": "video",
            "query_id": "q",
            "subset": "ase",
            "split": "test",
            "candidate_id": ["pos", "parallel", "other"],
            "relevant": [True, False, False],
        }
    )
    if relevance is not None:
        df["relevance"] = relevance
    return df


def _ranking(*candidate_ids):
    return pd.DataFrame({"query_id": "q", "rank": range(len(candidate_ids)), "candidate_id": candidate_ids})


def test_graded_ndcg_rewards_a_parallel_ranked_above_an_unrelated_video():
    graded = _candidates([3, 2, 0])
    parallel_second = evaluate_rankings(graded, _ranking("pos", "parallel", "other"))["NDCG@10"].item()
    parallel_last = evaluate_rankings(graded, _ranking("pos", "other", "parallel"))["NDCG@10"].item()
    assert parallel_second == pytest.approx(1.0)
    assert parallel_last < parallel_second
    # MRR only counts the candidate that contains the verse.
    assert evaluate_rankings(graded, _ranking("parallel", "pos", "other"))["MRR"].item() == 0.5


def test_ndcg_without_grades_counts_only_the_relevant_candidate():
    binary = evaluate_rankings(_candidates(), _ranking("pos", "other", "parallel"))["NDCG@10"].item()
    assert binary == pytest.approx(1.0)
    assert graded_ndcg([["b", "a"]], [{"a": 3, "b": 0}])[0] == pytest.approx(1 / np.log2(3))
    assert graded_ndcg([[]], [{"a": 3}]) == [0.0]


def test_grade_marks_aland_and_near_identical_negatives():
    candidates = pd.DataFrame(
        {
            "query_id": ["q1"] * 4 + ["q2"],
            "candidate_id": ["pos", "aland", "close", "far", "aland"],
            "relevant": [True, False, False, False, True],
        }
    )
    negatives = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q1"],
            "candidate_id": ["aland", "close", "far"],
            "vref": ["MAT 1:1"] * 3,
            "aland_vref": ["MRK 1:1", None, None],
            "max_sim": [0.2, 0.9, 0.84],
            "max_sim_vref": ["MRK 1:2", "GEN 1:1", "GEN 2:1"],
        }
    )
    assert grade(candidates, negatives).tolist() == [3, 2, 2, 0, 3]
    # A hand level for the pair (query verse, negative's closest verse) wins, up or down.
    hand = {("MAT 1:1", "GEN 1:1"): 1, ("MAT 1:1", "GEN 2:1"): 3}
    assert grade(candidates, negatives, hand_levels=hand).tolist() == [3, 2, 1, 3, 3]


def test_shipped_hand_levels_are_on_the_0_to_3_scale():
    from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.grade import load_hand_levels

    levels = load_hand_levels()
    assert len(levels) == 48
    assert set(levels.values()) == {0, 1, 2, 3}


def test_a_verse_english_splits_differently_links_each_of_its_lines(tmp_path):
    path = tmp_path / "cross_references.txt"
    path.write_text("header\nGen.1.1\tJohn.1.1\t4\n", encoding="utf-8")
    pairs = load_openbible_cross_references(path, {"GEN 1:1": (0, 1), "JHN 1:1": (7,)})
    assert pairs == {frozenset({0, 7}): 4, frozenset({1, 7}): 4}


def test_empty_relevance_grades_are_an_error():
    with pytest.raises(ValueError, match="empty rows"):
        evaluate_rankings(_candidates([3, None, 0]), _ranking("pos", "parallel", "other"))


def test_plots_draw_from_the_summary_and_hand_labels(tmp_path):
    pytest.importorskip("matplotlib")
    from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives import plots

    negatives = pd.DataFrame(
        {
            "task": ["video"] * 3,
            "split": ["test", "test_unseen_language", "train"],
            "query_id": ["q1", "q2", "q3"],
            "aland_vref": [None, "MRK 1:1", None],
            "max_sim": [0.9, 0.1, 0.82],
            "xref_votes": [None, 3, 30],
        }
    )
    summary_csv = tmp_path / "summary.csv"
    summarise(negatives).reset_index().to_csv(summary_csv, index=False)  # the file measure.py writes
    for fig in (plots.flag_rates(pd.read_csv(summary_csv)), plots.hand_label_bands(pd.read_csv(HAND_LABELS))):
        fig.savefig(tmp_path / "figure.png")
        assert (tmp_path / "figure.png").stat().st_size > 0


def test_parallels_without_verse_text_are_still_flagged():
    from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.measure import flag_negatives
    from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import Relations

    candidates = {
        "video": pd.DataFrame(
            {
                "query_id": ["q"],
                "subset": ["ase"],
                "split": ["test"],
                "vref_index": [0],
                "vref": ["MAT 18:9"],
                "candidate_id": ["v"],
                "relevant": [False],
            }
        )
    }
    units = {"video": {"v": frozenset({1, 2})}}  # verse 1 has no text, so no embedding
    embeddings = {0: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}
    relations = Relations(cross_references={}, cross_reference_votes={0: {1: 30}}, aland={0: {1}}, aland_pairs=set())
    row = flag_negatives(candidates, units, embeddings, relations, ["MAT 18:9", "MRK 9:44", "MRK 9:45"], ["MAT"] * 3)
    assert row["aland_vref"].item() == "MRK 9:44"
    assert row["xref_vref"].item() == "MRK 9:44"
    assert row["max_sim_vref"].item() == "MRK 9:45"
    assert row["n_verses"].item() == 2


def test_embedding_cache_grows_instead_of_being_replaced(tmp_path, monkeypatch):
    import sys
    import types

    from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives import embeddings

    embedded = []

    class FakeEncoder:
        def __init__(self, model_name, threads=None):
            pass

        def embed(self, texts, batch_size):
            embedded.extend(texts)
            return [np.array([1.0, float(len(text))]) for text in texts]

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeEncoder))
    first = embeddings.embed_verses([0, 1], "org/model", tmp_path)
    second = embeddings.embed_verses([1, 2], "org/model", tmp_path)
    assert len(embedded) == 3  # verse 1 came from the cache
    assert set(second) == {0, 1, 2}
    assert np.allclose(second[0], first[0])
    assert set(embeddings.load_embeddings("org/model", tmp_path)) == {0, 1, 2}
