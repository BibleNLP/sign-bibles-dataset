"""Tests for the segment-ranking evaluator and its baseline prediction generator."""

import math
import random
from pathlib import Path

import pandas as pd
import pytest

from sign_bibles_dataset.tasks.text2video.rank_segments_in_video.evaluate_predictions import (
    evaluate,
    evaluate_prediction,
    main,
    prepare_predictions,
    prepare_references,
    score_queries,
    score_query,
)
from sign_bibles_dataset.tasks.text2video.rank_segments_in_video.predict_by_cheating import (
    generate_predictions,
)

KS = (1, 5, 10)


def ground_truth(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["video_id", "query_text", "seg_idx"])
    df["start_frame"] = df["seg_idx"] * 100
    df["end_frame"] = df["start_frame"] + 100
    return df


def predictions(rows: list[tuple[str, str, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["video_id", "query_text", "rank", "seg_idx"])


@pytest.fixture
def one_video() -> pd.DataFrame:
    """Four segments; the query 'silly' is relevant to segments 0 and 2 (the README example)."""
    return ground_truth([("v1", "silly", 0), ("v1", "castle", 1), ("v1", "silly", 2), ("v1", "parrot", 3)])


# --- single-query metrics, checked against values worked out by hand -----------------


def test_first_place_scores_one():
    scores = score_query([7, 1, 2, 3], {7}, KS)
    assert scores["MRR"] == 1.0
    assert scores["MAP"] == 1.0
    assert scores["NDCG"] == 1.0
    assert scores["precision_at_1"] == 1.0
    assert scores["recall_at_1"] == 1.0
    assert scores["precision_at_5"] == pytest.approx(1 / 5)


def test_last_place_scores_one_over_n():
    scores = score_query([1, 2, 3, 7], {7}, KS)
    assert scores["MRR"] == pytest.approx(1 / 4)
    assert scores["MAP"] == pytest.approx(1 / 4)
    assert scores["NDCG"] == pytest.approx(1 / math.log2(5))
    assert scores["precision_at_1"] == 0.0
    assert scores["recall_at_1"] == 0.0
    assert scores["recall_at_5"] == 1.0


def test_rank_order_changes_the_score():
    """Regression: every prediction used to get score 1.0, so order did not matter."""
    best = score_query([7, 1, 2, 3], {7}, KS)["MRR"]
    worst = score_query([1, 2, 3, 7], {7}, KS)["MRR"]
    assert best > worst


def test_two_relevant_segments():
    # relevant at positions 1 and 3
    scores = score_query([0, 1, 2, 3], {0, 2}, KS)
    assert scores["MRR"] == 1.0
    assert scores["MAP"] == pytest.approx((1 / 1 + 2 / 3) / 2)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert scores["NDCG"] == pytest.approx((1 / math.log2(2) + 1 / math.log2(4)) / ideal)
    assert scores["recall_at_1"] == pytest.approx(1 / 2)
    assert scores["recall_at_5"] == 1.0


def test_recall_counts_relevant_segments_that_were_not_predicted():
    """Regression: recall used to be divided by the relevant segments among the predictions."""
    scores = score_query([0, 1], {0, 2, 5, 9}, KS)
    assert scores["recall_at_10"] == pytest.approx(1 / 4)
    assert scores["MAP"] == pytest.approx(1 / 4)
    assert scores["NDCG"] < 1.0


def test_no_relevant_segment_predicted_scores_zero():
    scores = score_query([1, 2, 3], {7}, KS)
    assert all(value == 0.0 for value in scores.values())


def test_query_without_relevant_segments_is_rejected():
    with pytest.raises(ValueError, match="at least one relevant"):
        score_query([1, 2], set(), KS)


# --- queries are (video_id, query_text) ------------------------------------------------


def test_same_text_in_two_videos_is_two_queries():
    """Regression: grouping by query_text alone merged segments from different videos."""
    gt = ground_truth(
        [("v1", "In the beginning", 0), ("v1", "other", 1), ("v2", "x", 0), ("v2", "In the beginning", 3)]
    )
    references = prepare_references(gt)
    assert references[("v1", "In the beginning")] == {0}
    assert references[("v2", "In the beginning")] == {3}

    # v1 is answered perfectly; v2 ranks its relevant segment (3) last of four.
    preds = predictions(
        [("v1", "In the beginning", 0, 0), ("v1", "In the beginning", 1, 1)]
        + [("v2", "In the beginning", rank, seg) for rank, seg in enumerate([0, 1, 2, 3])]
        + [("v1", "other", 0, 1), ("v2", "x", 0, 0)]
    )
    results = evaluate(references, prepare_predictions(preds), KS)
    assert results["queries"].item() == 4
    assert results["MRR"].item() == pytest.approx((1 + 1 / 4 + 1 + 1) / 4)


def test_missing_video_id_column_is_a_clear_error():
    with pytest.raises(ValueError, match="video_id"):
        prepare_predictions(pd.DataFrame({"query_text": ["a"], "rank": [0], "seg_idx": [0]}))
    with pytest.raises(ValueError, match="video_id"):
        prepare_references(pd.DataFrame({"query_text": ["a"], "seg_idx": [0]}))


# --- predictions handling --------------------------------------------------------------


def test_predictions_are_ordered_by_rank_not_file_order():
    preds = predictions([("v1", "q", 2, 30), ("v1", "q", 0, 10), ("v1", "q", 1, 20)])
    assert prepare_predictions(preds)[("v1", "q")] == [10, 20, 30]


def test_repeated_segment_keeps_best_position():
    preds = predictions([("v1", "q", 0, 10), ("v1", "q", 1, 20), ("v1", "q", 2, 10)])
    assert prepare_predictions(preds)[("v1", "q")] == [10, 20]


def test_tied_ranks_keep_file_order_and_warn(caplog):
    preds = predictions([("v1", "q", 0, 10), ("v1", "q", 1, 30), ("v1", "q", 1, 20)])
    with caplog.at_level("WARNING"):
        assert prepare_predictions(preds)[("v1", "q")] == [10, 30, 20]
    assert "tied ranks" in caplog.text


def test_unanswered_query_scores_zero(one_video, caplog):
    """Regression: queries without predictions used to be left out of the average."""
    references = prepare_references(one_video)
    preds = predictions([("v1", "castle", 0, 1)])
    with caplog.at_level("WARNING"):
        results = evaluate(references, prepare_predictions(preds), KS)
    assert results["queries"].item() == 3
    assert results["queries_without_predictions"].item() == 2
    assert results["MRR"].item() == pytest.approx(1 / 3)
    assert "no predictions" in caplog.text


def test_predictions_for_unknown_queries_are_ignored(one_video, caplog):
    references = prepare_references(one_video)
    perfect = prepare_predictions(generate_predictions(one_video, None, "perfect"))
    perfect[("v9", "not in ground truth")] = [0, 1, 2]
    with caplog.at_level("WARNING"):
        results = evaluate(references, perfect, KS)
    assert results["MRR"].item() == 1.0
    assert "not in the ground truth" in caplog.text


def test_empty_ground_truth_is_an_error():
    with pytest.raises(ValueError, match="no queries"):
        evaluate({}, {}, KS)


# --- baselines: perfect, reversed, random ----------------------------------------------


def single_relevant_ground_truth(videos: int, segments: int) -> pd.DataFrame:
    return ground_truth(
        [(f"v{video}", f"verse {video}-{seg}", seg) for video in range(videos) for seg in range(segments)]
    )


def test_perfect_predictions_score_one(one_video):
    results = evaluate(
        prepare_references(one_video), prepare_predictions(generate_predictions(one_video, None, "perfect")), KS
    )
    assert results["MRR"].item() == 1.0
    assert results["MAP"].item() == 1.0
    assert results["NDCG"].item() == 1.0
    assert results["precision_at_1"].item() == 1.0


def test_reversed_predictions_score_one_over_n():
    n = 8
    gt = single_relevant_ground_truth(videos=3, segments=n)
    results = evaluate(prepare_references(gt), prepare_predictions(generate_predictions(gt, None, "wrong")), KS)
    assert results["MRR"].item() == pytest.approx(1 / n)
    assert results["precision_at_1"].item() == 0.0
    assert results["avg_segments_ranked"].item() == n


def test_random_predictions_score_about_harmonic_number_over_n():
    n = 10
    gt = single_relevant_ground_truth(videos=300, segments=n)
    results = evaluate(
        prepare_references(gt), prepare_predictions(generate_predictions(gt, None, "random", seed=0)), KS
    )
    expected_mrr = sum(1 / position for position in range(1, n + 1)) / n  # H_n / n = 0.2929
    assert results["MRR"].item() == pytest.approx(expected_mrr, abs=0.02)
    assert results["precision_at_1"].item() == pytest.approx(1 / n, abs=0.02)
    assert results["recall_at_5"].item() == pytest.approx(5 / n, abs=0.03)


def test_random_predictions_are_reproducible_with_a_seed(one_video):
    first = generate_predictions(one_video, None, "random", seed=3)
    second = generate_predictions(one_video, None, "random", seed=3)
    pd.testing.assert_frame_equal(first, second)


def test_candidates_come_from_the_query_video_only():
    """Regression: candidates used to be every seg_idx in the file, across videos."""
    gt = ground_truth([("short", "a", 0), ("short", "b", 1)] + [("long", f"q{seg}", seg) for seg in range(6)])
    preds = generate_predictions(gt, None, "random", seed=1)
    short = preds[preds["video_id"] == "short"]
    assert set(short["seg_idx"]) == {0, 1}
    assert short.groupby("query_text")["seg_idx"].count().tolist() == [2, 2]


def test_k_truncates_predictions(one_video):
    preds = generate_predictions(one_video, 2, "perfect")
    assert preds.groupby(["video_id", "query_text"])["seg_idx"].count().max() == 2


def test_half_right_ranks_every_segment_once(one_video):
    preds = generate_predictions(one_video, None, "half_right", seed=0)
    for _, group in preds.groupby(["video_id", "query_text"]):
        assert sorted(group["seg_idx"]) == [0, 1, 2, 3]


def test_unknown_mode_is_rejected(one_video):
    with pytest.raises(ValueError, match="Unknown mode"):
        generate_predictions(one_video, None, "psychic")


# --- files and command line ------------------------------------------------------------


@pytest.fixture
def csvs(tmp_path: Path, one_video: pd.DataFrame) -> tuple[Path, Path]:
    gt_path = tmp_path / "ground_truth.csv"
    pred_path = tmp_path / "predictions.csv"
    one_video.to_csv(gt_path, index=False)
    generate_predictions(one_video, None, "perfect").to_csv(pred_path, index=False)
    return gt_path, pred_path


def test_evaluate_prediction_reads_csvs(csvs):
    results = evaluate_prediction(*csvs)
    assert list(results.columns) == [
        "precision_at_1", "recall_at_1", "precision_at_5", "recall_at_5", "precision_at_10", "recall_at_10",
        "MRR", "MAP", "NDCG", "avg_segments_ranked", "queries", "queries_without_predictions",
    ]  # fmt: skip
    assert results["MRR"].item() == 1.0


def test_main_writes_default_output_next_to_predictions(csvs):
    """Regression: without --output_csv nothing was written; with it, main raised NameError."""
    gt_path, pred_path = csvs
    main([str(gt_path), str(pred_path)])
    written = pd.read_csv(pred_path.parent / "evaluation_results.csv")
    assert written["MRR"].item() == 1.0


def test_main_writes_requested_output(csvs, tmp_path):
    gt_path, pred_path = csvs
    output = tmp_path / "out" / "scores.csv"
    output.parent.mkdir()
    main([str(gt_path), str(pred_path), "--output_csv", str(output), "--ks", "1", "3"])
    assert {"precision_at_3", "recall_at_3"} <= set(pd.read_csv(output).columns)


# --- agreement with torchmetrics -------------------------------------------------------


def test_matches_torchmetrics_when_every_segment_is_ranked():
    """With strictly decreasing scores and all candidates ranked, torchmetrics must agree."""
    torch = pytest.importorskip("torch")
    retrieval = pytest.importorskip("torchmetrics.retrieval")

    gt = ground_truth(
        [(f"v{video}", f"verse {video}-{seg % 5}", seg) for video in range(20) for seg in range(9)]
    )  # 5 queries per video, most with two relevant segments
    preds = generate_predictions(gt, None, "random", seed=11)
    references = prepare_references(gt)
    ours = evaluate(references, prepare_predictions(preds), KS)

    scores, targets, indexes = [], [], []
    for query_number, ((video_id, query), group) in enumerate(preds.groupby(["video_id", "query_text"])):
        for rank, seg_idx in zip(group["rank"], group["seg_idx"], strict=True):
            scores.append(1 / (rank + 1))
            targets.append(int(seg_idx in references[(video_id, query)]))
            indexes.append(query_number)
    scores, targets, indexes = torch.tensor(scores), torch.tensor(targets), torch.tensor(indexes)

    theirs = {
        "MRR": retrieval.RetrievalMRR(),
        "MAP": retrieval.RetrievalMAP(),
        "NDCG": retrieval.RetrievalNormalizedDCG(),
        "precision_at_1": retrieval.RetrievalPrecision(top_k=1),
        "precision_at_5": retrieval.RetrievalPrecision(top_k=5),
        "recall_at_1": retrieval.RetrievalRecall(top_k=1),
        "recall_at_5": retrieval.RetrievalRecall(top_k=5),
    }
    for name, metric in theirs.items():
        assert ours[name].item() == pytest.approx(metric(scores, targets, indexes=indexes).item(), abs=1e-6), name


# --- agreement with the textbook definitions --------------------------------------------


def _textbook_scores(ranked, relevant, ks):
    """The TREC definitions written out, to catch a pytrec_eval upgrade that changes results."""
    hits = [segment in relevant for segment in ranked]
    hit_positions = [position for position, hit in enumerate(hits, start=1) if hit]
    scores = {}
    for k in ks:
        scores[f"precision_at_{k}"] = sum(hits[:k]) / k
        scores[f"recall_at_{k}"] = sum(hits[:k]) / len(relevant)
    scores["MRR"] = 1 / hit_positions[0] if hit_positions else 0.0
    scores["MAP"] = sum(n / position for n, position in enumerate(hit_positions, start=1)) / len(relevant)
    ideal = sum(1 / math.log2(position + 1) for position in range(1, len(relevant) + 1))
    scores["NDCG"] = sum(1 / math.log2(position + 1) for position in hit_positions) / ideal
    return scores


def test_matches_textbook_definitions_on_truncated_rankings():
    """Every metric, per query, including rankings that stop before every relevant segment."""
    rng = random.Random(1)
    rankings, relevant_sets = [], []
    for _ in range(500):
        n = rng.randint(1, 40)
        relevant_sets.append(set(rng.sample(range(n), rng.randint(1, min(6, n)))))
        rankings.append(rng.sample(range(n), rng.randint(0, n)))  # 0: an unanswered query

    for ranked, relevant, ours in zip(rankings, relevant_sets, score_queries(rankings, relevant_sets, KS), strict=True):
        expected = _textbook_scores(ranked, relevant, KS)
        for name, value in expected.items():
            assert ours[name] == pytest.approx(value, abs=1e-9), (ranked, relevant, name)
