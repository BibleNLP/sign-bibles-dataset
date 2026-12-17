"""
Generate baseline predictions from the ground truth (for testing the evaluator).

Candidates for a query are the segments of that query's own video: ``seg_idx``
restarts at 0 in every video, so segments from different videos must not be
pooled.
"""

import argparse
import logging
import random
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MODES = ("random", "perfect", "wrong", "half_right")
REQUIRED_COLUMNS = {"seg_idx", "query_text", "video_id", "start_frame", "end_frame"}


def _rank(relevant: list[int], non_relevant: list[int], mode: str, rng: random.Random) -> list[int]:
    if mode == "random":
        ranked = relevant + non_relevant
        rng.shuffle(ranked)
        return ranked
    if mode == "perfect":
        return relevant + non_relevant
    if mode == "wrong":
        return non_relevant + relevant
    if mode == "half_right":
        relevant, non_relevant = relevant.copy(), non_relevant.copy()
        rng.shuffle(relevant)
        rng.shuffle(non_relevant)
        ranked = []
        while relevant or non_relevant:
            if (len(ranked) % 2 == 0 and relevant) or not non_relevant:
                ranked.append(relevant.pop())
            else:
                ranked.append(non_relevant.pop())
        return ranked
    raise ValueError(f"Unknown mode: {mode}")


def generate_predictions(df: pd.DataFrame, k: int | None, mode: str, seed: int | None = None) -> pd.DataFrame:
    """Rank each video's segments for each of its queries; keep the top ``k`` (all if None)."""
    rng = random.Random(seed)
    segments_by_video = {
        video_id: sorted(segments.unique()) for video_id, segments in df.groupby("video_id")["seg_idx"]
    }

    rows = []
    for (video_id, query), group in df.groupby(["video_id", "query_text"]):
        relevant = sorted(group["seg_idx"].unique())
        non_relevant = [idx for idx in segments_by_video[video_id] if idx not in relevant]
        ranked = _rank(relevant, non_relevant, mode, rng)[:k]
        rows.extend(
            {"video_id": video_id, "query_text": query, "rank": rank, "seg_idx": seg_idx}
            for rank, seg_idx in enumerate(ranked)
        )
    return pd.DataFrame(rows, columns=["video_id", "query_text", "rank", "seg_idx"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate fake predictions using known answers")
    parser.add_argument("input_csv", type=Path, help="Path to ground-truth CSV")
    parser.add_argument("--k", type=int, default=10, help="Number of predictions per query")
    parser.add_argument("--mode", choices=MODES, help="Default: every mode")
    parser.add_argument("--seed", type=int, help="Seed for the random and half_right modes")
    parser.add_argument("--output-path", type=Path, default=Path("example_predictions"), help="Output directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    df = pd.read_csv(args.input_csv)
    if not REQUIRED_COLUMNS.issubset(df.columns):
        raise ValueError(f"Input CSV must contain columns: {sorted(REQUIRED_COLUMNS)}")

    args.output_path.mkdir(parents=True, exist_ok=True)
    for mode in [args.mode] if args.mode else MODES:
        output_csv = args.output_path / f"{mode}_predictions.csv"
        generate_predictions(df, args.k, mode, seed=args.seed).to_csv(output_csv, index=False)
        logger.info("Saved %s predictions to %s", mode, output_csv)


if __name__ == "__main__":
    main()
