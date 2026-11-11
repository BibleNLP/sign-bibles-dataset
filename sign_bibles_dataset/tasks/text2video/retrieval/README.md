# Verse-to-video retrieval tasks

Draft implementation of the two retrieval tasks, built from dataset metadata only (no video is read).

| Task | Query | Candidates (10, one relevant) | Issue |
|---|---|---|---|
| `video` | a verse of text | whole videos from the same language subset and split | #35 |
| `segment` | a verse of text | segments from 10 different videos of the same subset and split | #34 |

Negatives never contain the query verse.

## Splits

Splits are by verse, not by video: every Bible book belongs to one split (`splits.py`), and a video or
segment takes the split of the verses it covers. The same verse is therefore in the same split in every
language. A video or segment whose verses fall in more than one split is left out.

Books are shuffled with a seed and dealt to test, then validation, until each holds about 10% of the
verses in `vref.txt`. The result is written to `book_splits.csv`.

## Building

```
python -m sign_bibles_dataset.tasks.text2video.retrieval.build_tasks metadata.parquet --output-dir retrieval_tasks
```

`metadata.parquet` is the file written by `webdataset_to_videofolder.py`. Outputs:

* `book_splits.csv`: book, split, verses
* `video_ranking_candidates.csv`, `segment_ranking_candidates.csv`: one row per (query, candidate) with
  `query_id`, `subset`, `split`, `vref`, `query_text`, `candidate_id`, `video_key`, `start_frame`,
  `end_frame`, `relevant`. A segment's `candidate_id` is `<video key>#<segment number>`.

The candidate sets are sampled with `--seed` and are meant to be published as files, so that every
system is scored on the same sets.

## Evaluating

Predictions are a CSV with `query_id`, `rank` (0 = best) and `candidate_id`.

```
python -m sign_bibles_dataset.tasks.text2video.retrieval.evaluate candidates.csv predictions.csv --split test
python -m sign_bibles_dataset.tasks.text2video.retrieval.evaluate candidates.csv --random-baseline random.csv
```

Results are reported per task, subset and split. With 10 candidates and one relevant, random ranking
gives MRR of about 0.29 and recall@5 of 0.5.

## Open choices

* The query is a single verse. Segments often span several verses; a segment-level query (all of a
  segment's verses) is a possible variant.
* Which books are test and validation follows from the seed. A hand-picked assignment (for example,
  holding out one Gospel) only needs a different `book_splits` mapping.
* Fractions are measured over every book in `vref.txt`, including books no video covers.
* Negatives are random. Hard negatives (#29) are not implemented.
* The "expanded" ASL project (#36) duplicates the plain one. Both can supply the relevant candidate
  for a verse; a duplicate is never used as a negative, because it contains the verse too.
