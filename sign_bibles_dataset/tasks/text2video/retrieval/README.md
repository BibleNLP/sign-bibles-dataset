# Verse-to-video retrieval tasks

Draft implementation of the two retrieval tasks, built from dataset metadata only (no video is read).

| Task | Query | Candidates (10, one relevant) | Issue |
|---|---|---|---|
| `video` | a verse of text | whole videos from the same language subset and split | #35 |
| `segment` | a verse of text | segments from 10 different videos of the same subset and split | #34 |

Negatives never contain the query verse.

**What counts as relevant.** A candidate is relevant when it signs the query verse, by its verse
references. Each query has exactly one. A negative can still be related in meaning (another Gospel's
telling of the same event, a quotation, a repeated formula); these are rare, and are measured below
(see "False negatives and hard negatives").

## Which videos are candidates

Most of the dataset is Chronological Bible Translation (CBT). Each CBT story comes as numbered parts:
1 topic, 2 intro, 3 passage, 4 more info, 5 dialogue. The verse reference comes from DBL's metadata,
which gives one reference per story (a `division` in `metadata.xml`), so every part of a story carries
the passage's verses. Only the passage translates them; the other parts introduce or discuss the story.

By default only passages, and videos that are not CBT story parts at all, are candidates. The part is
read from the video's key and written to the `video_type` column (`passage`, `intro`, ..., or empty for
a non-CBT video). `--all-story-parts` keeps every part, which treats DBL's story-level reference as
saying that each part contains the verses.

## Splits

Splits are by verse, not by video: every Bible book belongs to one split (`splits.py`), and a video or
segment takes the split of the verses it covers. The same verse is therefore in the same split in every
language. A video or segment whose verses fall in more than one split is left out.

Books are shuffled with a seed and dealt to test, then validation, until each holds about 10% of the
verses in `vref.txt`. The result is written to `book_splits.csv`.

A language with too few videos in the test books for one candidate set (fewer than `--candidates`) goes
entirely into a fourth split, `test_unseen_language`, with videos from every book. Its verses are in
train for other languages, so this split tests a sign language that no model was trained on, not
unseen verses; report it apart from `test`. `--no-unseen-language-split` turns this off.

## Building

```
python -m sign_bibles_dataset.tasks.text2video.retrieval.build_tasks metadata.parquet --output-dir retrieval_tasks
```

`metadata.parquet` is the file written by `webdataset_to_videofolder.py`, or one read straight from the
Hub shards without downloading any video (a minute for a couple of subsets, 5 to 10 minutes for all):

```
python -m sign_bibles_dataset.tasks.text2video.retrieval.hub_metadata metadata.parquet --subsets ase mzy
```

To try everything in Colab, see [`examples/retrieval_tasks_colab.ipynb`](../../../../examples/retrieval_tasks_colab.ipynb).

Outputs:

* `book_splits.csv`: book, split, verses
* `video_ranking_candidates.csv`, `segment_ranking_candidates.csv`: one row per (query, candidate) with
  `task`, `query_id`, `subset`, `split`, `vref_index`, `vref`, `query_text`, `candidate_id`, `video_key`,
  `video_name`, `video_type`, `start_frame`, `end_frame`, `relevant`. A segment's `candidate_id` is
  `<video key>#<segment number>`. `video_name` is a short name for display, such as
  `mzy cbt 035 passage` (language, CBT series, story, part) or `eso MRK 3:1-6`, since keys are long.
  Within a subset of several projects (`mis`) the language is the project's own code (`ker`, `sssl`),
  and ASL's videos expanded with more information end in `expanded`.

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

MRR, MAP, precision and recall count only the candidate that contains the verse. `NDCG@10` also takes
graded relevance from a `relevance` column, if the candidates file has one, on the 0 to 3 scale of
[`false_negatives/LABELLING.md`](false_negatives/LABELLING.md): 3 = contains the verse, 2 = tells the same
event or has nearly the same wording (automatic flags), and a hand-judged level where the hand check
covers the pair. `false_negatives/grade.py` adds that column (see
[`false_negatives/`](false_negatives/README.md)). Without it, NDCG@10 gives 3 to the relevant candidate
and 0 to the rest. The gain is linear (trec_eval's default: a candidate's gain is its grade). Report
NDCG@10 next to MRR. (The `NDCG` column, without a cutoff, is binary like the other metrics.)

## On the published data (December 2026)

Built from the metadata of all 1,653 shards of `bible-nlp/sign-bibles` (8,103 samples), with the
default seed:

* 376 samples appear in two shards with identical files (368 of them Kenyan Sign Language). Repeats
  are dropped by key.
* 8 cited verses have no text in the bundled English Bible (BSB), because it follows the critical text
  and leaves out ACT 8:37, ACT 28:29, LUK 23:17, MRK 7:16, 9:44, 9:46, 11:26 and 15:28. Their 26
  queries (one per subset and split citing them) are skipped.
* Of 7,727 videos, 1,682 are CBT passages and 88 (all Estonian) are not CBT story parts. The other 5,957 are
  topic, intro, more info, dialogue or overview parts, which the tasks leave out by default.
* About 24,600 queries per task. Esl, eso, ins, mzy, nsp and sqs have too few passages in the test
  books, so they form `test_unseen_language` (3,128 queries; sqs has only 3 passages, too few for any
  query).
* Outside ASL, nearly every video has a single transcript span covering the whole video, so the
  `segment` task is close to the `video` task for every other language.
* The random baseline scores MRR ≈ 0.29 and recall@5 ≈ 0.5 on every subset and split, as expected.
* Ranking candidates by duration, longest first, without looking at the query, scores test MRR 0.45 to
  0.53 on every subset except ASL (0.41 for videos, 0.28 for segments), because a longer passage covers
  more verses. Negatives matched for duration, or for number of verses, would remove this shortcut.
* One shard (`ase/..._expanded_with_more_information/shard_00048-train.tar`) is an empty tar.

## Open choices

* The query is a single verse. Segments often span several verses; a segment-level query (all of a
  segment's verses) is a possible variant.
* Which books are test and validation follows from the seed. A hand-picked assignment (for example,
  holding out one Gospel) only needs a different `book_splits` mapping.
* Fractions are measured over every book in `vref.txt`, including books no video covers.
* Negatives are random. Hard negatives (#29) are not implemented; see below.
* The "expanded" ASL project (#36) duplicates the plain one. Both can supply the relevant candidate
  for a verse; a duplicate is never used as a negative, because it contains the verse too.

## False negatives and hard negatives

A random negative can still be relevant in meaning: another Gospel's telling of the same event, a
quotation, or a repeated formula ("He who has an ear, let him hear"). We measured how often this
happens in the default candidate sets, comparing the English BSB text of each query verse with the
verses of its 9 negatives. The verse text is only a proxy: what we would want to know is whether a signed
segment actually conveys the query's meaning, and the annotations do not capture that. They give each
video or segment its verse references, nothing about what else it is relevant to. The code and the full
report are in [`false_negatives/`](false_negatives/REPORT.md), with a
[glossary](false_negatives/GLOSSARY.md) of the Bible and retrieval terms.


* **Near-duplicates are rare.** At most 0.3% of queries have a negative whose verse text is nearly the
  same as the query's (sentence-embedding cosine similarity of 0.85 or more). The share is the same with
  all-MiniLM-L6-v2, bge-base-en-v1.5 and Qwen3-Embedding-0.6B. A hand check of 48 flagged pairs found
  that 7 of 12 at 0.85 or more are real false negatives (relevance level 3), and they get rarer
  below that.
* **Same-event parallels are rare.** Under 1% of queries have a negative that tells the same event in
  another Gospel (the same numbered story unit, or pericope, in Kurt Aland's Gospel synopsis).
* **Thematic cross-references are common.** About 13% of queries have a negative that OpenBible's
  cross-references link to the query with 5 or more votes. These are thematic links, not retellings of
  the query verse, so they are not counted as relevant.
* **Hard-negative mining can barely change the test sets.** A test pool has only about 13 passage
  videos per language, so each 10-candidate set already uses 9 of the 12 or so possible negatives.
  Mining matters for training, where pools are larger.
* The models disagree on borderline pairs (37 to 40% overlap), so similarity should suggest
  candidates for a check, not set relevance labels.

Graded relevance is implemented (see "Evaluating"). On the default candidate sets it grades a negative 1
or more for 95 of 24,609 video queries (0.4%; 67 from the automatic flags, the rest from hand labels), so
random NDCG@10 is the same graded or not (0.456). It matters for
systems that rank parallels highly, not for random ones. Mined, filtered hard negatives for training
only are not implemented. This concerns semantic
retrieval; searching for a particular sign would not have the problem, but OSB has no sign-level labels.
