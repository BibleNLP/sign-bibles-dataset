# False negatives in the retrieval tasks

Code to measure how often a retrieval task's negatives share content with the query verse (a Gospel
parallel, a quotation, a repeated formula), and what mined hard negatives would change. The findings
are in [REPORT.md](REPORT.md); [GLOSSARY.md](GLOSSARY.md) explains the Bible and retrieval terms
for readers who know one field but not the other.

## Rerun

Install the package with the `false-negatives` extra (it adds `fastembed`, which runs the embedding
models with ONNX, on CPU, and `matplotlib` for the figures):

```
pip install -e ".[false-negatives]"
```

Then, from any directory:

```
M=sign_bibles_dataset.tasks.text2video.retrieval
python -m $M.hub_metadata metadata.parquet            # sample metadata from the Hub, ~10 min
python -m $M.build_tasks metadata.parquet --output-dir tasks
python -m $M.false_negatives.data fn_data             # OpenBible and N1904 files, pinned commits
ARGS="--metadata metadata.parquet --tasks-dir tasks --data-dir fn_data --out fn_out"
python -m $M.false_negatives.measure $ARGS            # bge-base-en-v1.5, ~3 min on 4 cores
python -m $M.false_negatives.measure $ARGS --model sentence-transformers/all-MiniLM-L6-v2
python -m $M.false_negatives.measure $ARGS --model Qwen/Qwen3-Embedding-0.6B-Q
python -m $M.false_negatives.mined $ARGS
python -m $M.false_negatives.grade --tasks-dir tasks --negatives fn_out/negatives_bge-base-en-v1.5.parquet \
    --output-dir tasks_graded                         # adds the relevance column for NDCG@10
python -m $M.false_negatives.compare_models BAAI/bge-base-en-v1.5 \
    sentence-transformers/all-MiniLM-L6-v2 Qwen/Qwen3-Embedding-0.6B-Q --data-dir fn_data --out fn_out
python -m $M.false_negatives.plots --data-dir fn_data --out fn_out   # REPORT.md's figures
```

| Module | Does | Writes to `--out` |
|---|---|---|
| `data.py` | downloads the OpenBible cross-references and the N1904 Aland synopsis features | |
| `measure.py` | flags every (query, negative) pair; prints the share of queries with a flagged negative | `negatives_<model>.parquet`, `summary_<model>.csv`, `calibration_<model>.json`, `emb_<model>.npz` |
| `mined.py` | the 9 most similar videos per query as mined negatives; parallels across splits | `mined_video_<model>.parquet`, `cross_split_<model>.parquet` |
| `grade.py` | adds graded `relevance` (0 to 3, LABELLING.md; hand levels where judged) to the candidate files | (its own `--output-dir`) |
| `compare_models.py` | how well each model separates known parallels from random pairs; agreement | |
| `plots.py` | REPORT.md's figures | (`figures/` next to it, or `--figures-dir`) |
| `import_review.py` | merges the hand-label review sheet's CSV into `hand_labels.csv` | |
| `parallels.py` | loads the relation lists as `vref.txt` lines | |

`hand_labels.csv` holds 48 hand-labelled (query, closest negative verse) pairs, 12 from each bge
similarity band, used by `compare_models.py` and `plots.py`. `relevance` is the 0 to 3 level of
[LABELLING.md](LABELLING.md), `relevance_status` says whether a person confirmed it (`reviewed`) or it
is still Claude's proposal (`proposed`), `relevance_note` holds the reviewer's comment, and
`low_information` marks formula-only queries. The earlier A to D labels stay for the record: `label`
(reviewed by a person), `claude_label` (Claude's first pass), `reviewed` and `reviewer_note`.

To take in a review: copy the CSV from the review sheet, then

```
python -m $M.false_negatives.import_review review.csv   # updates hand_labels.csv in place
python -m $M.false_negatives.plots --data-dir fn_data --out fn_out   # redraws figures/hand_labels.png
```

and update the hand-check table and the hand-label AUC column in REPORT.md (`compare_models.py`).

OpenBible and N1904 number verses in English versification; they are mapped onto `vref.txt`'s Original
versification with `load_vref_map(versification="English")`.

## Data sources

* **OpenBible cross-references** (`cross_references.txt`): crowd-voted verse-to-verse links, one per
  line with a vote count, books in OSIS abbreviations (`Gen.1.1`). Read from the scrollmapper/bible_databases
  mirror at a pinned commit, because openbible.info itself is not reachable from every network.
* **Aland synopsis pericopes**, from [N1904](https://github.com/CenterBLC/N1904), the Nestle 1904 Greek
  New Testament published in the [Text-Fabric](https://annotation.github.io/text-fabric/tf/about/fileformats.html)
  format. Text-Fabric numbers the words of a text as *nodes* (1, 2, 3, ...); verses and books are nodes
  too. Each annotation is a *feature* in its own plain-text `.tf` file that gives one value per node: a
  few `@key=value` metadata lines, a blank line, then one value per line for nodes 1, 2, 3 and so on.
  A line may start with a node number or range (`1-5,9`) and a tab; otherwise it belongs to the next
  node. `parallels.py` reads four features for each Gospel word: `book`, `chapter`, `verse` and
  `AlandSynopEventNr` (its pericope in Kurt Aland's Synopsis of the Four Gospels). Together they map
  each verse to its pericopes; two verses from different Gospels in one pericope are a parallel. The
  files are parsed directly, so the Text-Fabric library is not needed.
