# False negatives and hard negatives in OSB retrieval

December 2026. Numbers are from the code in this folder (see [README.md](README.md)), run on the
default candidate sets of `build_tasks.py` built from the full Hub metadata. The figures are drawn by
`plots.py`. Terms from biblical studies (pericope, synopsis, cross-reference) and from retrieval
(negative, MRR, NDCG, AUC) are explained in [GLOSSARY.md](GLOSSARY.md).

## Summary

In the OSB retrieval tasks, a query is the English text of one Bible verse, and the system ranks 10
signed videos: the one that signs that verse (the only one counted as correct) and 9 negatives drawn at
random from the same sign language and split. A negative can still be a fair answer in meaning, which
makes it a false negative: another Gospel's telling of the same event, a quotation, or a repeated stock
phrase (a formula). This happens rarely in the current candidate sets:

* **Same event (Gospel parallels, where two Gospels tell one event):** 0.3% of queries or fewer. A
  language tells each story once, usually from one Gospel, so a parallel telling seldom sits in the
  same candidate pool.
* **Near-identical wording** (text similarity of 0.85 or more, such as "He who has an ear, let him
  hear"): 0.3% of queries or fewer.
* **Thematic links** (a reader-voted OpenBible cross-reference with 5 or more votes): 13 to 14% of
  queries. These are related passages, not tellings of the query verse.
* **Low-information queries:** 2% of queries have 8 words or fewer ("Then the LORD said to Moses,").
  That is an ambiguity problem more than a negatives problem.

Pool size matters more. A test pool holds only about 13 passage videos per language, so a 10-candidate
set already takes 9 of the 12 available negatives, and hard-negative mining can barely change it.
Mining matters for training, where pools hold 67 to 180 videos.

So random negatives make a sound test benchmark, and mined hard negatives are not needed for it. One
caveat: random negatives leave a length shortcut open. Ranking the longest candidate first, without
looking at the query, gives a test MRR (mean reciprocal rank: 1 if the correct video is first, 1/2 if
second, and so on) of 0.45 to 0.53, against 0.29 for random ranking. Negatives matched for duration or
verse count would close it (option C below); otherwise, report that baseline next to the random one.
For training, mining has room to help, but mined negatives carry about four times as many
near-duplicates, so they need a false-negative filter. Text similarity can propose candidates for that
filter but cannot decide relevance on its own: known parallels overlap heavily with random verse pairs
in every model tested.

This concerns semantic retrieval only. A search for a particular sign would not have the problem, but
OSB has no sign-level labels.

## Method

For each (query verse, negative) pair, three signals are checked against every verse the negative
covers (a median of 18 verses):

| Signal | Source | A hit means |
|---|---|---|
| Cross-reference | [OpenBible.info cross-references](https://www.openbible.info/labs/cross-references/) (CC-BY, export of 2024-11-04, about 345,000 links with reader votes), from the [scrollmapper/bible_databases](https://github.com/scrollmapper/bible_databases) mirror | a negative verse is linked to the query, at 1, 5 or 20+ votes |
| Same event | Aland, *Synopsis Quattuor Evangeliorum*, a standard side-by-side arrangement of the Gospels; its numbered pericopes (story units) from [N1904 Text-Fabric (AlandSynopEventNr)](https://centerblc.github.io/N1904/additions/AlandSynopEventNr.html) | a negative verse is in the same pericope, in another Gospel |
| Text similarity | the bundled BSB (Berean Standard Bible) verse text, turned into vectors by the embedding model [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (ONNX, through fastembed) and compared by cosine similarity (0 unrelated, 1 the same) | the highest similarity between the query and any negative verse |

Matching rules:

* A negative is flagged when any verse it covers matches the query. The comparison is always verse
  against verse, never the query against a whole video's text.
* Cross-references are undirected. Ranges are expanded to single verses, and a pair keeps its highest
  vote count. Some links have negative votes.
* Aland matches are at the pericope (story unit) level: any verse of one Gospel's telling matches any
  verse of another Gospel's telling of the same event. Matches within one Gospel are not counted.
* Rates are for the candidate sets as built: default seed, at most 1,000 queries per subset and split.

### Choosing the similarity model

bge-base-en-v1.5 is a widely used general English embedding model of moderate size with an ONNX build.
The measurement was repeated with all-MiniLM-L6-v2, which the OSB paper's text-similarity figures use,
and Qwen3-Embedding-0.6B, a larger and more recent model:

| Model | Size | Random pairs, median / 99.9th pct | AUC, Aland parallels vs random | AUC, 20+ vote cross-refs vs random | AUC, hand level 3 vs rest | Video queries with a negative at 0.85+ |
|---|---|---|---|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 22M | 0.24 / 0.64 | 0.76 | 0.88 | 0.87 | 0.11% |
| [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (int8 ONNX) | 110M | 0.46 / 0.70 | 0.72 | 0.89 | 0.93 | 0.20% |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (int8 ONNX) | 600M | 0.34 / 0.66 | 0.78 | 0.92 | 0.90 | 0.12% |

AUC is the chance that a pair from the named group scores above a random pair (0.5 = no separation, 1 =
perfect). Random pairs are 50,000 pairs of verses that occur in the tasks. The hand-label AUC compares
the labelled pairs at relevance level 3 with the other labelled pairs (see the hand check below).

![Similarity of Aland parallels and 20+ vote cross-references against random verse pairs, for each model](figures/similarity_by_model.png)

* The headline holds for every model: at most 0.3% of queries have a negative at 0.85 or more.
* Qwen3 separates best on the Aland and cross-reference checks, and would be the choice for any mining.
  On the hand labels bge is slightly ahead, but that sample was drawn by bge score.
* The scales differ: random pairs sit at a median of 0.24 to 0.46 depending on the model, so a fixed
  cutoff such as 0.85 means something different for each.
* The models disagree in the tail. Flagging queries above each model's own 99.9th percentile of random
  pairs, the overlap between any two models is only 34 to 39% (Jaccard: shared queries over all flagged
  queries). Similarity alone should propose candidates for a check, not set relevance.

The 99.9th percentile is not a per-query false-alarm rate: one query is compared with about 200 verses
(9 negatives of about 24 verses), so many queries pass it on some verse. That is why the summary uses a
high fixed cutoff, backed by cross-references, Aland and a hand check.

### Hand check of the cutoff

48 (query, closest negative verse) pairs, 12 from each bge similarity band, were labelled by hand
(`hand_labels.csv`). They were first labelled A to D (same content, shared formula about a different
event, related theme, unrelated): Claude, an AI assistant, labelled them (`claude_label`), and a person
reviewed all 48 and changed 8 (`label`, with `reviewer_note`). The labels were then moved to the 0 to 3
relevance scale of [LABELLING.md](LABELLING.md), which follows the TREC Deep Learning passage scale:
Claude proposed a level for each pair from the reviewed A-D label and the guideline's rules, and the
person reviewed all 48 levels and changed 3 (`relevance`, `relevance_note`; `import_review.py` merges
the review sheet). Eight queries that are only a speech formula ("Then the LORD said to Moses,") are
marked `low_information`.

| bge similarity | 3: says all the query says | 2: most of it, or another occasion | 1: related, doesn't say it | 0: unrelated |
|---|---|---|---|---|
| 0.85 and up | 7 | 4 | 1 | 0 |
| 0.80 to 0.85 | 2 | 7 | 1 | 2 |
| 0.75 to 0.80 | 0 | 1 | 4 | 7 |
| 0.70 to 0.75 | 0 | 0 | 4 | 8 |

![Relevance levels per bge similarity band](figures/hand_labels.png)

At 0.85 and up, 7 of 12 are level 3, real false negatives: quotations (GEN 2:24 quoted in EPH 5:31 and
MAT 19:5), restated events (GEN 37:36 and GEN 39:1, Joseph sold to Potiphar) and identical formulas
("And the LORD said to Moses,"). Four are level 2, a negative that holds only part of the query, such
as REV 3:22 and REV 13:9 (the refrain without "what the Spirit says to the churches") or GEN 10:1 and
GEN 6:10 (Noah's sons without "after the flood"). MRK 9:25 against MRK 1:25 (two exorcisms with the
same command) is level 1: the negative holds less than half of the query. Level 3 gets rarer lower down
and stops above 0.80 in this sample, but level 2 does not: GEN 8:17 and GEN 1:24 (the same list of
animals, at the ark and at creation) scores 0.77. So a 0.85 cutoff, as used for the automatic grade 2
in `grade.py`, finds mostly level 3 and misses some level 2 pairs. The sample was drawn by bge score,
which favours bge in the hand-label AUC.

The levels are a judgement call, and the reviewer's notes say where. Direction matters: GEN 13:15
against GEN 17:8 is 3, because the negative contains all of the query's content, while the reverse is
2, because the query adds the land of Canaan. The reviewer marked two pairs as close to the boundary:
GEN 2:4 against GEN 1:1 (2, not 3) and MRK 9:25 against MRK 1:25 (1, not 2). Formula-only queries
follow the guideline's rule for low-information queries: a candidate that says the same is 3, one that
leaves part out ("and Aaron") is 2. Analyses can leave the `low_information` queries out.

## Results

Share of queries with at least one flagged negative among their 9, video task (bge-base-en-v1.5). The
segment task is within half a point on every cell, because outside ASL almost every segment is a whole
video.

| Signal | test (3,626 queries) | test_unseen_language (3,128 queries) | train+validation (17,855 queries) |
|---|---|---|---|
| Same event, Aland parallel | 0.0% | 0.3% | 0.1% |
| Similarity 0.85 or more | 0.0% | 0.1% | 0.3% |
| Similarity 0.80 or more | 0.5% | 0.5% | 0.7% |
| Cross-reference, 20+ votes | 3.9% | 1.3% | 1.4% |
| Cross-reference, 5+ votes | 12.7% | 12.8% | 14.4% |
| Cross-reference, any vote | 24.7% | 27.5% | 37.0% |

![Share of video queries with a flagged negative, per signal and split](figures/flag_rates.png)

Per negative, the rates are about a fifth of these: about 2% of negatives have a 5+ vote
cross-reference.

### What the flags look like

* **Same event, a real false negative.** In Indian (Delhi) Sign Language, the query MAT 3:16 ("Jesus
  was baptized... He saw the Spirit") has the JHN 1:29-34 video as a negative, which contains JHN 1:32
  ("I saw the Spirit descending from heaven like a dove").
* **Near-identical wording, sometimes a real false negative.** NUM 13:1 against EXO 16:11 ("And the
  LORD said to Moses,") is the same sentence. REV 3:22 against REV 13:9 ("He who has an ear, let him
  hear"), at 0.86, is the same refrain in a different context, which the hand check puts at level 2.
* **Similar but not the same.** At 0.80 to 0.85 most hits are formulas about different events: "Then
  the LORD said to Moses" against "Now the LORD said to Moses and Aaron", or MRK 8:22 (a blind man
  brought to Jesus) against MRK 7:32 (a deaf man brought to Jesus).
* **Cross-references are thematic.** JHN 11:26 ("everyone who believes in Me will never die") links to
  JHN 3:16 with 400 votes; GEN 2:21 (the rib) links to EPH 5:28 ("husbands ought to love their wives").
  A video of JHN 3 does not sign JHN 11:26.

### Why same-event parallels are rare

Candidates come from one language and one split. Chronological Bible Translation (CBT), the series most
OSB languages follow, tells each story once, usually from one Gospel, so the parallel telling is seldom
in the pool. Book-level splits also separate parallels: JHN is in test, while MAT, MRK and LUK are in
train.

That separation has a side effect, semantic leakage across splits (`mined.py`): test material whose
meaning is also in train, so a model may have learned it. For 1.8% of test queries, the same language's
train videos contain an Aland parallel of the query verse, and for 6.8% a 20+ vote cross-reference. No
test verse has a near-duplicate (0.85 or more) in train.

### Pool size limits hard negatives in test

| Split | Passage videos per language (typical) | Negatives per query |
|---|---|---|
| test | 13 (ase 15, xki 17, mis 32) | 9 |
| validation | 27 | 9 |
| train | 67 (ase 97, mis 180) | 9 |
| test_unseen_language | 13 to 87 | 9 |

Most languages share one story list: in test that is 3 stories from 1 Samuel, 9 from John and 1 from 2
Corinthians. Taking each query's 9 most similar pool videos by text embedding as mined negatives
(`mined.py`), the mean similarity of a negative's closest verse rises only from 0.58 to 0.60 in test,
and the 5+ vote cross-reference rate stays about the same (15% of queries). In train, mined negatives
have about four times as many near-duplicates (0.85 or more on 1.2% of queries, against 0.3% for random
ones): harder negatives bring more false negatives.

![Closest-verse similarity of random and mined negatives, per split](figures/mined_vs_random.png)

## Techniques from retrieval datasets

Training data usually uses mined hard negatives with a false-negative filter; evaluation data uses
several positives, or graded relevance (each candidate scored 0 to 3 instead of right or wrong).

| Technique | Where | What it does | Fit for OSB |
|---|---|---|---|
| Positive-aware hard-negative mining | [NV-Retriever](https://arxiv.org/abs/2407.15831) (Moreira et al., 2024) | mines top-k negatives with a teacher model, then drops any scoring above 95% of the positive's score; an LLM judge found 39 to 47% of naive top-k negatives were false negatives on NQ and StackExchange | training: a text model can score the query's BSB text against each candidate's verses |
| Cross-encoder denoising | [RocketQA](https://arxiv.org/abs/2010.08191) (Qu et al., NAACL 2021) | a cross-encoder re-scores mined negatives and removes likely positives | training, with a stronger scorer |
| Library support | [sentence-transformers `mine_hard_negatives`](https://sbert.net/docs/package_reference/util/hard_negatives.html) | rank range, score caps, margin to the positive, optional cross-encoder rescoring | ready-made for the text side |
| Count unlabelled positives | [Fighting FIRe with FIRE](https://arxiv.org/abs/2210.05038) (Rodriguez et al., Findings of EACL 2023) | annotated 683k extra caption-video pairs for MSR-VTT and MSVD; recall rose by up to 25 points | evaluation; this measurement is the Bible-specific version |
| Semantic-similarity relevance | [On Semantic Similarity in Video Retrieval](https://arxiv.org/abs/2103.10095) (Wray et al., CVPR 2021) | several relevant items per query with graded scores, evaluated with nDCG | evaluation; verse links are a better proxy here than caption similarity |
| Sparse labels | [Shallow pooling for sparse labels](https://arxiv.org/abs/2109.00062) (Arabzadeh et al., 2021) | on MS MARCO, crowd workers often preferred a ranker's top passage to the labelled one | a warning about MRR with a single positive |
| Duration-matched negatives | this repository | negatives of similar length | removes the longest-first shortcut (test MRR 0.45 to 0.53 without the query) |

Two points carry over. Thresholds should be relative to the positive, as in NV-Retriever, because
absolute similarity is compressed for Bible verses (random pairs sit at a median of 0.46 with bge). And
a benchmark with a single positive should state its relevance definition, or carry graded labels, so
that a system ranking a parallel passage second is not scored as wrong.

## Options

A and B are adopted: the retrieval README states the relevance definition and these rates, and
`grade.py` adds graded relevance on the scale of LABELLING.md, which `evaluate.py` uses for NDCG@10: 3
for the video that contains the verse, 2 for an automatic flag (Aland parallel, or a verse at bge 0.85
or more), and the hand-judged level where the hand check covers the pair. On the default candidate sets
95 of 24,609 video queries (0.4%) get a negative graded 1 or more (67 from the automatic flags), so
random NDCG@10 is the same with or without grades (0.456). C and D are not implemented.

| Option | Change | What it buys |
|---|---|---|
| A. State the definition | relevant means the video signs the query verse; report the rates measured here | answers "what about parallels?" with numbers |
| B. Graded relevance | a `relevance` column on the 0 to 3 scale of LABELLING.md: 3 = contains the verse, 2 = Aland parallel or near-identical wording, hand levels where judged; nDCG@10 next to MRR (pytrec_eval reads graded relevance judgements) | a parallel ranked highly is no longer punished; the candidates stay the same |
| C. Filter, then match duration | never sample items graded 2 or more as negatives; draw negatives matched for duration or verse count | removes both the false negatives and the longest-first shortcut |
| D. Mined negatives for training | a training file with negatives mined by text similarity, filtered NV-Retriever style plus Aland and near-duplicate matches; test stays random or duration-matched | a harder training signal |

A and B suit the v1 benchmark; C and D are follow-up work. They can be combined. Two smaller points: a
segment-level query (all of a segment's verses) would remove most short queries, and the test split's
parallels in Matthew, Mark and Luke (the Synoptic Gospels) all being in train is worth a sentence among
the limitations.

## Versification

Versification is how a Bible divides its text into numbered verses, which differs between traditions.
Nothing here depends on it beyond what the bundled vref lookup does. Every query and candidate is a
line of `vref.txt`, and the text comes from one translation, the bundled BSB, on Original lines.
OpenBible and N1904 use English numbering, mapped with sil-machine (for example English DAN 6:21 to
Original DAN 6:22). Mining across translations, with eBible files in other languages, would first need
the eBible versification fix (BibleNLP/sign-bibles-dataset#46).

## Limitations

* Only the BSB text is measured, not what each video signs. A signed translation can add, merge or
leave out content. * One English translation decides which formulas match. * OpenBible cross-references
are crowd-voted topic links, not relevance judgments. * Aland covers only the Gospels. Old Testament
parallels (Samuel-Kings and Chronicles) are caught only by cross-references and similarity. * The
estimate of real false negatives rests on 48 pairs labelled by one person (A to D, then 0 to 3); there
is no second annotator.
