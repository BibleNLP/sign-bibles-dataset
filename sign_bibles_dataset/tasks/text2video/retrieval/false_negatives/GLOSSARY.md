# Glossary

The false-negative analysis mixes terms from biblical studies and from information retrieval and
machine learning. Readers who know one field may not know the other. Each term is explained once here.

## Bible terms, for machine-learning readers

**Verse reference (GEN 2:24).** A book code, a chapter and a verse: Genesis chapter 2, verse 24. The
three-letter book codes (GEN, EXO, MAT, MRK, JHN, ...) are [USFM book
identifiers](https://ubsicap.github.io/usfm/identification/books.html). A range such as JHN 1:29-34
is verses 29 to 34 of John 1.

**OSIS abbreviation (Gen.2.24).** Another standard way to write the same reference, used by
OpenBible's cross-reference file. `parallels.py` converts it to the USFM form.

**`vref.txt`.** A list of every verse reference, one per line (about 41,900 lines), from the eBible
project. Its line number is the verse's ID throughout this code: "a verse" usually means "a line of
`vref.txt`".

**Versification.** Bibles disagree on where some verses start and end, so the same words can be
numbered differently (English Bibles number one verse of Daniel DAN 6:21, the Hebrew-based Original
scheme DAN 6:22). `vref.txt` uses the Original scheme; English-numbered sources are mapped onto it.

**BSB.** The Berean Standard Bible, a public-domain English translation. Its text is bundled with this
package and is the only verse text used here.

**Gospels.** Matthew (MAT), Mark (MRK), Luke (LUK) and John (JHN), four accounts of Jesus' life. They
tell many of the same events, often in very similar words; Matthew, Mark and Luke (the *Synoptic*
Gospels) overlap most.

**Parallel.** The same event or saying told in two places, such as Jesus' baptism in MAT 3:13-17 and
MRK 1:9-11. A parallel is the clearest kind of false negative.

**Pericope.** A short passage that tells one event or teaching, such as "the feeding of the five
thousand". Think of it as a story unit, the size of a scene.

**Gospel synopsis; Aland.** A synopsis lines the Gospels up side by side, pericope by pericope, so
that parallels can be read together. Kurt Aland's *Synopsis Quattuor Evangeliorum* is the standard
one; it numbers its pericopes. Two Gospel verses with the same Aland number tell the same event.

**Cross-reference.** A link between two verses that a reader finds related: a quotation, an
allusion, or a shared theme. OpenBible.info collects them with reader votes; more votes mean more
people agree on the link. Most are thematic rather than the same content.

**Quotation.** A later book repeating an earlier one, such as GEN 2:24 quoted word for word in EPH
5:31 and MAT 19:5.

**Formula.** A stock phrase that recurs, such as "Then the LORD said to Moses," which opens dozens of
speeches. Verses that are only a formula say little on their own.

**Refrain.** A line repeated as a pattern, such as "He who has an ear, let him hear" in Revelation.

**Chronological Bible Translation (CBT); Chronological Bible Storying (CBS).** The two ways most OSB
videos are organised: a series of stories from Genesis to Revelation. Each story has several parts
(introduction, passage, more information...); the passage part signs the Bible text itself, and the
others introduce or explain it.

## Retrieval and machine-learning terms, for Bible readers

**Query.** What a system searches with. Here it is the English text of one verse.

**Candidate; candidate set.** The items a system must rank for a query. Here each query has 10 signed
videos (or video segments): one that signs the query verse and 9 that do not.

**Positive; relevant.** A candidate that answers the query. In the benchmark, only the video that
signs the query verse counts.

**Negative.** A candidate that does not answer the query. **Random negatives** are picked at random;
**hard negatives** are picked to be similar to the query, so the task is harder; **mining** is
choosing hard negatives automatically, usually by similarity.

**False negative.** A candidate counted as wrong that is really a fair answer, such as a video of
Mark's telling when the query is Matthew's telling of the same event. A system that ranks it high is
unfairly penalised.

**Pool.** All the videos a query's negatives can be drawn from: the same sign language and the same
data split.

**Split: train, validation, test.** The data is divided so that a model learns from one part (train),
is tuned on another (validation) and is scored on a third it has never seen (test). Here whole Bible
books go to one split. `test_unseen_language` holds sign languages with too few test videos to score
alone.

**Leakage.** When test material, or something close to it, is also in train, so a test score
overstates what a model has learned.

**Embedding; embedding model.** A neural network that turns a text into a list of numbers (a vector)
so that texts with similar meaning get similar vectors. bge-base-en-v1.5, all-MiniLM-L6-v2 and
Qwen3-Embedding-0.6B are three such models. ONNX and int8 describe how the model file is stored and
run (a portable format, with numbers rounded to save memory).

**Cosine similarity.** How close two embeddings are, from about 0 (unrelated) to 1 (the same). Each
model has its own scale: for bge, two random verses already score about 0.46.

**Percentile.** The 99.9th percentile of random pairs is the score that only 1 random pair in 1,000
exceeds.

**AUC.** The chance that a pair from one group (say, Aland parallels) scores higher than a pair from
another (random verses). 0.5 means the score cannot tell them apart; 1.0 means it always can.

**Jaccard overlap.** How much two sets agree: the size of their overlap divided by the size of their
union. 0.35 means about a third in common.

**MRR (mean reciprocal rank).** Where the correct video lands in the ranking, averaged over queries:
1 if it is first, 1/2 if second, 1/3 if third. Random ranking of 10 candidates gives about 0.29.

**Graded relevance; NDCG@10.** Instead of right or wrong, each candidate gets a grade (here 0 to 3,
see [LABELLING.md](LABELLING.md)). NDCG@10 scores a ranking of the top 10 by how much of the available
grade it puts near the top, from 0 to 1; ranking a parallel second still earns credit.

**Qrels.** The file of relevance judgements (query, candidate, grade) that scoring reads. **trec_eval**
(through the Python package **pytrec_eval**) is the standard scoring program from the TREC evaluation
campaigns.

**Annotator; inter-annotator agreement; Cohen's kappa.** An annotator is a person who labels data.
When two label the same items, kappa measures how often they agree beyond chance.

**Baseline.** A simple method to compare against, such as random ranking, or "longest video first",
which ignores the query.
