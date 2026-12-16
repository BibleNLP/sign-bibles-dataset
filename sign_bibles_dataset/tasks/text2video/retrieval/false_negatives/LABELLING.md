# Labelling guideline: is a negative relevant to the query?

Used for `hand_labels.csv` (columns `relevance`, `relevance_status`, `low_information`). A pair is a
query verse and one verse of a candidate (in the hand check, the candidate's verse closest to the
query). Terms are explained in [GLOSSARY.md](GLOSSARY.md). The question is the retrieval one: would
this candidate satisfy someone searching with the query verse? It is directional: judge whether the
candidate says what the query says, not the other way round.

The scale follows the 4-point passage scale of the TREC Deep Learning track (Craswell et al.,
[2020](https://arxiv.org/abs/2003.07820), [2021](https://arxiv.org/abs/2102.07662)), where 3 is
"dedicated to the query and contains the exact answer", 2 "has some answer ... hidden amongst extraneous
information", 1 "related ... but does not answer it" and 0 "nothing to do with the query". Binary metrics
count 2 and 3 as relevant. Semantic textual similarity (SemEval STS, [Cer et al.,
2017](https://arxiv.org/abs/1708.00055)) grades the same middle ground, but symmetrically.

| Level | Meaning | Examples |
|---|---|---|
| 3 | The candidate says everything the query says, about the same people and occasion: the same verse in another place, a quotation, or a restatement. Extra content in the candidate does not lower the level. | GEN 2:24 quoted in EPH 5:31; GEN 37:36 and GEN 39:1 (Joseph sold to Potiphar); GEN 13:15 against GEN 17:8 |
| 2 | Most of what the query says, but an important part is missing; or what the query says, about another occasion. | REV 3:22 against REV 13:9 (the refrain without "what the Spirit says to the churches"); GEN 10:1 against GEN 6:10 (Noah's sons, without "after the flood"); GEN 17:8 against GEN 13:15 (without Canaan) |
| 1 | The same topic, people or wording pattern, but it does not say what the query says. | GEN 7:5 against EXO 12:50 (obeying the LORD, but Noah against the Israelites); EXO 19:10 against EXO 14:1 (only the opening formula) |
| 0 | Unrelated, beyond a shared name or a common word. | EXO 19:25 against EXO 14:1 (Moses in both) |

Rules for the hard cases:

* **The query is the verse text alone.** Judge from the BSB text of the two verses; the verses around
  them may be read to find out which occasion each is about.
* **Direction.** A longer candidate that contains the query's content is 3; a shorter one that contains
  only part of it is 2 at most.
* **Another occasion.** Only when the query verse itself identifies its occasion (by people, places or
  actions, such as "You deaf and mute spirit" or "all the living creatures that are with you"), a
  candidate about a different occasion is 2 at most, because it does not tell the query's event.
* **Low-information queries.** A query that is only a speech formula ("Then the LORD said to Moses,")
  names no occasion, so the occasion rule does not apply: every verse that says the same is 3, and one
  that leaves part out ("and Aaron", "in the land of Egypt") is 2. Mark the query `low_information`;
  analyses can leave these queries out.

Two annotators who label the same pairs independently can report agreement (Cohen's kappa). Individual
judgements vary widely, but system rankings stay highly correlated across assessors (Voorhees,
[2000](https://doi.org/10.1016/S0306-4573(00)00010-8)), so a written rule matters more than perfect
labels.
