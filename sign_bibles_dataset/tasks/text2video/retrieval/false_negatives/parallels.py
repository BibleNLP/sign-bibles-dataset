"""
Verse-to-verse relations, as line indices of ``vref.txt`` (see GLOSSARY.md for the terms).

* OpenBible cross-references: reader-voted links between related verses.
* Aland synopsis: Gospel verses that tell the same event, grouped by numbered pericope (story unit).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import load_vref_map
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.data import CROSS_REFERENCES, N1904_DIR

# OSIS book abbreviations (as in OpenBible's cross_references.txt) to USFM book identifiers (as in
# vref.txt), for the 66 books of the Protestant canon, in canonical order. Sources: CrossWire's list of
# OSIS book abbreviations, https://wiki.crosswire.org/OSIS_Book_Abbreviations, and the USFM book
# identifiers, https://ubsicap.github.io/usfm/identification/books.html. The cross-reference file uses
# exactly these 66 OSIS codes.
OSIS_TO_USFM = {
    "Gen": "GEN", "Exod": "EXO", "Lev": "LEV", "Num": "NUM", "Deut": "DEU", "Josh": "JOS", "Judg": "JDG",
    "Ruth": "RUT", "1Sam": "1SA", "2Sam": "2SA", "1Kgs": "1KI", "2Kgs": "2KI", "1Chr": "1CH", "2Chr": "2CH",
    "Ezra": "EZR", "Neh": "NEH", "Esth": "EST", "Job": "JOB", "Ps": "PSA", "Prov": "PRO", "Eccl": "ECC",
    "Song": "SNG", "Isa": "ISA", "Jer": "JER", "Lam": "LAM", "Ezek": "EZK", "Dan": "DAN", "Hos": "HOS",
    "Joel": "JOL", "Amos": "AMO", "Obad": "OBA", "Jonah": "JON", "Mic": "MIC", "Nah": "NAM", "Hab": "HAB",
    "Zeph": "ZEP", "Hag": "HAG", "Zech": "ZEC", "Mal": "MAL", "Matt": "MAT", "Mark": "MRK", "Luke": "LUK",
    "John": "JHN", "Acts": "ACT", "Rom": "ROM", "1Cor": "1CO", "2Cor": "2CO", "Gal": "GAL", "Eph": "EPH",
    "Phil": "PHP", "Col": "COL", "1Thess": "1TH", "2Thess": "2TH", "1Tim": "1TI", "2Tim": "2TI",
    "Titus": "TIT", "Phlm": "PHM", "Heb": "HEB", "Jas": "JAS", "1Pet": "1PE", "2Pet": "2PE", "1John": "1JN",
    "2John": "2JN", "3John": "3JN", "Jude": "JUD", "Rev": "REV",
}  # fmt: skip
N1904_TO_USFM = {"Matthew": "MAT", "Mark": "MRK", "Luke": "LUK", "John": "JHN"}
# A cross-reference range longer than this is kept as its first verse only.
MAX_RANGE_VERSES = 200


def osis_label(osis: str) -> str:
    """``"Gen.1.1"`` -> ``"GEN 1:1"``."""
    book, chapter, verse = osis.split(".")
    return f"{OSIS_TO_USFM[book]} {chapter}:{verse}"


def expand_range(start: str, end: str, order: list[str], position: Mapping[str, int]) -> list[str]:
    """The labels from ``start`` to ``end`` in ``order``; only ``start`` if the range is unknown or too long."""
    i, j = position.get(start), position.get(end)
    if i is None:
        return []
    if j is None or j < i or j - i > MAX_RANGE_VERSES:
        return [start]
    return order[i : j + 1]


def load_openbible_cross_references(
    path: Path, english_map: Mapping[str, tuple[int, ...]]
) -> dict[frozenset[int], int]:
    """
    Undirected verse pairs -> their highest OpenBible vote count.

    OpenBible uses English versification, so labels go through ``english_map`` (English label ->
    its line or lines in ``vref.txt``, which uses the Original versification; a verse that English
    splits differently has two). Ranges are expanded to single verses.
    """
    order = list(english_map)
    position = {label: i for i, label in enumerate(order)}
    pairs: dict[frozenset[int], int] = {}
    with path.open(encoding="utf-8") as lines:
        next(lines)  # header
        for line in lines:
            source, target, votes = line.rstrip("\n").split("\t")[:3]
            sources = english_map.get(osis_label(source), ())
            if not sources:
                continue
            start, _, end = target.partition("-")
            for label in expand_range(osis_label(start), osis_label(end or start), order, position):
                for target_index in english_map.get(label, ()):
                    for source_index in sources:
                        if target_index == source_index:
                            continue
                        pair = frozenset((source_index, target_index))
                        pairs[pair] = max(pairs.get(pair, int(votes)), int(votes))
    return pairs


def read_text_fabric_feature(path: Path) -> dict[int, str]:
    """
    One Text-Fabric feature file (N1904's ``.tf`` files), as word or other node number -> value.

    After the ``@`` metadata lines and a blank line, each line is ``value`` (for the next node),
    ``node<TAB>value`` or ``a-b,c<TAB>value`` (several nodes). See README.md, "Data sources".
    """
    values: dict[int, str] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    body = lines[lines.index("") + 1 :] if "" in lines else [line for line in lines if not line.startswith("@")]
    node = 0
    for line in body:
        if "\t" in line:
            spec, value = line.split("\t", 1)
            nodes: list[int] = []
            for part in spec.split(","):
                first, _, last = part.partition("-")
                nodes.extend(range(int(first), int(last or first) + 1))
        else:
            value, nodes = line, [node + 1]
        for n in nodes:
            values[n] = value
        node = nodes[-1]
    return values


def load_aland_pericopes(n1904_dir: Path, english_map: Mapping[str, tuple[int, ...]]) -> dict[int, set[int]]:
    """Gospel verse (``vref.txt`` line) -> the Aland synopsis pericope numbers it falls in."""
    pericopes = read_text_fabric_feature(n1904_dir / "BOLcomplement/tf/1.0.0/AlandSynopEventNr.tf")
    books = read_text_fabric_feature(n1904_dir / "tf/1.0.0/book.tf")
    chapters = read_text_fabric_feature(n1904_dir / "tf/1.0.0/chapter.tf")
    verses = read_text_fabric_feature(n1904_dir / "tf/1.0.0/verse.tf")
    by_verse: dict[int, set[int]] = defaultdict(set)
    for node, pericope in pericopes.items():
        book = N1904_TO_USFM.get(books.get(node, ""))
        if not pericope or book is None:
            continue
        for vref in english_map.get(f"{book} {chapters[node]}:{verses[node]}", ()):
            by_verse[vref].add(int(pericope))
    return dict(by_verse)


def aland_parallel_pairs(by_verse: Mapping[int, set[int]], vref_books: list[str]) -> set[frozenset[int]]:
    """Pairs of verses from different Gospels that share an Aland pericope."""
    by_pericope: dict[int, list[int]] = defaultdict(list)
    for vref, pericopes in by_verse.items():
        for pericope in pericopes:
            by_pericope[pericope].append(vref)
    pairs: set[frozenset[int]] = set()
    for members in by_pericope.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if vref_books[a] != vref_books[b]:
                    pairs.add(frozenset((a, b)))
    return pairs


def neighbours(pairs: Iterable[frozenset[int]]) -> dict[int, set[int]]:
    """Each verse's partners in undirected ``pairs``."""
    out: dict[int, set[int]] = defaultdict(set)
    for pair in pairs:
        a, b = tuple(pair)
        out[a].add(b)
        out[b].add(a)
    return dict(out)


@dataclass(frozen=True)
class Relations:
    """Cross-references (pair -> votes, and verse -> partner -> votes) and Aland parallels (verse -> partners)."""

    cross_references: dict[frozenset[int], int]
    cross_reference_votes: dict[int, dict[int, int]]
    aland_pairs: set[frozenset[int]]
    aland: dict[int, set[int]]


def load_relations(data_dir: Path, vref_books: list[str]) -> Relations:
    """Load the relation lists that ``data.download`` put in ``data_dir``."""
    english_map = load_vref_map(versification="English")
    cross_references = load_openbible_cross_references(data_dir / CROSS_REFERENCES, english_map)
    votes: dict[int, dict[int, int]] = defaultdict(dict)
    for pair, count in cross_references.items():
        a, b = tuple(pair)
        votes[a][b] = votes[b][a] = count
    aland_pairs = aland_parallel_pairs(load_aland_pericopes(data_dir / N1904_DIR, english_map), vref_books)
    return Relations(cross_references, dict(votes), aland_pairs, neighbours(aland_pairs))
