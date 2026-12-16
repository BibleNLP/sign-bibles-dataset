# vref_lookup.py
"""
Turn Bible citations such as "Daniel 5:31-6:3" into eBible verse text and vref indices.

A vref index is a line number in eBible's ``metadata/vref.txt``, which lists verses
in the Original versification. Citations are read in the versification of their
source (English by default) and converted, so English Daniel 5:31 gets the index of
Original DAN 6:1. See ``versification.py``.
"""

import csv
import logging
import re
from functools import lru_cache
from pathlib import Path

if __package__:
    from .versification import map_labels_to_vref_indices
else:  # run as a script from this folder
    from versification import map_labels_to_vref_indices

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
BOOK_MAP_PATH = DATA_DIR / "usfm_book_identifiers.csv"
# An unedited copy of eBible's metadata/vref.txt (see data/README.md).
BUNDLED_VREF_PATH = DATA_DIR / "vref.txt"
# The eBible BSB, converted to Original versification (see data/README.md).
BUNDLED_BIBLE_PATH = DATA_DIR / "eng-engbsb.txt"


def load_vref_index(vref_path: str | Path = BUNDLED_VREF_PATH) -> dict[str, int]:
    """Map each label in ``vref.txt`` (Original versification) to its line number."""
    with open(vref_path, encoding="utf-8") as f:
        return {line.strip(): idx for idx, line in enumerate(f) if line.strip()}


def load_vref_map(
    vref_path: str | Path = BUNDLED_VREF_PATH, versification: str = "English"
) -> dict[str, tuple[int, ...]]:
    """
    Map verse labels in ``versification`` (e.g. English "DAN 5:31") to their line(s) in ``vref.txt``.

    The keys are in that versification's canonical order, which ``parse_citation_string``
    uses to expand ranges. A verse that English splits differently maps to two lines.
    Pass ``versification="Original"`` to use ``vref.txt``'s own labels.
    """
    vref_index = load_vref_index(vref_path)
    if versification == "Original":
        return {label: (index,) for label, index in vref_index.items()}
    vref_map, unmapped = map_labels_to_vref_indices(vref_index, versification)
    if unmapped:
        logger.debug("%d %s verses have no line in %s, e.g. %s", len(unmapped), versification, vref_path, unmapped[:5])
    return vref_map


def load_bible_lines(bible_path: str) -> list[str]:
    with open(bible_path, encoding="utf-8") as f:
        return [line.strip() for line in f]


@lru_cache(maxsize=4)
def _cached_bible_lines(bible_path: Path) -> tuple[str, ...]:
    return tuple(load_bible_lines(bible_path))


def get_bible_verse_by_vref_index(vref_index: int, bible_path: Path | None = None) -> str:
    """
    Text of the verse on line ``vref_index`` of the Bible file (line 0 is GEN 1:1).

    Returns "" when the translation has no text for that verse (an empty line).
    The file is read once per path.

    Raises:
        IndexError: ``vref_index`` is negative or past the end of the file, which
            means a bad vref index or the wrong Bible file.
    """
    bible_path = Path(bible_path or BUNDLED_BIBLE_PATH)
    bible_lines = _cached_bible_lines(bible_path)
    if not 0 <= vref_index < len(bible_lines):
        raise IndexError(f"vref index {vref_index} is outside {bible_path.name} (0 to {len(bible_lines) - 1})")
    return bible_lines[vref_index]


_BACKWARDS_RANGE = re.compile(r"(?<![\d:])(\d+):(\d+)-(\d+)(?![\d:])")


def repair_backwards_verse_range(citation: str) -> str:
    """
    Read a range whose end verse comes before its start as running into the next chapter.

    DBL's metadata drops the end chapter of some ranges that cross a chapter, e.g. the Estonian
    "MRK 8:31-1", whose video shows "Markuse 8:31-9:1". This returns "MRK 8:31-9:1". Other
    citations are returned unchanged.
    """

    def repair(match: re.Match) -> str:
        chapter, start, end = (int(group) for group in match.groups())
        return f"{chapter}:{start}-{chapter + 1}:{end}" if end < start else match.group(0)

    return _BACKWARDS_RANGE.sub(repair, citation)


def expand_compound_citations(citation: str) -> str:
    """
    Expand comma-separated verse ranges to include full book/chapter references,
    e.g., "Genesis 6:3,5-7" becomes "Genesis 6:3; Genesis 6:5-7"
    """
    tokens = re.split(r";\s*", citation.strip())
    expanded = []

    current_book = None
    current_chapter = None

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        parts = token.split(",")
        for part in parts:
            part = part.strip()

            # Book and chapter present: "Genesis 6:3"
            m1 = re.fullmatch(r"([1-3]?\s*[A-Za-z]+)\s+(\d+):(\d+(?:-\d+)?)", part)
            if m1:
                current_book, current_chapter, _ = m1.groups()
                expanded.append(part)
                continue

            # Chapter present: "6:3"
            m2 = re.fullmatch(r"(\d+):(\d+(?:-\d+)?)", part)
            if m2:
                current_chapter, _ = m2.groups()
                expanded.append(f"{current_book} {current_chapter}:{m2.group(2)}")
                continue

            # Just a verse or verse range: "3" or "5-7"
            m3 = re.fullmatch(r"(\d+(?:-\d+)?)", part)
            if m3:
                expanded.append(f"{current_book} {current_chapter}:{m3.group(1)}")
                continue

            # Fully-qualified already? Just add it
            expanded.append(part)

    return "; ".join(expanded)


def parse_citation_string(citation: str, vref_map: dict[str, tuple[int, ...]]) -> list[int]:
    """Sorted, de-duplicated vref indices for a normalized citation such as "DAN 5:31-6:3; 7:1"."""
    all_indices = []
    current_book = None
    current_chapter = None
    tokens = re.split(r";\s*", citation.strip())

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        m = re.fullmatch(r"([1-3]?[A-Z]+)\s+(\d+)", token)
        if m:
            book, chapter = m.groups()
            current_book = book
            current_chapter = chapter
            prefix = f"{book} {chapter}:"
            all_indices.extend(i for ref, ii in vref_map.items() if ref.startswith(prefix) for i in ii)
            continue

        m = re.fullmatch(r"([1-3]?[A-Z]+)", token)
        if m:
            book = m.group(1)
            current_book = book
            all_indices.extend(i for ref, ii in vref_map.items() if ref.startswith(f"{book} ") for i in ii)
            continue

        m = re.fullmatch(r"([1-3]?[A-Z]+)?\s*(\d+:\d+)\s*-\s*([1-3]?[A-Z]+)?\s*(\d+:\d+)", token)
        if m:
            book1, start, book2, end = m.groups()
            if book1:
                current_book = book1
            book2 = book2 or current_book
            if not (current_book and book2):
                continue
            start_ref = f"{current_book} {start}"
            end_ref = f"{book2} {end}"
            if start_ref in vref_map and end_ref in vref_map:
                # Expand by the map's own verse order, not by vref index: in another
                # versification, consecutive verses need not have consecutive indices.
                labels = list(vref_map)
                p1, p2 = labels.index(start_ref), labels.index(end_ref)
                if p1 <= p2:
                    all_indices.extend(i for label in labels[p1 : p2 + 1] for i in vref_map[label])
            continue

        parts = token.split(",")
        for part in parts:
            part = part.strip()

            # Match optional book and chapter: GEN 6:3 or 6:3 or 3
            m = re.fullmatch(r"([1-3]?[A-Z]+)?\s*(\d+)?(?::)?(\d+(?:-\d+)?)", part)
            if m:
                maybe_book, maybe_ch, verse_range = m.groups()

                # Fallback to last known book/chapter
                book = maybe_book or current_book
                chapter = maybe_ch or current_chapter

                if not book or not chapter:
                    continue  # skip if insufficient context

                current_book = book
                current_chapter = chapter

                if "-" in verse_range:
                    start_v, end_v = map(int, verse_range.split("-"))
                    verse_numbers = range(start_v, end_v + 1)
                else:
                    verse_numbers = [int(verse_range)]

                for v in verse_numbers:
                    ref = f"{book} {chapter}:{v}"
                    if ref in vref_map:
                        all_indices.extend(vref_map[ref])

    return sorted(set(all_indices))


def citation_to_text_and_vrefs(
    citation: str,
    vref_map: dict[str, tuple[int, ...]],
    bible_verses: list[str],
    book_map: dict[str, str] | None = None,
) -> tuple[str, list[int]]:
    """
    Given something like 'Genesis 1:12' or 'GEN 12:16,17' or other such, will give you the actual text
    for those verses, as well as the indices from the eBible corpus
    """
    if book_map is None:
        book_map = load_usfm_book_map(BOOK_MAP_PATH)
    normalized = normalize_book_names(citation, book_map)
    expanded = expand_compound_citations(normalized)
    vrefs = parse_citation_string(expanded, vref_map)
    verses = [bible_verses[i] for i in vrefs if 0 <= i < len(bible_verses)]
    if citation and not vrefs:
        raise ValueError(f"Found no vrefs for citation {citation}. Expanded: {expanded}, Normalized: {normalized}")
    return " ".join(verse for verse in verses if verse), vrefs  # skip blank lines, e.g. psalm titles


def load_usfm_book_map(csv_path: str) -> dict[str, str]:
    """
    Load a mapping from English book names (like 'Genesis') to USFM codes (like 'GEN').
    Also handles books with numeric prefixes like '1 Samuel' -> '1SA'.
    """
    book_map = {}

    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            name = row["English Name"].strip()
            code = row["Identifier"].strip()
            book_map[name] = code

            # Also add numeric versions (e.g., "1 Samuel" -> "1SA")
            if name[0].isdigit() and " " in name:
                book_map[name] = code
            elif " " in name:
                # Add numbered books explicitly like "1 Samuel" or "2 Kings"
                for prefix in ["1", "2", "3"]:
                    compound_name = f"{prefix} {name}"
                    compound_code = f"{prefix}{code}"
                    book_map[compound_name] = compound_code

    return book_map


def normalize_book_names(citation: str, book_map: dict[str, str]) -> str:
    """
    Replace human-readable book names with USFM codes (e.g., 'Genesis' -> 'GEN')
    so that we can match against vref.txt properly.
    """
    # Sort keys by descending length to prevent partial replacements (e.g., "John" before "1 John")
    for book_name in sorted(book_map, key=len, reverse=True):
        usfm_code = book_map[book_name]
        pattern = r"\b" + re.escape(book_name) + r"\b"
        citation = re.sub(pattern, usfm_code, citation)
    return citation
