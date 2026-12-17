"""
Map verse references between versifications.

eBible's ``vref.txt`` lists verses in the **Original** versification (Hebrew OT
numbering), but sign-Bible citations, like most English Bibles, use the
**English** versification. The two differ for about 2,000 verses: English
Daniel 5:31 is Original Daniel 6:1, English Malachi 4:1-6 is Original Malachi
3:19-24, most titled psalms shift by one or two verses, and so on.

The mappings come from the Paratext ``.vrs`` files that ship with
`sil-machine <https://github.com/sillsdev/machine.py>`_.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from typing import NamedTuple

from machine.scripture import (
    ENGLISH_VERSIFICATION,
    ORIGINAL_VERSIFICATION,
    RUSSIAN_ORTHODOX_VERSIFICATION,
    RUSSIAN_PROTESTANT_VERSIFICATION,
    SEPTUAGINT_VERSIFICATION,
    VULGATE_VERSIFICATION,
    VerseRef,
    Versification,
    book_number_to_id,
)

logger = logging.getLogger(__name__)

VERSIFICATIONS: dict[str, Versification] = {
    "English": ENGLISH_VERSIFICATION,
    "Original": ORIGINAL_VERSIFICATION,
    "Septuagint": SEPTUAGINT_VERSIFICATION,
    "Vulgate": VULGATE_VERSIFICATION,
    "Russian Protestant": RUSSIAN_PROTESTANT_VERSIFICATION,
    "Russian Orthodox": RUSSIAN_ORTHODOX_VERSIFICATION,
}

# Books 1-66: the Protestant canon, which is what sign-Bible citations use.
_CANON_BOOK_NUMBERS = range(1, 67)


def get_versification(name: str) -> Versification:
    try:
        return VERSIFICATIONS[name]
    except KeyError:
        raise ValueError(f"Unknown versification {name!r}; expected one of {sorted(VERSIFICATIONS)}") from None


@cache
def verse_labels(versification_name: str) -> tuple[str, ...]:
    """Every verse of the 66-book canon, as ``"BOOK C:V"``, in canonical order."""
    versification = get_versification(versification_name)
    return tuple(_iter_verse_labels(versification))


def _iter_verse_labels(versification: Versification) -> Iterator[str]:
    for book_num in _CANON_BOOK_NUMBERS:
        book_id = book_number_to_id(book_num)
        for chapter in range(1, versification.get_last_chapter(book_num) + 1):
            for verse in range(1, versification.get_last_verse(book_num, chapter) + 1):
                yield f"{book_id} {chapter}:{verse}"


def change_versification(label: str, source: str, target: str) -> str:
    """
    Convert a ``"BOOK C:V"`` label from one versification to another.

    >>> change_versification("DAN 5:31", "English", "Original")
    'DAN 6:1'
    """
    ref = VerseRef.from_string(label, get_versification(source))
    ref.change_versification(get_versification(target))
    return str(ref)


# English verses that sil-machine's eng.vrs maps incompletely.
# - Split verses: one English verse covers two Original verses, and eng.vrs ("no support
#   for splits yet") sends it to the second only. The first line is listed too.
# - 2 Cor 13: English 13:12-13 is Original 13:12 and English 13:14 is Original 13:13;
#   eng.vrs maps 13:13 to itself and leaves 13:14 out.
_ENGLISH_TO_ORIGINAL_CORRECTIONS: dict[str, tuple[str, ...]] = {
    "NUM 26:1": ("NUM 25:19", "NUM 26:1"),
    "1SA 20:42": ("1SA 20:42", "1SA 21:1"),
    "1KI 22:43": ("1KI 22:43", "1KI 22:44"),
    "1CH 12:4": ("1CH 12:4", "1CH 12:5"),
    "2CO 13:13": ("2CO 13:12",),
    "2CO 13:14": ("2CO 13:13",),
}


def original_labels(label: str, source_versification: str) -> tuple[str, ...]:
    """
    The Original-versification verse or verses that a source verse covers.

    >>> original_labels("1SA 20:42", "English")
    ('1SA 20:42', '1SA 21:1')
    """
    if source_versification == "Original":
        return (label,)
    if source_versification == "English" and label in _ENGLISH_TO_ORIGINAL_CORRECTIONS:
        return _ENGLISH_TO_ORIGINAL_CORRECTIONS[label]
    return (change_versification(label, source_versification, "Original"),)


def map_labels_to_vref_indices(
    vref_index: Mapping[str, int], source_versification: str
) -> tuple[dict[str, tuple[int, ...]], list[str]]:
    """
    Map every verse label of ``source_versification`` to its line(s) in ``vref.txt``.

    ``vref_index`` maps Original-versification labels to their line numbers.
    Returns the mapping, in the source versification's canonical order, and the
    labels that have no line. Several source verses can share one line (English
    Acts 19:40 and 19:41 are both Original Acts 19:40), and a split verse has two
    (English 1 Sam 20:42 is Original 20:42 and 21:1).
    """
    mapped: dict[str, tuple[int, ...]] = {}
    unmapped: list[str] = []
    for label in verse_labels(source_versification):
        indices = tuple(vref_index[t] for t in original_labels(label, source_versification) if t in vref_index)
        if indices:
            mapped[label] = indices
        else:
            unmapped.append(label)
    return mapped, unmapped


class ReversifiedLines(NamedTuple):
    lines: list[str]
    filled: list[str]
    missing: list[str]


def _book(label: str) -> str:
    return label.split(" ", 1)[0]


def reversify_lines(
    lines: Sequence[str],
    vref_labels: Sequence[str],
    source_versification: str = "English",
    fill: Mapping[str, str] | None = None,
) -> ReversifiedLines:
    """
    Move verse text that sits on its source-versification line onto its Original line.

    ``lines`` is an eBible-style file (one line per ``vref_labels`` entry) whose text
    was placed by the translation's own verse numbers instead of being converted to
    Original, which is how eBible extracted English Bibles while its versification
    detection was broken (BibleNLP/ebible#43, #69). Verses whose source label has no
    line in ``vref.txt`` were dropped from such files; ``fill`` can supply their text,
    keyed by source label.

    The text of a split verse goes on the last of its Original lines, as in eBible's
    correct extractions; the citation lookup returns both lines. Lines outside the
    66-book canon (e.g. the deuterocanon) are copied unchanged.

    Returns the corrected lines, the source labels whose text came from ``fill``, and
    the source labels that still have no text.
    """
    if len(lines) != len(vref_labels):
        raise ValueError(f"{len(lines)} lines but {len(vref_labels)} vref labels")
    line_of = {label: i for i, label in enumerate(vref_labels)}
    fill = fill or {}
    source_labels = verse_labels(source_versification)
    canon_books = {_book(label) for label in source_labels}

    out = [
        line.strip() if _book(label) not in canon_books else "" for line, label in zip(lines, vref_labels, strict=True)
    ]
    unread = {label for label in vref_labels if _book(label) in canon_books and lines[line_of[label]].strip()}
    filled: list[str] = []
    missing: list[str] = []
    for label in source_labels:
        unread.discard(label)
        text = lines[line_of[label]].strip() if label in line_of else ""
        if not text and fill.get(label, "").strip():
            text = fill[label].strip()
            filled.append(label)
        target = original_labels(label, source_versification)[-1]
        if target not in line_of:
            if text:
                logger.warning("No vref.txt line for %s (Original %s); dropping its text", label, target)
            continue
        if not text:
            missing.append(label)
            continue
        i = line_of[target]
        out[i] = f"{out[i]} {text}" if out[i] else text
    if unread:
        logger.warning(
            "%d non-empty lines have no %s verse label and were dropped: %s",
            len(unread),
            source_versification,
            sorted(unread, key=line_of.__getitem__)[:10],
        )
    return ReversifiedLines(out, filled, missing)


# Verse pairs (last verse in English, first verse that exists only in Original).
# A full Bible converted to Original has text on both lines; one laid out by
# English numbers has a blank second line.
_ORIGINAL_LAYOUT_PROBES = (("MAL 3:18", "MAL 3:19"), ("DAN 6:28", "DAN 6:29"), ("JOL 3:5", "JOL 4:1"))


def looks_like_original_versification(lines: Sequence[str], vref_index: Mapping[str, int]) -> bool | None:
    """
    Whether an eBible-style file's text has been converted to Original versification.

    Returns None when the file lacks the books needed to tell (e.g. an NT-only Bible).
    """
    verdicts = []
    for before, after in _ORIGINAL_LAYOUT_PROBES:
        if before not in vref_index or after not in vref_index:
            continue
        if not lines[vref_index[before]].strip():
            continue  # book not translated
        verdicts.append(bool(lines[vref_index[after]].strip()))
    if not verdicts:
        return None
    return any(verdicts)


def check_bible_versification(bible_lines: Sequence[str], vref_index: Mapping[str, int]) -> None:
    """
    Refuse verse text laid out by English verse numbers instead of eBible's Original ones.

    eBible extracted many Bibles that way while its versification detection was broken
    (BibleNLP/ebible#43, #69); with such a file, vref indices get the wrong verse's text.
    Convert it first with ``reversify_ebible_text.py``.
    """
    if len(bible_lines) != len(vref_index):
        raise ValueError(f"The Bible text has {len(bible_lines)} lines but vref.txt has {len(vref_index)}")
    if looks_like_original_versification(bible_lines, vref_index) is False:
        raise ValueError(
            "The Bible text is laid out by English verse numbers, not eBible's Original versification "
            "(e.g. MAL 3:19 is blank). Convert it with ebible_utils/reversify_ebible_text.py first."
        )
