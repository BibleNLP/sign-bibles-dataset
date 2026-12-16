"""DBL references whose range runs backwards are read as crossing into the next chapter."""

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    citation_to_text_and_vrefs,
    load_bible_lines,
    load_vref_map,
    repair_backwards_verse_range,
)

VREF_PATH = BUNDLED_BIBLE_PATH.parent / "vref.txt"


@pytest.mark.parametrize(
    ("citation", "expected"),
    [
        ("MRK 8:31-1", "MRK 8:31-9:1"),  # Estonian Sign Language, shown on screen as "Markuse 8:31-9:1"
        ("MRK 8:27-30", "MRK 8:27-30"),
        ("MRK 8:31-9:1", "MRK 8:31-9:1"),
        ("GEN 1:1-31,2:1-3", "GEN 1:1-31,2:1-3"),
        ("JHN 1:29-34", "JHN 1:29-34"),
        ("LUK 1:5", "LUK 1:5"),
        ("", ""),
    ],
)
def test_repair_backwards_verse_range(citation, expected):
    assert repair_backwards_verse_range(citation) == expected


def test_repaired_reference_finds_the_verses():
    vref_map = load_vref_map(VREF_PATH)
    _, vrefs = citation_to_text_and_vrefs(
        repair_backwards_verse_range("MRK 8:31-1"), vref_map, load_bible_lines(BUNDLED_BIBLE_PATH)
    )
    # load_vref_map gives each reference a tuple of vref.txt lines (split verses have two).
    (first,) = vref_map["MRK 8:31"]
    (last,) = vref_map["MRK 9:1"]
    assert vrefs == list(range(first, last + 1))
    assert len(vrefs) == 9  # MRK 8:31-38 and 9:1
