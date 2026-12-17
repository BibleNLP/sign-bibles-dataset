"""Tests for converting English citations to eBible's Original-versification vref indices."""

import hashlib

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.versification import (
    change_versification,
    check_bible_versification,
    looks_like_original_versification,
    reversify_lines,
)
from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    BUNDLED_BIBLE_PATH,
    BUNDLED_VREF_PATH,
    citation_to_text_and_vrefs,
    load_bible_lines,
    load_vref_index,
    load_vref_map,
)

# sha256 of eBible's metadata/vref.txt, unchanged from 05fa7c8 (2023) to c531ff2 (2025).
EBIBLE_VREF_SHA256 = "a7575f550dd2260cf707f98c909a551f5b1ef9c0b52e1e3ccce96df1f2dba845"


@pytest.fixture(scope="module")
def vref_index():
    return load_vref_index()


@pytest.fixture(scope="module")
def vref_map():
    return load_vref_map()


@pytest.fixture(scope="module")
def bible_lines():
    return load_bible_lines(BUNDLED_BIBLE_PATH)


def test_bundled_vref_is_an_unedited_copy_of_ebible():
    """Regression: the bundled copy had DAN 6:1 renamed to DAN 5:31 by hand."""
    assert hashlib.sha256(BUNDLED_VREF_PATH.read_bytes()).hexdigest() == EBIBLE_VREF_SHA256


@pytest.mark.parametrize(
    ("english", "original"),
    [
        ("GEN 1:1", "GEN 1:1"),
        ("DAN 5:31", "DAN 6:1"),
        ("DAN 6:1", "DAN 6:2"),
        ("DAN 6:28", "DAN 6:29"),
        ("DAN 4:1", "DAN 3:31"),
        ("MAL 4:1", "MAL 3:19"),
        ("JOL 2:28", "JOL 3:1"),
        ("ISA 9:6", "ISA 9:5"),
        ("MIC 5:2", "MIC 5:1"),
        ("PSA 51:1", "PSA 51:3"),
        ("EXO 8:1", "EXO 7:26"),
        ("ACT 19:41", "ACT 19:40"),
        ("JHN 3:16", "JHN 3:16"),
    ],
)
def test_change_versification(english, original):
    assert change_versification(english, "English", "Original") == original


def _original_labels(vref_index, indices):
    labels = list(vref_index)
    return [labels[i] for i in indices]


@pytest.mark.parametrize(
    ("citation", "original_refs", "text_start"),
    [
        ("Genesis 1:1", ["GEN 1:1"], "In the beginning"),
        ("Daniel 5:31-6:3", ["DAN 6:1", "DAN 6:2", "DAN 6:3", "DAN 6:4"], "and Darius the Mede"),
        ("Isaiah 9:6-7", ["ISA 9:5", "ISA 9:6"], "For unto us a child is born"),
        ("Micah 5:2", ["MIC 5:1"], "But you, Bethlehem Ephrathah"),
        ("Malachi 4:1", ["MAL 3:19"], "“For behold, the day is coming"),
        ("PSA 51:1", ["PSA 51:3"], "Have mercy on me, O God"),
    ],
)
def test_english_citations_get_original_indices_and_text(
    citation, original_refs, text_start, vref_index, vref_map, bible_lines
):
    text, indices = citation_to_text_and_vrefs(citation, vref_map, bible_lines)
    assert _original_labels(vref_index, indices) == original_refs
    assert text.startswith(text_start)


def test_whole_daniel_6_passage_as_cited_in_osb(vref_index, vref_map, bible_lines):
    """The ASL and xki Chronological Bibles cite DAN 5:31,6:1-28: 29 English verses."""
    text, indices = citation_to_text_and_vrefs("DAN 5:31,6:1-28", vref_map, bible_lines)
    assert _original_labels(vref_index, indices) == [f"DAN 6:{v}" for v in range(1, 30)]
    assert text.endswith("the reign of Cyrus the Persian.")


def test_two_english_verses_on_one_original_line(vref_index, vref_map, bible_lines):
    """English Acts 19:41 is the end of Original Acts 19:40."""
    text, indices = citation_to_text_and_vrefs("Acts 19:40-41", vref_map, bible_lines)
    assert _original_labels(vref_index, indices) == ["ACT 19:40"]
    assert text.endswith("he dismissed the assembly.")


def test_original_versification_uses_vref_labels_directly(vref_index):
    assert load_vref_map(versification="Original") == {label: (i,) for label, i in vref_index.items()}


@pytest.mark.parametrize(
    ("citation", "original_refs", "text_start"),
    [
        # Split verses: the English verse covers two Original lines, and the text sits on the second.
        ("1SA 20:42", ["1SA 20:42", "1SA 21:1"], "And Jonathan said to David"),
        ("NUM 26:1", ["NUM 25:19", "NUM 26:1"], "After the plague"),
        ("1KI 22:43", ["1KI 22:43", "1KI 22:44"], "And Jehoshaphat walked"),
        ("1CH 12:4", ["1CH 12:4", "1CH 12:5"], "Ishmaiah the Gibeonite"),
        # English 2 Cor 13:12-14 is Original 13:12-13.
        ("2CO 13:12-13", ["2CO 13:12"], "Greet one another with a holy kiss. All the saints"),
        ("2CO 13:14", ["2CO 13:13"], "The grace of the Lord Jesus Christ"),
    ],
)
def test_verses_that_eng_vrs_maps_incompletely(citation, original_refs, text_start, vref_index, vref_map, bible_lines):
    text, indices = citation_to_text_and_vrefs(citation, vref_map, bible_lines)
    assert _original_labels(vref_index, indices) == original_refs
    assert text.startswith(text_start)


def test_bundled_bible_is_in_original_versification(vref_index, bible_lines):
    assert len(bible_lines) == len(vref_index)
    assert looks_like_original_versification(bible_lines, vref_index) is True


def test_reversify_moves_english_numbered_text(vref_index):
    """An eBible file laid out by English numbers, as eBible extracted it in 2025 (BibleNLP/ebible#69)."""
    labels = list(vref_index)
    english_layout = [f"text of {label}" for label in labels]
    for only_in_original in ("DAN 6:29", "MAL 3:19", "JOL 4:1"):
        english_layout[vref_index[only_in_original]] = ""
    assert looks_like_original_versification(english_layout, vref_index) is False

    result = reversify_lines(english_layout, labels, fill={"DAN 5:31": "text of DAN 5:31"})
    assert result.lines[vref_index["DAN 6:1"]] == "text of DAN 5:31"
    assert result.lines[vref_index["DAN 6:2"]] == "text of DAN 6:1"
    assert result.lines[vref_index["DAN 6:29"]] == "text of DAN 6:28"
    assert result.filled == ["DAN 5:31"]
    # Dropped from the input (no English-numbered line) and not in fill:
    assert result.lines[vref_index["MAL 3:19"]] == ""
    assert "MAL 4:1" in result.missing
    assert looks_like_original_versification(result.lines, vref_index) is True


def test_reversify_keeps_deuterocanon_lines(vref_index):
    labels = list(vref_index)
    lines = [""] * len(labels)
    lines[vref_index["TOB 1:1"]] = "The book of the words of Tobit"
    assert reversify_lines(lines, labels).lines[vref_index["TOB 1:1"]] == "The book of the words of Tobit"


def test_reversify_warns_about_text_it_cannot_place(vref_index, caplog):
    labels = list(vref_index)
    lines = [""] * len(labels)
    lines[vref_index["DAN 6:29"]] = "a verse English numbering does not have"
    reversify_lines(lines, labels)
    assert "DAN 6:29" in caplog.text


def test_nt_only_bible_cannot_be_judged(vref_index):
    lines = [""] * len(vref_index)
    lines[vref_index["MAT 1:1"]] = "The book of the genealogy"
    assert looks_like_original_versification(lines, vref_index) is None


def test_check_bible_versification(vref_index, bible_lines):
    check_bible_versification(bible_lines, vref_index)  # the bundled BSB is fine

    ebible_2025_layout = list(bible_lines)
    for only_in_original in ("DAN 6:29", "MAL 3:19", "JOL 4:1"):
        ebible_2025_layout[vref_index[only_in_original]] = ""
    with pytest.raises(ValueError, match="laid out by English verse numbers"):
        check_bible_versification(ebible_2025_layout, vref_index)
    with pytest.raises(ValueError, match=r"lines but vref\.txt has"):
        check_bible_versification(bible_lines[:-1], vref_index)
