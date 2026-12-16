"""Tests for looking verses up by their line number in an eBible-style text file."""

from pathlib import Path

import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils import vref_lookup
from sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.vref_lookup import (
    get_bible_verse_by_vref_index,
    load_vref_map,
)


@pytest.fixture
def bible(tmp_path: Path) -> Path:
    path = tmp_path / "bible.txt"
    path.write_text("first verse\nsecond verse\n\nfourth verse\n", encoding="utf-8")
    return path


def test_index_zero_is_the_first_verse(bible):
    """Regression: the bounds check was ``0 < index``, so GEN 1:1 came back empty."""
    assert get_bible_verse_by_vref_index(0, bible) == "first verse"


def test_bundled_bible_starts_with_genesis_1_1():
    assert get_bible_verse_by_vref_index(0).startswith("In the beginning")


@pytest.mark.parametrize(("index", "expected"), [(1, "second verse"), (2, ""), (3, "fourth verse")])
def test_lines_map_to_indices(bible, index, expected):
    assert get_bible_verse_by_vref_index(index, bible) == expected


@pytest.mark.parametrize("index", [-1, 4, 10_000])
def test_out_of_range_index_raises(bible, index):
    with pytest.raises(IndexError, match=f"vref index {index} is outside"):
        get_bible_verse_by_vref_index(index, bible)


def test_bible_file_is_read_once(bible, monkeypatch):
    """Regression: the whole file was re-read on every call."""
    vref_lookup._cached_bible_lines.cache_clear()
    calls = []
    original = vref_lookup.load_bible_lines
    monkeypatch.setattr(vref_lookup, "load_bible_lines", lambda path: calls.append(path) or original(path))
    for index in range(4):
        get_bible_verse_by_vref_index(index, bible)
    assert len(calls) == 1


def test_load_vref_map_is_quiet_and_does_not_need_daniel(tmp_path, capsys):
    """Regression: debug prints dumped the whole map and raised KeyError without DAN 6:1."""
    path = tmp_path / "vref.txt"
    path.write_text("GEN 1:1\nGEN 1:2\n", encoding="utf-8")
    assert load_vref_map(path) == {"GEN 1:1": (0,), "GEN 1:2": (1,)}
    assert capsys.readouterr().out == ""


def test_load_vref_map_maps_english_daniel_5_31_to_original_6_1(tmp_path):
    """English DAN 5:31 is Original DAN 6:1; the old hand-made alias got DAN 6:1 wrong."""
    path = tmp_path / "vref.txt"
    path.write_text("DAN 5:30\nDAN 6:1\nDAN 6:2\n", encoding="utf-8")
    vref_map = load_vref_map(path)
    assert vref_map["DAN 5:31"] == (1,)
    assert vref_map["DAN 6:1"] == (2,)


def test_sample_count_accepts_all():
    pytest.importorskip("datasets")
    from sign_bibles_dataset.tasks.text2video.extract_ground_truth_from_webdataset import parse_sample_count

    assert parse_sample_count("all") is None
    assert parse_sample_count("25") == 25
    with pytest.raises(Exception, match="positive integer"):
        parse_sample_count("0")
