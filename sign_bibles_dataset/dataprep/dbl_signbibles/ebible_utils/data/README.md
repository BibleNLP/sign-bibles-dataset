# Bundled data

## vref.txt

An **unedited** copy of `metadata/vref.txt` from the [eBible corpus](https://github.com/BibleNLP/ebible). The file is the same at commits `05fa7c8` (2023) and `c531ff2` (2025). It lists one verse per line in the **Original** versification, which uses Hebrew numbering in the Old Testament. A *vref index* is a line number in this file, starting from 0.

`tests/test_versification.py` checks its sha256, so it can't drift from upstream. Don't edit it. A citation that uses different verse numbers goes through `versification.py`. An earlier copy had its `DAN 6:1` line renamed to `DAN 5:31` by hand; that edit has been removed.

## eng-engbsb.txt

The Berean Standard Bible (public domain), one line per `vref.txt` line, **converted to Original versification**.

eBible's own `corpus/eng-engbsb.txt` can't be used as it is. eBible's versification detection was broken when the file was extracted (BibleNLP/ebible#43, #69), with two results:
- each English verse sits on the line with its *English* number;
- the 136 verses that exist only in English numbering were dropped. These include Daniel 5:31, Malachi 4, Joel 2:28-32 and Acts 19:41.

This copy was built from two sources:
- eBible's file (sha256 `27feb880…bca9545`, identical at `c531ff2`), with every verse moved to its Original line. For example, English Daniel 5:31 is now on `DAN 6:1` and English Malachi 4:1 on `MAL 3:19`.
- The 136 dropped verses, taken from eBible's own BSB USFM, https://ebible.org/Scriptures/engbsb_usfm.zip (files dated 2026-12-08).

The command:

```
python -m sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.reversify_ebible_text \
    ebible/corpus/eng-engbsb.txt ebible/metadata/vref.txt \
    sign_bibles_dataset/dataprep/dbl_signbibles/ebible_utils/data/eng-engbsb.txt \
    --fill-usfm engbsb_usfm/ --usfm-pattern "*.usfm"
```

Known gaps:
- Verses the BSB omits, such as Matt 17:21 and Acts 8:37, are blank, as before.
- The titles of the Psalms are not verses in English numbering, so their Original lines are blank. For example, `PSA 51:1-2` is blank and English Psalm 51:1 is on `PSA 51:3`.
- Four English verses each cover two Original verses: Num 26:1 (Original 25:19 and 26:1), 1 Sam 20:42 (20:42 and 21:1), 1 Kgs 22:43 (22:43 and 22:44) and 1 Chr 12:4 (12:4 and 12:5). The text can't be split, so it sits on the second line and the first is blank, as in eBible's 2023 extractions. A citation of the English verse returns both lines.
- In 2 Cor 13, English 13:12-13 is Original 13:12 and English 13:14 is Original 13:13. `sil-machine`'s `eng.vrs` gets these wrong, so `versification.py` corrects them, along with the split verses.

Once eBible re-extracts its corpus with working versification detection, this file can be replaced by eBible's own.

## usfm_book_identifiers.csv

Made from https://ubsicap.github.io/usfm/identification/books.html.
