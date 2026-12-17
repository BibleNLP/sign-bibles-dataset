r"""
Convert an eBible corpus file laid out by English verse numbers to Original versification.

eBible's corpus files are meant to have one line per ``metadata/vref.txt`` line, in the
Original versification. While eBible's versification detection was broken
(BibleNLP/ebible#43, #69), English Bibles were extracted as if they were already
Original: each verse sits on the line with its English number, and the ~130 verses
that exist only in English numbering (Daniel 5:31, Malachi 4, Joel 2:28-32, ...)
were dropped. This script moves every verse to its Original line, and can take the
dropped verses from the translation's USFM.

Example, rebuilding the bundled BSB (see data/README.md)::

    python -m sign_bibles_dataset.dataprep.dbl_signbibles.ebible_utils.reversify_ebible_text \
        ebible/corpus/eng-engbsb.txt ebible/metadata/vref.txt data/eng-engbsb.txt \
        --fill-usfm engbsb_usfm/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from machine.corpora import UsfmFileTextCorpus

if __package__:
    from .versification import get_versification, looks_like_original_versification, reversify_lines
    from .vref_lookup import load_bible_lines, load_vref_index
else:  # run as a script from this folder
    from versification import get_versification, looks_like_original_versification, reversify_lines
    from vref_lookup import load_bible_lines, load_vref_index

logger = logging.getLogger(__name__)


def read_usfm_verses(usfm_dir: Path, versification: str, file_pattern: str) -> dict[str, str]:
    """Verse text from a folder of USFM files, keyed by ``"BOOK C:V"`` in ``versification``."""
    corpus = UsfmFileTextCorpus(usfm_dir, versification=get_versification(versification), file_pattern=file_pattern)
    verses: dict[str, str] = {}
    with corpus.get_rows() as rows:
        for row in rows:
            if row.text:
                label = str(row.ref.verse_ref)
                verses[label] = f"{verses[label]} {row.text}" if label in verses else row.text
    return verses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="eBible corpus file laid out by its own verse numbers")
    parser.add_argument("vref", type=Path, help="eBible metadata/vref.txt")
    parser.add_argument("output", type=Path, help="Where to write the Original-versification file")
    parser.add_argument("--source-versification", default="English")
    parser.add_argument("--fill-usfm", type=Path, help="USFM folder to take verses missing from the input from")
    parser.add_argument(
        "--usfm-pattern", default="*.usfm", help="Glob for the USFM files (default: *.usfm, as in eBible's zips)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    vref_index = load_vref_index(args.vref)
    vref_labels = list(vref_index)
    lines = load_bible_lines(args.input)
    if len(lines) != len(vref_labels):
        raise SystemExit(f"{args.input} has {len(lines)} lines but {args.vref} has {len(vref_labels)}")
    if looks_like_original_versification(lines, vref_index):
        raise SystemExit(f"{args.input} already looks converted to Original versification; nothing to do.")

    fill = read_usfm_verses(args.fill_usfm, args.source_versification, args.usfm_pattern) if args.fill_usfm else {}
    if args.fill_usfm and not fill:
        raise SystemExit(f"No verses read from {args.fill_usfm} with --usfm-pattern {args.usfm_pattern!r}")
    result = reversify_lines(lines, vref_labels, args.source_versification, fill=fill)
    if fill:
        logger.info("Took %d verses from %s: %s", len(result.filled), args.fill_usfm, result.filled)
    logger.info("%d %s verses have no text: %s", len(result.missing), args.source_versification, result.missing)

    args.output.write_text("\n".join(result.lines) + "\n", encoding="utf-8")
    logger.info("Wrote %d lines to %s", len(result.lines), args.output)


if __name__ == "__main__":
    main()
