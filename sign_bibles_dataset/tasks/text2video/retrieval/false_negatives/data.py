"""
Download the outside verse-relation lists that the false-negative measurement uses.

* OpenBible.info cross-references (CC-BY, export of 2024-11-04), from the scrollmapper/bible_databases mirror.
* Aland Gospel synopsis pericope numbers (which event each Gospel verse tells), from the N1904
  Text-Fabric dataset (CenterBLC/N1904). README.md, "Data sources", explains the format.

Both are pinned to a commit, so that a rerun reads the same data.

Usage: ``python -m sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.data DATA_DIR``
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

SCROLLMAPPER_COMMIT = "59b18c5af5845728c275d5b7178ad0d024172b1f"
N1904_COMMIT = "def0fd230b9ab77c11c371b273d020b1a573c884"
CROSS_REFERENCES = "cross_references.txt"
N1904_DIR = "n1904"
N1904_FILES = (
    "BOLcomplement/tf/1.0.0/AlandSynopEventNr.tf",
    "tf/1.0.0/book.tf",
    "tf/1.0.0/chapter.tf",
    "tf/1.0.0/verse.tf",
)
_RAW = "https://raw.githubusercontent.com"


def sources() -> dict[str, str]:
    """Path under the data directory -> URL to download it from."""
    files = {
        CROSS_REFERENCES: (
            f"{_RAW}/scrollmapper/bible_databases/{SCROLLMAPPER_COMMIT}/sources/extras/cross_references.txt"
        )
    }
    files.update({f"{N1904_DIR}/{path}": f"{_RAW}/CenterBLC/N1904/{N1904_COMMIT}/{path}" for path in N1904_FILES})
    return files


def download(data_dir: Path, overwrite: bool = False) -> None:
    """Download every source file into ``data_dir`` that is not there yet."""
    with requests.Session() as session:
        for relative, url in sources().items():
            target = data_dir / relative
            if target.exists() and not overwrite:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading %s", url)
            response = session.get(url, timeout=300)
            response.raise_for_status()
            partial = target.with_suffix(target.suffix + ".part")
            partial.write_bytes(response.content)
            partial.replace(target)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    download(args.data_dir, args.overwrite)


if __name__ == "__main__":
    main()
