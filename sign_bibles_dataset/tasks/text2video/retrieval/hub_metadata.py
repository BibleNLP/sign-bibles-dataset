"""
Read sample metadata straight from the published WebDataset shards on the Hugging Face Hub.

Only the tar headers and the small ``.json`` and ``.transcripts.json`` members
are fetched, with HTTP range requests, so no video is downloaded. Reading
every shard takes a few minutes; a few subsets take seconds. The result has
the columns ``build_tasks.py`` needs (``key``, ``subset``, ``transcripts_json``)
plus where each video sits inside its shard, so that one video, or a clip of
it, can be fetched later without downloading the whole shard (``fetch_video_bytes``).

Usage:
    python -m sign_bibles_dataset.tasks.text2video.retrieval.hub_metadata metadata.parquet --subsets ase mzy
"""

import argparse
import io
import json
import logging
import sys
import tarfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

HUB_REPO = "bible-nlp/sign-bibles"
METADATA_MEMBERS = {"json": "metadata_json", "transcripts.json": "transcripts_json"}
VREF_KEY = "biblenlp-vref"


def shard_url(shard: str, repo: str = HUB_REPO, revision: str = "main") -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{shard}"


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP, reading with range requests."""

    def __init__(self, url: str, session: requests.Session | None = None, timeout: float = 300):
        self._session = session or requests.Session()
        self._timeout = timeout
        response = self._session.head(url, allow_redirects=True, timeout=timeout)
        response.raise_for_status()
        self.url = response.url  # after redirects, so each read goes straight to the file
        self.size = int(response.headers["Content-Length"])
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self.size}[whence]
        self._position = max(origin + offset, 0)
        return self._position

    def read_range(self, start: int, length: int) -> bytes:
        if length <= 0 or start >= self.size:
            return b""
        end = min(start + length, self.size) - 1
        response = self._session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=self._timeout)
        response.raise_for_status()
        if response.status_code != requests.codes.partial_content:
            raise OSError(f"{self.url} ignored the range request (HTTP {response.status_code})")
        return response.content

    def readinto(self, buffer) -> int:
        data = self.read_range(self._position, len(buffer))
        buffer[: len(data)] = data
        self._position += len(data)
        return len(data)


def open_remote_tar(url: str, session: requests.Session | None = None) -> tarfile.TarFile:
    """Open a tar file on a web server for reading, without downloading it."""
    return tarfile.open(fileobj=io.BufferedReader(HttpRangeFile(url, session), buffer_size=4096), mode="r:")


def split_member_name(name: str) -> tuple[str, str]:
    """``"dir/key.transcripts.json"`` -> ``("key", "transcripts.json")``, as WebDataset splits names."""
    key, _, suffix = name.rsplit("/", 1)[-1].partition(".")
    return key, suffix


def rows_from_tar(tar: tarfile.TarFile, shard: str) -> list[dict]:
    """One metadata row per sample in an open WebDataset tar."""
    samples: dict[str, dict] = {}
    for member in tar:
        if not member.isfile():
            continue
        key, suffix = split_member_name(member.name)
        if not suffix:
            continue
        row = samples.setdefault(
            key, {"key": key, "subset": key.split("_", 1)[0], "shard": shard, "mp4_offset": None, "mp4_size": None}
        )
        if suffix == "mp4":
            row["mp4_offset"], row["mp4_size"] = member.offset_data, member.size
        elif suffix in METADATA_MEMBERS:
            row[METADATA_MEMBERS[suffix]] = tar.extractfile(member).read().decode("utf-8")
    rows = list(samples.values())
    for row in rows:
        transcripts = json.loads(row.get("transcripts_json") or "[]")
        row["biblenlp_vrefs"] = sorted({int(v) for transcript in transcripts for v in transcript.get(VREF_KEY, [])})
    return rows


def list_shards(subsets: Iterable[str] | None = None, repo: str = HUB_REPO) -> list[str]:
    """Paths of the dataset's ``.tar`` shards, optionally only those of some language subsets."""
    from huggingface_hub import HfApi  # in the dataprep and dev extras, and preinstalled on Colab

    wanted = tuple(f"{subset}/" for subset in subsets) if subsets else ("",)
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(path for path in files if path.endswith(".tar") and path.startswith(wanted))


def fetch_metadata(
    subsets: Iterable[str] | None = None, workers: int = 16, repo: str = HUB_REPO, progress: bool = True
) -> pd.DataFrame:
    """
    Metadata of every sample in the shards of ``subsets`` (all subsets if None).

    Shards that fail to read are logged and left out; the DataFrame's
    ``attrs["failed_shards"]`` lists them.

    Raises:
        RuntimeError: no shard could be read.

    """
    shards = list_shards(subsets, repo)
    if not shards:
        raise ValueError(f"No shards found for subsets {subsets!r} in {repo}")

    def read_shard(shard: str) -> list[dict]:
        with requests.Session() as session, open_remote_tar(shard_url(shard, repo), session) as tar:
            return rows_from_tar(tar, shard)

    rows: list[dict] = []
    failed: list[str] = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(read_shard, shard): shard for shard in shards}
        for future in tqdm(as_completed(futures), total=len(futures), desc="shards", disable=not progress):
            try:
                rows.extend(future.result())
            # ValueError covers corrupt JSON and text, KeyError a response without Content-Length.
            except (OSError, requests.RequestException, tarfile.TarError, ValueError, KeyError) as error:
                logger.warning("Could not read %s: %r", futures[future], error)
                failed.append(futures[future])

    if not rows:
        raise RuntimeError(f"Could not read any of the {len(shards)} shards: {', '.join(sorted(failed))}")
    metadata = pd.DataFrame(rows).sort_values(["shard", "key"], ignore_index=True)
    metadata.attrs["failed_shards"] = sorted(failed)
    return metadata


def fetch_video_bytes(row: pd.Series | dict, repo: str = HUB_REPO, max_bytes: int = 200_000_000) -> bytes:
    """
    Download one sample's mp4 from inside its shard, using the offset from ``fetch_metadata``.

    Raises:
        ValueError: the sample has no mp4, or it is larger than ``max_bytes``.

    """
    offset, size = row["mp4_offset"], row["mp4_size"]
    if pd.isna(offset):
        raise ValueError(f"{row['key']} has no mp4")
    if size > max_bytes:
        raise ValueError(f"{row['key']} is {size / 1e6:.0f} MB, more than max_bytes ({max_bytes / 1e6:.0f} MB)")
    with requests.Session() as session:
        return HttpRangeFile(shard_url(row["shard"], repo), session).read_range(int(offset), int(size))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read sample metadata from the Hub shards, without the videos")
    parser.add_argument("output", type=Path, help="metadata.parquet to write")
    parser.add_argument("--subsets", nargs="+", help="Language subsets, e.g. ase mzy (default: all)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--repo", default=HUB_REPO)
    parser.add_argument(
        "--allow-partial", action="store_true", help="Write the samples that could be read even if some shards failed"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # huggingface_hub logs every request at INFO

    metadata = fetch_metadata(args.subsets, args.workers, args.repo)
    failed = metadata.attrs["failed_shards"]
    if failed:
        logger.warning("%d shards could not be read: %s", len(failed), ", ".join(failed))
        if not args.allow_partial:
            # Tasks built from incomplete metadata would silently differ from the published ones.
            sys.exit(f"Not writing {args.output}: retry, or pass --allow-partial to write what was read")
    metadata.to_parquet(args.output, index=False)
    logger.info("%d samples from %d shards -> %s", len(metadata), metadata["shard"].nunique(), args.output)


if __name__ == "__main__":
    main()
