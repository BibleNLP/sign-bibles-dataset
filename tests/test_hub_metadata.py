import io
import json
import tarfile

import pytest

from sign_bibles_dataset.tasks.text2video.retrieval import hub_metadata
from sign_bibles_dataset.tasks.text2video.retrieval.hub_metadata import rows_from_tar, split_member_name


def _tar_with(members: dict[str, bytes]) -> tarfile.TarFile:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    buffer.seek(0)
    return tarfile.open(fileobj=buffer, mode="r:")


def test_split_member_name_splits_at_the_first_dot_of_the_basename():
    assert split_member_name("ase/x/ase_video-1 _ title.transcripts.json") == (
        "ase_video-1 _ title",
        "transcripts.json",
    )
    assert split_member_name("key.mp4") == ("key", "mp4")
    assert split_member_name("README") == ("README", "")


def test_rows_from_tar_reads_metadata_and_locates_the_video():
    transcripts = [{"start_frame": 0, "end_frame": 9, "biblenlp-vref": [5, 3]}, {"biblenlp-vref": [3, 7]}]
    video = b"\x00" * 1500
    with _tar_with(
        {
            "ase_a.mp4": video,
            "ase_a.json": b'{"fps": 30}',
            "ase_a.transcripts.json": json.dumps(transcripts).encode(),
            "mzy_b.json": b"{}",
        }
    ) as tar:
        rows = {row["key"]: row for row in rows_from_tar(tar, "ase/shard_00000-train.tar")}
        offset = tar.getmember("ase_a.mp4").offset_data

    a, b = rows["ase_a"], rows["mzy_b"]
    assert a["subset"] == "ase" and a["shard"] == "ase/shard_00000-train.tar"
    assert a["metadata_json"] == '{"fps": 30}'
    assert json.loads(a["transcripts_json"]) == transcripts
    assert a["biblenlp_vrefs"] == [3, 5, 7]
    assert (a["mp4_offset"], a["mp4_size"]) == (offset, len(video))
    assert b["subset"] == "mzy" and b["mp4_offset"] is None and b["biblenlp_vrefs"] == []


def test_rows_from_an_empty_tar():
    with _tar_with({}) as tar:
        assert rows_from_tar(tar, "empty.tar") == []


@pytest.fixture
def two_shards(monkeypatch):
    """Two shards, "good.tar" holding one sample and "bad.tar" with a corrupt transcripts file."""
    tars = {
        "good.tar": {"ase_a.json": b"{}", "ase_a.transcripts.json": b"[]"},
        "bad.tar": {"ase_b.json": b"{}", "ase_b.transcripts.json": b"[{not json"},
    }
    monkeypatch.setattr(hub_metadata, "list_shards", lambda subsets, repo: sorted(tars))
    monkeypatch.setattr(hub_metadata, "shard_url", lambda shard, repo: shard)
    monkeypatch.setattr(hub_metadata, "open_remote_tar", lambda url, session=None: _tar_with(tars[url]))
    return tars


def test_a_corrupt_shard_is_skipped_and_listed(two_shards):
    metadata = hub_metadata.fetch_metadata(workers=2, progress=False)
    assert metadata["key"].tolist() == ["ase_a"]
    assert metadata.attrs["failed_shards"] == ["bad.tar"]


def test_no_readable_shard_is_an_error(two_shards):
    del two_shards["good.tar"]
    two_shards["good.tar"] = two_shards["bad.tar"]
    with pytest.raises(RuntimeError, match="Could not read any of the 2 shards"):
        hub_metadata.fetch_metadata(workers=2, progress=False)


def test_the_cli_writes_nothing_when_shards_fail_unless_allowed(two_shards, tmp_path):
    output = tmp_path / "metadata.parquet"
    with pytest.raises(SystemExit, match="allow-partial"):
        hub_metadata.main([str(output)])
    assert not output.exists()
    hub_metadata.main([str(output), "--allow-partial"])
    assert output.exists()
