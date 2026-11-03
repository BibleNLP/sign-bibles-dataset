"""Tests for converting WebDataset samples to a VideoFolder layout."""

import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep.webdataset_to_videofolder import (
    ConversionError,
    collect_samples,
    iter_rows,
    sidecar_column,
    split_key_and_suffix,
    write_metadata,
    write_readme,
)

KEY_WITH_DWPOSE = "ase_cbt_expanded_cbt-119-ase-3-passage _ the beast from the sea"
KEY_WITHOUT_DWPOSE = "ase_cbt_cbt-001-ase-3-passage _ god creates the world"
TRANSCRIPTS = [
    {"start_frame": 0, "end_frame": 25, "text": "In the beginning", "biblenlp-vref": [0, 1]},
    {"start_frame": 25, "end_frame": 50, "text": "and the earth", "biblenlp-vref": [1, 2]},
]


def _make_shard_dir(directory: Path, video_bytes: bytes | None = None) -> Path:
    directory.mkdir(parents=True)
    for key in (KEY_WITH_DWPOSE, KEY_WITHOUT_DWPOSE):
        (directory / f"{key}.mp4").write_bytes(video_bytes or b"not really a video")
        (directory / f"{key}.json").write_text(json.dumps({"total_frames": 50}), encoding="utf-8")
        (directory / f"{key}.transcripts.json").write_text(json.dumps(TRANSCRIPTS), encoding="utf-8")
        (directory / f"{key}.pose-mediapipe.pose").write_bytes(b"pose")
        (directory / f"{key}.model_e1s-1.eaf").write_text("<ANNOTATION_DOCUMENT/>", encoding="utf-8")
    (directory / f"{KEY_WITH_DWPOSE}.pose-dwpose.npz").write_bytes(b"npz")
    return directory


def _convert(inputs: list[Path], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(iter_rows(collect_samples(inputs), output_dir, link=True))
    write_metadata(rows, output_dir)
    write_readme(output_dir, "test/repo")
    return output_dir


def test_split_key_and_suffix_uses_first_dot() -> None:
    assert split_key_and_suffix("dir/a b _ c.pose-mediapipe.pose") == ("a b _ c", "pose-mediapipe.pose")
    with pytest.raises(ConversionError):
        split_key_and_suffix("no_suffix")


@pytest.mark.parametrize("suffix", ["pose-mediapipe.pose", "pose-dwpose.npz", "model_e1s-1.eaf", "x.file_name"])
def test_sidecar_columns_are_never_video_columns(suffix: str) -> None:
    column = sidecar_column(suffix)
    assert column.endswith("_path")
    assert not column.endswith("_file_name")


def test_folder_and_tar_inputs_give_same_metadata(tmp_path: Path) -> None:
    shard_dir = _make_shard_dir(tmp_path / "shard")
    shard_tar = tmp_path / "shard.tar"
    with tarfile.open(shard_tar, "w") as tar:
        for path in sorted(shard_dir.iterdir()):
            tar.add(path, arcname=path.name)

    from_dir = pq.read_table(_convert([shard_dir], tmp_path / "out_dir") / "metadata.parquet")
    from_tar = pq.read_table(_convert([shard_tar], tmp_path / "out_tar") / "metadata.parquet")
    assert from_dir.equals(from_tar)


def test_metadata_rows(tmp_path: Path) -> None:
    output_dir = _convert([_make_shard_dir(tmp_path / "shard")], tmp_path / "out")
    rows = {row["key"]: row for row in pq.read_table(output_dir / "metadata.parquet").to_pylist()}

    assert set(rows) == {KEY_WITH_DWPOSE, KEY_WITHOUT_DWPOSE}
    for row in rows.values():
        assert row["biblenlp_vrefs"] == [0, 1, 2]  # vref 0 (GEN 1:1) kept
        assert " " not in row["file_name"]
        assert (output_dir / row["file_name"]).is_file()
        assert (output_dir / row["pose_mediapipe_path"]).is_file()
    assert rows[KEY_WITHOUT_DWPOSE]["pose_dwpose_path"] is None
    assert (output_dir / rows[KEY_WITH_DWPOSE]["pose_dwpose_path"]).is_file()


def test_sample_without_video_raises(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shard"
    shard_dir.mkdir()
    (shard_dir / "key.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ConversionError):
        list(iter_rows(collect_samples([shard_dir]), tmp_path / "out", link=False))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to make a real mp4")
def test_load_dataset_reads_videos_by_path(tmp_path: Path) -> None:
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("torchcodec")
    video = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=64x48:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    output_dir = _convert([_make_shard_dir(tmp_path / "shard", video.read_bytes())], tmp_path / "out")

    ds = datasets.load_dataset(str(output_dir), split="train")
    assert isinstance(ds.features["video"], datasets.Video)
    assert ds.features["pose_mediapipe_path"] == datasets.Value("string")
    stored = ds.cast_column("video", datasets.Video(decode=False))[0]["video"]
    assert stored["bytes"] is None  # video bytes stay out of Arrow
    assert ds[0]["video"].metadata.num_frames == 10


def test_upload_uses_existing_hfapi_methods(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest import mock

    import huggingface_hub

    from sign_bibles_dataset.dataprep.dbl_signbibles.huggingface_prep import webdataset_to_videofolder

    # autospec: calling a method that does not exist in the installed huggingface_hub raises AttributeError
    api = mock.create_autospec(huggingface_hub.HfApi, instance=True)
    monkeypatch.setattr(webdataset_to_videofolder, "HfApi", mock.Mock(return_value=api))
    shard_dir = _make_shard_dir(tmp_path / "shard")
    monkeypatch.setattr(
        "sys.argv", ["prog", str(shard_dir), str(tmp_path / "out"), "--repo-id", "a/b", "--upload", "--public"]
    )

    webdataset_to_videofolder.main()

    assert [call[0] for call in api.method_calls] == ["create_repo", "update_repo_settings", "upload_folder"]
