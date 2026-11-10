"""Tests for the DBL downloader's resume log."""

import json
import pickle

import pytest

pytest.importorskip("boto3")

from sign_bibles_dataset.dataprep.dbl_signbibles.dbl_sign.dbl_utils import DownloadLog


def test_completed_files_survive_a_restart(tmp_path):
    log_file = tmp_path / "manifest_download.log"
    log = DownloadLog(log_file)
    log.mark_completed(tmp_path / "ase" / "video one.mp4")
    log.mark_completed("ase/video two.mp4")

    reloaded = DownloadLog(log_file)
    assert reloaded.is_completed(tmp_path / "ase" / "video one.mp4")
    assert reloaded.is_completed("ase/video two.mp4")
    assert not reloaded.is_completed("ase/video three.mp4")


def test_log_is_plain_json(tmp_path):
    log_file = tmp_path / "download.log"
    DownloadLog(log_file).mark_completed("b.mp4")
    DownloadLog(log_file).mark_completed("a.mp4")
    assert json.loads(log_file.read_text(encoding="utf-8")) == ["a.mp4", "b.mp4"]


def test_accepts_a_string_path(tmp_path):
    log = DownloadLog(str(tmp_path / "download.log"))
    log.mark_completed("a.mp4")
    assert (tmp_path / "download.log").exists()


def test_old_pickle_log_is_ignored_not_executed(tmp_path, caplog):
    """A pickle can run code when loaded; the old format must never be unpickled."""
    marker = tmp_path / "pickle_was_executed"

    class Payload:
        def __reduce__(self):
            return (marker.write_text, ("x",))

    log_file = tmp_path / "download.log"
    log_file.write_bytes(pickle.dumps(Payload()))

    with caplog.at_level("WARNING"):
        log = DownloadLog(log_file)
    assert not marker.exists()
    assert log.completed_files == set()
    assert "Ignoring unreadable download log" in caplog.text


@pytest.mark.parametrize("content", ["", "not json", '{"a": 1}'])
def test_unusable_log_starts_empty(tmp_path, content):
    log_file = tmp_path / "download.log"
    log_file.write_text(content, encoding="utf-8")
    assert DownloadLog(log_file).completed_files == set()


def test_cleanup_removes_the_file_and_is_repeatable(tmp_path):
    log_file = tmp_path / "download.log"
    log = DownloadLog(log_file)
    log.mark_completed("a.mp4")
    log.cleanup()
    log.cleanup()
    assert not log_file.exists()
    assert not log.is_completed("a.mp4")


def test_progress_window_reports_missing_tkinter(monkeypatch):
    from sign_bibles_dataset.dataprep.dbl_signbibles.dbl_sign import dbl_utils

    monkeypatch.setattr(dbl_utils, "tk", None)
    with pytest.raises(RuntimeError, match="needs tkinter"):
        dbl_utils.DownloadProgressWindow()
