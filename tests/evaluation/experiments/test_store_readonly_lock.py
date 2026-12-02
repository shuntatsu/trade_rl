"""A protected Study must remain readable without granting lock-file writes."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.store import StudyStore

pytestmark = pytest.mark.skipif(
    os.name != "posix"
    or os.open not in os.supports_dir_fd
    or not hasattr(os, "O_NOFOLLOW"),
    reason="requires POSIX descriptor-relative shared locks",
)


def _deny_write_opens(monkeypatch, *, deny_read=False):
    real_open = os.open
    observed = []

    def open_checked(path, flags, mode=0o777, *, dir_fd=None):
        if Path(path).name == ".mutation.lock":
            observed.append(flags)
            if deny_read or flags & (
                os.O_ACCMODE | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            ):
                raise PermissionError(errno.EACCES, "synthetic read-only worker")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    # Preserve the actual descriptor-relative route while injecting only the
    # leaf permission error. Otherwise monkeypatch would select the fallback.
    monkeypatch.setattr(os, "open", open_checked)
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {open_checked})
    return observed


def test_existing_lock_supports_read_only_study_reader(tmp_path, monkeypatch):
    writer = StudyStore(tmp_path / "study")
    with writer.mutation_lock():
        writer.publish_json_once("plan.json", {"synthetic": True})
    lock = writer.root / ".mutation.lock"
    before = lock.stat()
    encoded = lock.read_bytes()
    observed = _deny_write_opens(monkeypatch)

    assert StudyStore(writer.root).read_json("plan.json") == {"synthetic": True}
    assert len(observed) == 1
    assert observed[0] & os.O_ACCMODE == os.O_RDONLY
    assert not observed[0] & (os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    assert lock.stat().st_ino == before.st_ino
    assert lock.read_bytes() == encoded


def test_read_only_reader_still_rejects_active_writer(tmp_path, monkeypatch):
    writer = StudyStore(tmp_path / "study")
    with writer.mutation_lock():
        writer.publish_json_once("plan.json", {"synthetic": True})
    reader = StudyStore(writer.root)
    with writer.mutation_lock():
        with monkeypatch.context() as patch:
            observed = _deny_write_opens(patch)
            with pytest.raises(
                ArtifactIntegrityError, match="publication is in progress"
            ):
                reader.read_json("plan.json")
            assert len(observed) == 1
            assert observed[0] & os.O_ACCMODE == os.O_RDONLY
    assert reader.read_json("plan.json") == {"synthetic": True}


def test_permission_failure_does_not_retry_existing_lock_as_writer(
    tmp_path, monkeypatch
):
    writer = StudyStore(tmp_path / "study")
    with writer.mutation_lock():
        writer.publish_json_once("plan.json", {"synthetic": True})
    observed = _deny_write_opens(monkeypatch, deny_read=True)
    with pytest.raises(PermissionError):
        StudyStore(writer.root).read_json("plan.json")
    assert len(observed) == 1
    assert observed[0] & os.O_ACCMODE == os.O_RDONLY


def test_writable_legacy_root_without_lock_remains_readable(tmp_path):
    store = StudyStore(tmp_path / "study")
    (store.root / "plan.json").write_text('{"synthetic":true}', encoding="utf-8")
    lock = store.root / ".mutation.lock"
    assert not lock.exists()
    assert store.read_json("plan.json") == {"synthetic": True}
    assert lock.is_file()


@pytest.mark.parametrize("kind", ["directory", "symlink", "fifo"])
def test_reader_rejects_unsafe_lock_without_mutating_target(tmp_path, kind):
    store = StudyStore(tmp_path / "study")
    (store.root / "plan.json").write_text('{"synthetic":true}', encoding="utf-8")
    lock = store.root / ".mutation.lock"
    outside = tmp_path / "outside"
    outside.write_bytes(b"preserve")
    if kind == "directory":
        lock.mkdir()
    elif kind == "symlink":
        lock.symlink_to(outside)
    else:
        os.mkfifo(lock)
    with pytest.raises(ArtifactIntegrityError, match="Study mutation lock"):
        store.read_json("plan.json")
    assert outside.read_bytes() == b"preserve"
