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


def test_full_study_inspection_uses_existing_read_only_lock(tmp_path, monkeypatch):
    from tests.evaluation.experiments.test_workflow import _with_baseline
    from trade_rl.evaluation.experiments import inspect_study

    root, _dataset_root, expected = _with_baseline(tmp_path, monkeypatch)
    lock = root / ".mutation.lock"
    before = lock.stat()
    original = lock.read_bytes()
    observed = _deny_write_opens(monkeypatch)

    assert inspect_study(root) == expected
    # Exactly one shared descriptor protects the whole reconstruction,
    # including its nested JSON reads; no write/create fallback is used.
    assert len(observed) == 1
    assert observed[0] & os.O_ACCMODE == os.O_RDONLY
    assert not observed[0] & (os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    assert lock.stat().st_ino == before.st_ino
    assert lock.read_bytes() == original


def test_full_study_inspection_holds_shared_lock_across_evidence_reads(
    tmp_path, monkeypatch
):
    import fcntl

    from tests.evaluation.experiments.test_workflow import _with_baseline
    from trade_rl.evaluation.experiments import inspect_study, inspection

    root, _dataset_root, expected = _with_baseline(tmp_path, monkeypatch)
    lock = root / ".mutation.lock"
    real_load = inspection._load_evidence_node
    observed = []

    def check_graph_lock(*args, **kwargs):
        # Independent descriptors on the same inode: another reader must be
        # admissible, while a cooperating writer must be excluded throughout.
        with lock.open("rb") as other_reader, lock.open("r+b") as writer:
            fcntl.flock(other_reader.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(other_reader.fileno(), fcntl.LOCK_UN)
            with pytest.raises(BlockingIOError):
                fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            observed.append("before")
            result = real_load(*args, **kwargs)
            with pytest.raises(BlockingIOError):
                fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            observed.append("after")
        return result

    monkeypatch.setattr(inspection, "_load_evidence_node", check_graph_lock)
    assert inspect_study(root) == expected
    assert observed == ["before", "after"]
    with lock.open("r+b") as writer:
        fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(writer.fileno(), fcntl.LOCK_UN)


def test_full_inspection_error_releases_shared_lock(tmp_path, monkeypatch):
    import fcntl

    from tests.evaluation.experiments.test_workflow import _with_baseline
    from trade_rl.evaluation.experiments import inspect_study, inspection

    root, _dataset_root, _expected = _with_baseline(tmp_path, monkeypatch)
    lock = root / ".mutation.lock"

    def reject(*args, **kwargs):
        with lock.open("r+b") as writer:
            with pytest.raises(BlockingIOError):
                fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise ArtifactIntegrityError("synthetic reconstruction failure")

    monkeypatch.setattr(inspection, "_load_evidence_node", reject)
    with pytest.raises(
        ArtifactIntegrityError, match="synthetic reconstruction failure"
    ):
        inspect_study(root)
    with lock.open("r+b") as writer:
        fcntl.flock(writer.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(writer.fileno(), fcntl.LOCK_UN)


def test_nested_read_scope_cannot_upgrade_to_mutation_lock(tmp_path):
    from trade_rl.evaluation.experiments.errors import InvalidExperimentStateError

    store = StudyStore(tmp_path / "study")
    with store.mutation_lock():
        store.publish_json_once("plan.json", {"synthetic": True})
    with store._publication_read_lock(blocking=True):
        assert store.read_json("plan.json") == {"synthetic": True}
        with pytest.raises(InvalidExperimentStateError, match="read-only inspection"):
            with store.mutation_lock():
                pytest.fail("mutation acquired inside shared read scope")
        assert store.read_json("plan.json") == {"synthetic": True}
    with store.mutation_lock():
        store.publish_json_once("later.json", {"synthetic": True})
    assert store.read_json("later.json") == {"synthetic": True}


def test_full_inspection_of_os_read_only_study(tmp_path, monkeypatch):
    import stat

    from tests.evaluation.experiments.test_workflow import _with_baseline
    from trade_rl.evaluation.experiments import inspect_study

    root, _dataset_root, expected = _with_baseline(tmp_path, monkeypatch)
    paths = [root, *root.rglob("*")]
    modes = {path: stat.S_IMODE(path.stat().st_mode) for path in paths}
    contents = {path: path.read_bytes() for path in paths if path.is_file()}
    lock = root / ".mutation.lock"
    try:
        for path, mode in modes.items():
            path.chmod(mode & ~0o222)
        # Verify that the actual kernel policy, not a mocked permission
        # error or chmod alone, denies the original write-open operation.
        try:
            with lock.open("r+b"):
                pass
        except PermissionError:
            pass
        else:
            pytest.skip("effective credentials bypass file write permissions")
        assert inspect_study(root) == expected
        assert set([root, *root.rglob("*")]) == set(paths)
        for path, data in contents.items():
            assert path.read_bytes() == data
    finally:
        for path, mode in modes.items():
            path.chmod(mode)


def test_read_scope_refuses_direct_json_publication(tmp_path):
    from trade_rl.evaluation.experiments.errors import InvalidExperimentStateError

    store = StudyStore(tmp_path / "study")
    with store.mutation_lock():
        store.publish_json_once("plan.json", {"synthetic": True})
    with store._publication_read_lock(blocking=True):
        with pytest.raises(InvalidExperimentStateError, match="read-only inspection"):
            store.publish_json_once("unexpected.json", {"synthetic": True})
        assert not (store.root / "unexpected.json").exists()
        assert store.read_json("plan.json") == {"synthetic": True}
    # The ordinary standalone publication contract remains available after
    # the scope exits; it must not create an implicit OS lock dependency.
    assert store.publish_json_once("later.json", {"synthetic": True}).is_file()
