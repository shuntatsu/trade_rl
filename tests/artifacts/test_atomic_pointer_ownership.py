"""Synthetic filesystem ownership regressions for atomic pointer replacement."""

from pathlib import Path

import pytest

from trade_rl.artifacts import atomic_pointer as pointer


def _stage(target: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(pointer, "_temporary_name_suffix", lambda: "fixed")
    return target.with_name(f".{target.name}.tmp-{pointer.os.getpid()}-fixed")


@pytest.mark.parametrize("existing_output", [False, True])
def test_exclusive_collision_preserves_foreign_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_output: bool
) -> None:
    target = tmp_path / "latest.json"
    if existing_output:
        target.write_bytes(b"OLD")
    stage = _stage(target, monkeypatch)
    stage.write_bytes(b"OTHER_WRITER")

    with pytest.raises(FileExistsError):
        pointer.atomic_replace_bytes(target, b"NEW")

    assert stage.read_bytes() == b"OTHER_WRITER"
    if existing_output:
        assert target.read_bytes() == b"OLD"
    else:
        assert not target.exists()


@pytest.mark.parametrize("directory_sync_fails", [False, True])
def test_post_replace_preserves_reoccupied_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory_sync_fails: bool
) -> None:
    target = tmp_path / "latest.json"
    target.write_bytes(b"OLD")
    stage = _stage(target, monkeypatch)
    real_replace = pointer.os.replace

    def replace_and_reoccupy(source: Path, destination: Path) -> None:
        real_replace(source, destination)
        assert source == stage
        stage.write_bytes(b"OTHER_WRITER")

    def sync_directory(path: Path) -> None:
        assert path == tmp_path
        if directory_sync_fails:
            raise OSError("injected directory sync failure")

    monkeypatch.setattr(pointer.os, "replace", replace_and_reoccupy)
    monkeypatch.setattr(pointer, "_fsync_directory", sync_directory)
    if directory_sync_fails:
        with pytest.raises(pointer.AtomicReplaceDurabilityError) as caught:
            pointer.atomic_replace_bytes(target, b"NEW")
        assert caught.value.replaced is True
        assert caught.value.path == target
        assert isinstance(caught.value.__cause__, OSError)
    else:
        assert pointer.atomic_replace_bytes(
            target, b"NEW"
        ) == pointer.AtomicReplaceResult(target, True, True)

    assert target.read_bytes() == b"NEW"
    assert stage.read_bytes() == b"OTHER_WRITER"


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_pre_replace_failure_removes_owned_stage_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    target = tmp_path / "latest.json"
    target.write_bytes(b"OLD")
    stage = _stage(target, monkeypatch)

    def fail(*args: object) -> None:
        raise OSError("injected pre-replace failure")

    monkeypatch.setattr(pointer.os, failure, fail)
    with pytest.raises(OSError, match="injected pre-replace failure") as caught:
        pointer.atomic_replace_bytes(target, b"NEW")
    assert not isinstance(caught.value, pointer.AtomicReplaceDurabilityError)
    assert target.read_bytes() == b"OLD"
    assert not stage.exists()
