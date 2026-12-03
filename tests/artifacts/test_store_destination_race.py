from pathlib import Path

import pytest

import trade_rl.artifacts.store as store_module
from trade_rl.artifacts.store import ArtifactStore


@pytest.mark.parametrize("publish", [True, False])
def test_directory_transition_preserves_competing_empty_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish: bool
) -> None:
    store = ArtifactStore(tmp_path)
    stage = store.stage_run("run")
    (stage / "artifact").write_bytes(b"candidate")
    target = (store.runs_root if publish else store.failed_root) / "run"
    original = store_module._replace_directory
    observed = []

    def compete(source: Path, destination: Path) -> None:
        assert source == stage and destination == target
        destination.mkdir()
        observed.append(destination.stat())
        original(source, destination)

    monkeypatch.setattr(store_module, "_replace_directory", compete)
    with pytest.raises(FileExistsError):
        if publish:
            store.publish_run("run", validate=lambda _: True)
        else:
            store.mark_failed("run")

    assert len(observed) == 1
    assert target.stat().st_ino == observed[0].st_ino
    assert list(target.iterdir()) == []
    assert (stage / "artifact").read_bytes() == b"candidate"
    assert not (store.root / "latest.json").exists()


def test_pointer_rollback_preserves_competing_empty_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path)
    stage = store.stage_run("run")
    (stage / "artifact").write_bytes(b"candidate")
    published = store.runs_root / "run"
    original = store_module._replace_directory
    observed = []

    def compete_on_rollback(source: Path, destination: Path) -> None:
        if source == published and destination == stage:
            destination.mkdir()
            observed.append(destination.stat())
        original(source, destination)

    failure = OSError("pointer failed")

    def fail_pointer(path: Path, payload: bytes) -> None:
        raise failure

    monkeypatch.setattr(store_module, "_replace_directory", compete_on_rollback)
    monkeypatch.setattr(store_module, "_atomic_write", fail_pointer)
    with pytest.raises(FileExistsError) as caught:
        store.publish_run("run", validate=lambda _: True)
    assert caught.value.__context__ is failure

    assert len(observed) == 1
    assert stage.stat().st_ino == observed[0].st_ino
    assert list(stage.iterdir()) == []
    assert (published / "artifact").read_bytes() == b"candidate"
    assert not (store.root / "latest.json").exists()


@pytest.mark.parametrize("operation", ["publish", "failed", "rollback"])
def test_directory_transition_refuses_collision_at_native_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    import trade_rl.artifacts.atomic_write as atomic_write

    store = ArtifactStore(tmp_path)
    stage = store.stage_run("run")
    (stage / "artifact").write_bytes(b"candidate")
    published = store.runs_root / "run"
    target = {
        "publish": published,
        "failed": store.failed_root / "run",
        "rollback": stage,
    }[operation]
    original = atomic_write._rename_directory_no_replace
    observed = []

    def compete(source: Path, destination: Path) -> None:
        if destination == target:
            assert not destination.exists()
            destination.mkdir()
            observed.append(destination.stat())
        original(source, destination)

    failure = OSError("pointer failed")

    def fail_pointer(path: Path, payload: bytes) -> None:
        raise failure

    monkeypatch.setattr(atomic_write, "_rename_directory_no_replace", compete)
    if operation == "rollback":
        monkeypatch.setattr(store_module, "_atomic_write", fail_pointer)
    with pytest.raises(FileExistsError) as caught:
        if operation == "failed":
            store.mark_failed("run")
        else:
            store.publish_run("run", validate=lambda _: True)

    if operation == "rollback":
        assert caught.value.__context__ is failure
    assert len(observed) == 1
    assert target.stat().st_ino == observed[0].st_ino
    assert list(target.iterdir()) == []
    candidate = published if operation == "rollback" else stage
    assert (candidate / "artifact").read_bytes() == b"candidate"
    assert not (store.root / "latest.json").exists()
