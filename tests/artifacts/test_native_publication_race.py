"""Real filesystem oracles for the shared no-replace boundary."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from trade_rl.artifacts.atomic_write import atomic_rename_directory


def test_two_empty_stages_cannot_both_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "published"
    sources = [tmp_path / "first", tmp_path / "second"]
    for source in sources:
        source.mkdir()
    inodes = [source.stat().st_ino for source in sources]
    barrier = Barrier(2)
    original = Path.exists

    def synchronize_after_precheck(path: Path) -> bool:
        result = original(path)
        if path == target and not result:
            barrier.wait(timeout=10)
        return result

    def publish(source: Path) -> bool:
        try:
            atomic_rename_directory(source, target)
        except FileExistsError:
            return False
        return True

    with monkeypatch.context() as patch:
        patch.setattr(Path, "exists", synchronize_after_precheck)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(publish, sources))
    assert results.count(True) == 1
    winner = results.index(True)
    loser = 1 - winner
    assert not sources[winner].exists()
    assert sources[loser].stat().st_ino == inodes[loser]
    assert target.stat().st_ino == inodes[winner]
    assert not tuple(target.iterdir())


def test_native_rename_refuses_file_appearing_during_precheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = tmp_path / "stage", tmp_path / "published"
    source.mkdir()
    (source / "receipt").write_bytes(b"candidate")
    original = Path.is_symlink
    observed = []

    def compete(path: Path) -> bool:
        result = original(path)
        if path == target:
            target.write_bytes(b"competitor")
            observed.append(target.stat().st_ino)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_symlink", compete)
        with pytest.raises(FileExistsError):
            atomic_rename_directory(source, target)
    assert observed == [target.stat().st_ino]
    assert target.read_bytes() == b"competitor"
    assert (source / "receipt").read_bytes() == b"candidate"
