"""Synthetic RED: a post-builder stage mutation must not become trusted Study evidence."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from trade_rl.evaluation.experiments import store as store_module
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.store import StudyStore


@pytest.mark.skipif(
    os.name != "posix" or not Path("/proc/self/fd").is_dir(),
    reason="requires Linux descriptor-relative publication",
)
def test_directory_publish_rejects_new_file_added_during_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StudyStore(tmp_path / "study")
    original = store_module.atomic_rename_directory
    injected = False

    def inject_before_rename(source: str | Path, target: str | Path) -> Path:
        nonlocal injected
        if Path(target).name == "synthetic" and not injected:
            injected = True
            (Path(source) / "forged.json").write_text(
                '{"trusted":false}', encoding="utf-8"
            )
        return original(source, target)

    monkeypatch.setattr(store_module, "atomic_rename_directory", inject_before_rename)

    with pytest.raises(ArtifactIntegrityError, match="(contents|integrity|changed)"):
        store.publish_directory_once(
            "evidence/synthetic",
            lambda stage: (stage / "genuine.json").write_text(
                '{"trusted":true}', encoding="utf-8"
            ),
        )
    assert injected, "injection must execute inside the publication window"
    assert not (store.root / "evidence/synthetic").exists()


@pytest.mark.skipif(
    os.name != "posix" or not Path("/proc/self/fd").is_dir(),
    reason="requires Linux descriptor-relative publication",
)
def test_directory_publish_rejects_payload_change_during_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StudyStore(tmp_path / "study")
    original = store_module.atomic_rename_directory
    injected = False

    def inject_before_rename(source: str | Path, target: str | Path) -> Path:
        nonlocal injected
        if Path(target).name == "synthetic" and not injected:
            injected = True
            (Path(source) / "genuine.json").write_text(
                '{"trusted":false}', encoding="utf-8"
            )
        return original(source, target)

    monkeypatch.setattr(store_module, "atomic_rename_directory", inject_before_rename)

    with pytest.raises(ArtifactIntegrityError, match="(contents|integrity|changed)"):
        store.publish_directory_once(
            "evidence/synthetic",
            lambda stage: (stage / "genuine.json").write_text(
                '{"trusted":true}', encoding="utf-8"
            ),
        )
    assert injected, "modification must execute inside the publication window"
    assert not (store.root / "evidence/synthetic").exists()


@pytest.mark.skipif(
    os.name != "posix" or not Path("/proc/self/fd").is_dir(),
    reason="requires Linux descriptor-relative publication",
)
def test_directory_publish_rejects_post_rename_extra_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published inode can be changed after rename, before commit validation."""
    store = StudyStore(tmp_path / "study")
    original = store_module.atomic_rename_directory
    injected = False

    def inject_after_rename(source: str | Path, target: str | Path) -> Path:
        nonlocal injected
        result = original(source, target)
        if Path(target).name == "synthetic" and not injected:
            injected = True
            (Path(target) / "forged.json").write_text(
                '{"trusted":false}', encoding="utf-8"
            )
        return result

    monkeypatch.setattr(store_module, "atomic_rename_directory", inject_after_rename)
    with pytest.raises(ArtifactIntegrityError, match="(contents|integrity|changed)"):
        store.publish_directory_once(
            "evidence/synthetic",
            lambda stage: (stage / "genuine.json").write_text(
                '{"trusted":true}', encoding="utf-8"
            ),
        )
    assert injected
    assert not (store.root / "evidence/synthetic").exists()


def test_directory_publish_preserves_nested_binary_and_empty_directory(
    tmp_path: Path,
) -> None:
    """The integrity inventory must not reject a valid nested builder tree."""
    store = StudyStore(tmp_path / "study")

    def builder(stage: Path) -> None:
        (stage / "runs" / "seed-1").mkdir(parents=True)
        (stage / "runs" / "seed-1" / "weights.bin").write_bytes(b"\0\xff\x01")
        (stage / "empty").mkdir()
        (stage / "manifest.json").write_text('{"valid":true}', encoding="utf-8")

    published = store.publish_directory_once("evidence/synthetic", builder)
    assert (published / "runs/seed-1/weights.bin").read_bytes() == b"\0\xff\x01"
    assert (published / "empty").is_dir()
    assert store.read_json("evidence/synthetic/manifest.json") == {"valid": True}


@pytest.mark.skipif(
    os.name != "posix" or not Path("/proc/self/fd").is_dir(),
    reason="requires Linux descriptor-relative publication",
)
@pytest.mark.parametrize("fault", ["growth", "premature_eof", "complete"])
@pytest.mark.parametrize("phase", ["before_rename", "after_rename"])
def test_directory_inventory_binds_reads_to_opened_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, phase: str
) -> None:
    store = StudyStore(tmp_path / "study")
    initial = b"genuine"
    extra = b"x" * (2 * 1024 * 1024)
    real_fdopen = os.fdopen
    reads: list[tuple[int, int]] = []
    injected = False
    original_rename = store_module.atomic_rename_directory
    renamed = False

    def track_rename(source: str | Path, target: str | Path) -> Path:
        nonlocal renamed
        result = original_rename(source, target)
        if Path(target).name == "synthetic":
            renamed = True
        return result

    monkeypatch.setattr(store_module, "atomic_rename_directory", track_rename)

    class FaultRead:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def read(self, size: int = -1) -> bytes:
            nonlocal injected
            if not injected:
                injected = True
                if fault == "growth":
                    # Mutate the actual open inode after the inventory fstat.
                    with open(f"/proc/self/fd/{self.handle.fileno()}", "ab") as writer:
                        writer.write(extra)
                elif fault == "premature_eof":
                    reads.append((size, 0))
                    return b""
            data = self.handle.read(size)
            reads.append((size, len(data)))
            return data

    def faulty_fdopen(fd, *args, **kwargs):
        handle = real_fdopen(fd, *args, **kwargs)
        if (
            not injected
            and renamed == (phase == "after_rename")
            and os.readlink(f"/proc/self/fd/{fd}").endswith("/genuine.bin")
        ):
            return FaultRead(handle)
        return handle

    monkeypatch.setattr(store_module.os, "fdopen", faulty_fdopen)

    def builder(stage: Path) -> None:
        (stage / "genuine.bin").write_bytes(initial)

    if fault == "complete":
        target = store.publish_directory_once("evidence/synthetic", builder)
        assert (target / "genuine.bin").read_bytes() == initial
    else:
        with pytest.raises(
            ArtifactIntegrityError, match="changed during (inventory|publication)"
        ):
            store.publish_directory_once("evidence/synthetic", builder)
        assert not (store.root / "evidence/synthetic").exists()
        if phase == "before_rename":
            assert not renamed, "invalid inventory must never reach publication"
    assert injected
    # An initially small file must not grant an unbounded concurrent writer
    # a correspondingly unbounded hashing/read budget.
    assert sum(actual for _, actual in reads) <= len(initial) + 1
    if fault == "growth":
        assert all(0 < requested <= len(initial) + 1 for requested, _ in reads)


@pytest.mark.parametrize("size", [0, 1024 * 1024, 1024 * 1024 + 1])
def test_directory_inventory_preserves_complete_chunk_boundaries(
    tmp_path: Path, size: int
) -> None:
    store = StudyStore(tmp_path / "study")
    payload = (b"\x00\xff" * ((size + 1) // 2))[:size]
    published = store.publish_directory_once(
        "evidence/synthetic", lambda stage: (stage / "payload.bin").write_bytes(payload)
    )
    assert (published / "payload.bin").read_bytes() == payload
