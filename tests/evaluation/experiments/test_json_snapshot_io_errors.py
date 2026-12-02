"""Snapshot I/O errors must not be mistaken for malformed JSON bytes."""

from __future__ import annotations

import errno
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pytest

from tests.evaluation.experiments.test_evidence_identity import _published_evidence
from trade_rl.artifacts import verified_file
from trade_rl.evaluation.experiments.bootstrap import _json_reader
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.evidence import load_evidence_set
from trade_rl.evaluation.experiments.store import StudyStore


@pytest.mark.parametrize("reader", ["snapshot", "bootstrap", "store", "evidence"])
@pytest.mark.parametrize(
    "stage, code, suffix",
    [
        ("open", errno.ELOOP, "must be a regular file"),
        ("open", errno.ENOTDIR, "must be a regular file"),
        ("open", errno.EISDIR, "must be a regular file"),
        ("open", errno.ENOENT, "changed during read"),
        ("open", errno.EACCES, "could not be read"),
        ("read", errno.EIO, "could not be read"),
    ],
)
def test_snapshot_io_failure_precedes_json_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
    stage: str,
    code: int,
    suffix: str,
) -> None:
    if reader == "evidence":
        store, plan, _published = _published_evidence(tmp_path, monkeypatch)
        root = store.root / "evidence" / "baseline"
        target = root / "manifest.json"
        label = "EvidenceSet manifest"

        def read():
            return load_evidence_set(root, expected_plan=plan)

    elif reader == "store":
        store = StudyStore(tmp_path / "study")
        target = store.publish_json_once("plan.json", {"value": 1})
        label = "Study artifact"

        def read():
            return store.read_json("plan.json")

    else:
        target = tmp_path / "payload.json"
        target.write_bytes(b'{"value":1}')
        label = "bootstrap config" if reader == "bootstrap" else "snapshot"

        def read():
            if reader == "bootstrap":
                return _json_reader._read_json_object(target, label=label)
            return verified_file.read_regular_file_snapshot(target, field=label)

    original = target.read_bytes()
    real_open = verified_file.open_regular_binary
    observed: list[str] = []
    fault = OSError(code, "synthetic filesystem failure")

    class FaultRead:
        def __init__(self, handle: BinaryIO) -> None:
            self.handle = handle

        def fileno(self) -> int:
            return self.handle.fileno()

        def read(self, size: int = -1) -> bytes:
            observed.append("read")
            raise fault

    @contextmanager
    def injected_open(
        path: Path, *, field: str, buffering: int = -1
    ) -> Iterator[object]:
        if path != target:
            with real_open(path, field=field, buffering=buffering) as handle:
                yield handle
            return
        if stage == "open":
            observed.append("open")
            raise fault
        with real_open(path, field=field, buffering=buffering) as handle:
            yield FaultRead(handle)

    monkeypatch.setattr(verified_file, "open_regular_binary", injected_open)
    expected = ArtifactIntegrityError if reader in {"store", "evidence"} else ValueError
    with pytest.raises(expected, match=f"^{label} {suffix}$") as caught:
        read()
    cause = caught.value.__cause__
    if reader in {"store", "evidence"}:
        assert isinstance(cause, ValueError)
        cause = cause.__cause__
    assert cause is fault
    assert observed == [stage]
    assert target.read_bytes() == original


@pytest.mark.parametrize("check", ["is_symlink", "is_file"])
def test_snapshot_preinspection_io_failure_has_file_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    target = tmp_path / "payload.json"
    target.write_bytes(b'{"value":1}')
    original_check = getattr(Path, check)
    fault = PermissionError(errno.EACCES, "synthetic inspection failure")
    observed = []

    def fail_check(path):
        if path == target:
            observed.append(path)
            raise fault
        return original_check(path)

    monkeypatch.setattr(Path, check, fail_check)
    with pytest.raises(ValueError, match="^snapshot must be a regular file$") as caught:
        verified_file.read_regular_file_snapshot(target, field="snapshot")
    assert caught.value.__cause__ is fault
    assert observed == [target]


@pytest.mark.parametrize(
    "relative, check, label",
    [
        ("manifest.json", "is_symlink", "EvidenceSet manifest"),
        (".", "is_symlink", "EvidenceSet root"),
        (".", "is_dir", "EvidenceSet root"),
        (".", "iterdir", "EvidenceSet root"),
        ("runs", "is_symlink", "EvidenceSet runs"),
        ("runs", "is_dir", "EvidenceSet runs"),
        ("runs", "iterdir", "EvidenceSet runs"),
        ("runs/seed-2", "is_symlink", "EvidenceSet seed-2 Run"),
    ],
)
def test_evidence_public_loader_maps_outer_path_io_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative, check, label
) -> None:
    store, plan, _ = _published_evidence(tmp_path, monkeypatch)
    root = store.root / "evidence" / "baseline"
    target = root / relative
    original = getattr(Path, check)
    fault = PermissionError(errno.EACCES, "synthetic path inspection failure")
    observed = []
    manifest = (root / "manifest.json").read_bytes()

    def fail_check(path):
        if path == target:
            observed.append(path)
            raise fault
        return original(path)

    monkeypatch.setattr(Path, check, fail_check)
    with pytest.raises(ArtifactIntegrityError, match=label) as caught:
        load_evidence_set(root, expected_plan=plan)
    assert caught.value.__cause__ is fault
    assert observed == [target]
    assert (root / "manifest.json").read_bytes() == manifest


def test_evidence_public_loader_retains_manifest_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, plan, published = _published_evidence(tmp_path, monkeypatch)
    root = store.root / "evidence" / "baseline"
    assert load_evidence_set(root, expected_plan=plan).evidence == published
    manifest = root / "manifest.json"
    outside = tmp_path / "outside.json"
    original = manifest.read_bytes()
    manifest.rename(outside)
    try:
        manifest.symlink_to(outside)
    except OSError:
        pytest.skip("requires filesystem symlink creation")
    with pytest.raises(ArtifactIntegrityError, match="manifest must not be a symlink"):
        load_evidence_set(root, expected_plan=plan)
    assert outside.read_bytes() == original
