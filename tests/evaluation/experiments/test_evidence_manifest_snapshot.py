"""An EvidenceSet manifest must be one unchanged regular-file snapshot."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pytest

from tests.evaluation.experiments.test_evidence_identity import _published_evidence
from trade_rl.artifacts import verified_file
from trade_rl.evaluation.experiments import evidence as evidence_module
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.evidence import load_evidence_set


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "long",
        "stable",
        "append-before",
        "append-after",
        pytest.param(
            "replace-after",
            marks=pytest.mark.skipif(
                os.name != "posix", reason="POSIX rename while open"
            ),
        ),
        pytest.param(
            "unlink-after",
            marks=pytest.mark.skipif(
                os.name != "posix", reason="POSIX unlink while open"
            ),
        ),
    ],
)
def test_public_loader_checks_manifest_descriptor_and_byte_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    store, plan, published = _published_evidence(tmp_path, monkeypatch)
    root = store.root / "evidence" / "baseline"
    manifest = root / "manifest.json"
    original = manifest.read_bytes() + b"  "
    manifest.write_bytes(original)
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(original + b" ")
    observed: list[tuple[int, int]] = []
    initial = manifest.stat()
    real_fdopen = verified_file.os.fdopen

    class FaultRead:
        def __init__(self, handle: BinaryIO) -> None:
            self.handle = handle

        def fileno(self) -> int:
            return self.handle.fileno()

        def read(self, size: int = -1) -> bytes:
            if fault == "append-before":
                with manifest.open("ab") as writer:
                    writer.write(b" " * (128 * 1024))
            raw = self.handle.read(size)
            if fault == "short":
                raw = raw[:-1]
            elif fault == "long":
                raw += b" "
            elif fault == "append-after":
                with manifest.open("ab") as writer:
                    writer.write(b" ")
            elif fault == "replace-after":
                replacement.replace(manifest)
            elif fault == "unlink-after":
                manifest.unlink()
            observed.append((size, len(raw)))
            return raw

    @contextmanager
    def fault_fdopen(fd: int, *args: object, **kwargs: object) -> Iterator[object]:
        with real_fdopen(fd, *args, **kwargs) as handle:
            status = os.fstat(fd)
            if (status.st_dev, status.st_ino) == (initial.st_dev, initial.st_ino):
                yield FaultRead(handle)
            else:
                yield handle

    decoded: list[str] = []
    original_decode = evidence_module.strict_json_loads

    def record_decode(text: str) -> object:
        decoded.append(text)
        return original_decode(text)

    monkeypatch.setattr(verified_file.os, "fdopen", fault_fdopen)
    monkeypatch.setattr(evidence_module, "strict_json_loads", record_decode)
    if fault == "stable":
        assert load_evidence_set(root, expected_plan=plan).evidence == published
    else:
        with pytest.raises(
            ArtifactIntegrityError, match="EvidenceSet manifest changed during read"
        ):
            load_evidence_set(root, expected_plan=plan)

    expected_bytes = (
        len(original)
        + {
            "short": -1,
            "long": 1,
            "append-before": 1,
            "stable": 0,
            "append-after": 0,
            "replace-after": 0,
            "unlink-after": 0,
        }[fault]
    )
    assert observed == [(len(original) + 1, expected_bytes)]
    assert decoded == ([original.decode("utf-8")] if fault == "stable" else [])
    if fault == "unlink-after":
        assert not manifest.exists()
    elif fault == "append-before":
        assert manifest.read_bytes() == original + b" " * (128 * 1024)
    elif fault in {"append-after", "replace-after"}:
        assert manifest.read_bytes() == original + b" "
    else:
        assert manifest.read_bytes() == original
