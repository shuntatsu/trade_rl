"""Study JSON snapshot integrity under descriptor read length faults."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pytest

from trade_rl.artifacts import verified_file
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.store import StudyStore


@pytest.mark.parametrize("fault", ["short", "long", "malformed_short", "complete"])
def test_study_json_read_checks_descriptor_byte_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    store = StudyStore(tmp_path / "study")
    target = store.publish_json_once("plan.json", {"value": 1})
    # Whitespace-only changes stay parseable; a missing brace must be
    # diagnosed as a size fault rather than a JSON syntax error.
    original = b'{"value": 1}   '
    if fault == "malformed_short":
        original = original.rstrip()
    target.write_bytes(original)
    real_open = verified_file.open_regular_binary
    observed: list[int] = []

    class FaultRead:
        def __init__(self, handle: BinaryIO) -> None:
            self.handle = handle

        def fileno(self) -> int:
            return self.handle.fileno()

        def read(self, size: int = -1) -> bytes:
            data = self.handle.read(size)
            assert data == original
            if fault in ("short", "malformed_short"):
                data = data[:-1]
            elif fault == "long":
                data += b" "
            observed.append(len(data))
            return data

    @contextmanager
    def faulty_open(
        path: Path, *, field: str, buffering: int = -1
    ) -> Iterator[FaultRead]:
        with real_open(path, field=field, buffering=buffering) as handle:
            yield FaultRead(handle)

    monkeypatch.setattr(verified_file, "open_regular_binary", faulty_open)
    if fault == "complete":
        assert store.read_json("plan.json") == {"value": 1}
    else:
        with pytest.raises(ArtifactIntegrityError, match="changed during read"):
            store.read_json("plan.json")
    assert observed == [
        len(original)
        + {"short": -1, "long": 1, "malformed_short": -1, "complete": 0}[fault]
    ]
    assert target.read_bytes() == original


def test_study_json_concurrent_growth_bounds_descriptor_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StudyStore(tmp_path / "study")
    target = store.publish_json_once("plan.json", {"value": 1})
    original = target.read_bytes()
    appended = b" " * 131072
    real_open = verified_file.open_regular_binary
    observed: list[tuple[int, int]] = []

    class GrowingRead:
        def __init__(self, handle: BinaryIO) -> None:
            self.handle = handle

        def fileno(self) -> int:
            return self.handle.fileno()

        def read(self, size: int = -1) -> bytes:
            # Actual regular-file growth after the reader's pre-read fstat.
            with target.open("ab") as writer:
                writer.write(appended)
            data = self.handle.read(size)
            observed.append((size, len(data)))
            return data

    @contextmanager
    def growing_open(
        path: Path, *, field: str, buffering: int = -1
    ) -> Iterator[GrowingRead]:
        with real_open(path, field=field, buffering=buffering) as handle:
            yield GrowingRead(handle)

    monkeypatch.setattr(verified_file, "open_regular_binary", growing_open)
    with pytest.raises(ArtifactIntegrityError, match="changed during read"):
        store.read_json("plan.json")
    assert observed == [(len(original) + 1, len(original) + 1)]
    assert target.read_bytes() == original + appended
