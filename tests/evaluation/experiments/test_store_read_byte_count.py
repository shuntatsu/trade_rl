"""Study JSON snapshot integrity under descriptor read length faults."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pytest

from trade_rl.evaluation.experiments import store as store_module
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.store import StudyStore


@pytest.mark.parametrize("fault", ["short", "long", "complete"])
def test_study_json_read_checks_descriptor_byte_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    store = StudyStore(tmp_path / "study")
    target = store.publish_json_once("plan.json", {"value": 1})
    # Both truncated and extended snapshots remain parseable JSON.
    original = b'{"value": 1}   '
    target.write_bytes(original)
    real_open = store_module.open_regular_binary
    observed: list[int] = []

    class FaultRead:
        def __init__(self, handle: BinaryIO) -> None:
            self.handle = handle

        def fileno(self) -> int:
            return self.handle.fileno()

        def read(self) -> bytes:
            data = self.handle.read()
            assert data == original
            if fault == "short":
                data = data[:-1]
            elif fault == "long":
                data += b" "
            observed.append(len(data))
            return data

    @contextmanager
    def faulty_open(path: Path, *, field: str) -> Iterator[FaultRead]:
        with real_open(path, field=field) as handle:
            yield FaultRead(handle)

    monkeypatch.setattr(store_module, "open_regular_binary", faulty_open)
    if fault == "complete":
        assert store.read_json("plan.json") == {"value": 1}
    else:
        with pytest.raises(ArtifactIntegrityError, match="changed during read"):
            store.read_json("plan.json")
    assert observed == [len(original) + {"short": -1, "long": 1, "complete": 0}[fault]]
    assert target.read_bytes() == original
