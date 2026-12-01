from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_failure import _defined_experiment
from trade_rl.evaluation.experiments import (
    InvalidExperimentStateError,
    inspect_study,
    record_experiment_failure,
)
from trade_rl.evaluation.experiments.inspection import _experiment_dir


class _RedirectedSequence(int):
    def __format__(self, spec: str) -> str:
        return "0002"


class _EqualityTrap(int):
    def __eq__(self, other: object) -> bool:
        raise AssertionError("foreign equality hook")


@pytest.mark.parametrize(
    "kind", ["bool", "float", "redirect", "equality", "zero", "large", "text"]
)
def test_failure_rejects_noncanonical_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root, _, _, _ = _defined_experiment(tmp_path, monkeypatch)
    before = inspect_study(root)
    invalid = {
        "bool": True,
        "float": 1.0,
        "redirect": _RedirectedSequence(1),
        "equality": _EqualityTrap(1),
        "zero": 0,
        "large": 10_000,
        "text": "1",
    }[kind]
    with pytest.raises(
        InvalidExperimentStateError, match="sequence must be in 1..9999"
    ):
        record_experiment_failure(
            root,
            invalid,  # type: ignore[arg-type]
            reason="synthetic failure",
            recorded_by="test",
            recorded_at=datetime(2026, 12, 2, tzinfo=UTC),
        )
    assert inspect_study(root) == before
    assert not (root / "experiments" / "0001" / "failure.json").exists()
    assert not (root / "experiments" / "0002").exists()


@pytest.mark.parametrize("sequence", [1, 9999])
def test_experiment_directory_native_boundaries(sequence: int) -> None:
    assert _experiment_dir(sequence) == Path("experiments") / f"{sequence:04d}"


def test_experiment_directory_rejects_redirect() -> None:
    with pytest.raises(
        InvalidExperimentStateError, match="sequence must be in 1..9999"
    ):
        _experiment_dir(_RedirectedSequence(1))
