from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from tests.evaluation.experiments.test_failure import _defined_experiment
from trade_rl.evaluation.experiments import (
    ExperimentDecisionKind,
    InvalidExperimentStateError,
    compare_experiment,
    decide_experiment,
    inspect_study,
    record_experiment_failure,
    run_experiment,
    verify_experiment,
)
from trade_rl.evaluation.experiments.inspection import (
    _experiment_dir,
    _experiment_state,
    _reconstruct,
)
from trade_rl.evaluation.experiments.store import StudyStore


class _RedirectedSequence(int):
    def __format__(self, spec: str) -> str:
        return "0002"


class _EqualityTrap(int):
    def __eq__(self, other: object) -> bool:
        raise AssertionError("foreign equality hook")


_INVALID_KINDS = [
    "bool",
    "float",
    "redirect",
    "equality",
    "negative",
    "zero",
    "large",
    "text",
]


def _invalid_sequence(kind: str) -> object:
    return {
        "bool": True,
        "float": 1.0,
        "redirect": _RedirectedSequence(1),
        "equality": _EqualityTrap(1),
        "negative": -1,
        "zero": 0,
        "large": 10_000,
        "text": "1",
    }[kind]


@pytest.mark.parametrize("kind", _INVALID_KINDS)
def test_failure_rejects_noncanonical_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root, _, _, _ = _defined_experiment(tmp_path, monkeypatch)
    before = inspect_study(root)
    invalid = _invalid_sequence(kind)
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


@pytest.mark.parametrize("kind", _INVALID_KINDS)
def test_experiment_directory_rejects_noncanonical_sequence(kind: str) -> None:
    with pytest.raises(
        InvalidExperimentStateError, match="sequence must be in 1..9999"
    ):
        _experiment_dir(_invalid_sequence(kind))  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", _INVALID_KINDS)
def test_lookup_rejects_noncanonical_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root, _, _, definition = _defined_experiment(tmp_path, monkeypatch)
    state = _reconstruct(StudyStore(root))
    assert _experiment_state(state, 1).definition == definition
    for roster in (state, replace(state, experiments=())):
        with pytest.raises(
            InvalidExperimentStateError, match="sequence must be in 1..9999"
        ):
            _experiment_state(roster, _invalid_sequence(kind))  # type: ignore[arg-type]
    with pytest.raises(InvalidExperimentStateError, match="definition does not exist"):
        _experiment_state(state, 9999)


@pytest.mark.parametrize("kind", ["bool", "redirect", "negative"])
def test_other_public_workflows_reject_noncanonical_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root, dataset_root, _, _ = _defined_experiment(tmp_path, monkeypatch)
    before = inspect_study(root)
    invalid = cast(int, _invalid_sequence(kind))
    commands = (
        lambda: run_experiment(root, invalid, dataset_root=dataset_root),
        lambda: verify_experiment(root, invalid),
        lambda: compare_experiment(root, invalid),
        lambda: decide_experiment(
            root,
            invalid,
            decision=ExperimentDecisionKind.KEEP_BASELINE,
            rationale="synthetic",
            decided_by="test",
            decided_at=datetime(2026, 12, 2, tzinfo=UTC),
        ),
    )
    for command in commands:
        with pytest.raises(
            InvalidExperimentStateError, match="sequence must be in 1..9999"
        ):
            command()
        assert inspect_study(root) == before
        assert not (root / "experiments" / "0002").exists()
