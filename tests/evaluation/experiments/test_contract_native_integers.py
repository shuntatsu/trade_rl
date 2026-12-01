"""Synthetic integer identity checks for public experiment contracts."""

import hashlib
import json
from dataclasses import replace

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.contracts import (
    ControlledFactor,
    ExperimentDefinition,
)
from trade_rl.evaluation.experiments.errors import ContractViolationError


class _FalseComparison(int):
    def __lt__(self, other: object) -> bool:
        return False

    def __le__(self, other: object) -> bool:
        return False

    def __gt__(self, other: object) -> bool:
        return False

    def __ge__(self, other: object) -> bool:
        return False


class _ComparisonTrap(int):
    def __lt__(self, other: object) -> bool:
        raise AssertionError("comparison before type validation")

    def __le__(self, other: object) -> bool:
        raise AssertionError("comparison before type validation")

    def __gt__(self, other: object) -> bool:
        raise AssertionError("comparison before type validation")

    def __ge__(self, other: object) -> bool:
        raise AssertionError("comparison before type validation")


def _definition(sequence: int) -> ExperimentDefinition:
    return ExperimentDefinition(
        study_digest="a" * 64,
        sequence=sequence,
        hypothesis="Synthetic metadata only",
        baseline_evidence_digest="b" * 64,
        factor=ControlledFactor.FEATURE_SET,
        candidate_requested_config_digest="c" * 64,
        candidate_config=resolved_config(),
    )


@pytest.mark.parametrize(
    "value", [_FalseComparison(10_000), _FalseComparison(0), _ComparisonTrap(1), True]
)
def test_definition_sequence(value: int) -> None:
    with pytest.raises(ContractViolationError, match="sequence"):
        _definition(value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_experiments", _FalseComparison(10_000)),
        ("max_experiments", _ComparisonTrap(4)),
        ("n_bootstrap", _FalseComparison(0)),
        ("bootstrap_seed", _FalseComparison(-1)),
        ("bootstrap_seed", _ComparisonTrap(7)),
        ("ppo_seeds", (_ComparisonTrap(2), 5)),
    ],
)
def test_study_integer_fields(field: str, value: object) -> None:
    with pytest.raises(ContractViolationError, match=field):
        study_plan(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ppo_total_timesteps", _FalseComparison(0)),
        ("ppo_seed", _FalseComparison(-1)),
        ("signal_index", _ComparisonTrap(0)),
        ("feature_indices", (_ComparisonTrap(0), 1)),
        ("fit_symbol_indices", (_ComparisonTrap(0), 1)),
    ],
)
def test_run_integer_fields(field: str, value: object) -> None:
    with pytest.raises(ContractViolationError, match=field):
        replace(resolved_config(), **{field: value})


@pytest.mark.parametrize("sequence", [1, 9999])
def test_native_identity(sequence: int) -> None:
    for artifact in (
        _definition(sequence),
        study_plan(max_experiments=9999, bootstrap_seed=0),
        resolved_config(ppo_seed=0),
    ):
        payload = artifact.to_payload()
        raw = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        assert artifact.digest == hashlib.sha256(raw).hexdigest()
        assert json.loads(raw) == payload
