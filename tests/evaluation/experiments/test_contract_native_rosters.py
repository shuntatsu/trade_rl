"""Synthetic counterexamples for immutable public contract rosters."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.contracts import (
    ControlledFactor,
    StudyFreeze,
    StudyOutcome,
)
from trade_rl.evaluation.experiments.contracts._common import contract_sha256_tuple
from trade_rl.evaluation.experiments.errors import ContractViolationError


class _ShortIteration(tuple):
    def __iter__(self):
        return iter(tuple.__getitem__(self, slice(0, 1)))


class _EmptyIteration(tuple):
    def __iter__(self):
        return iter(())


class _IterationTrap(tuple):
    def __iter__(self):
        raise AssertionError("iteration before native tuple validation")


class _TruthLengthTrap(tuple):
    def __bool__(self):
        raise AssertionError("truth evaluation before native tuple validation")

    def __len__(self):
        raise AssertionError("length evaluation before native tuple validation")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("symbols", _EmptyIteration(("BTCUSDT",))),
        ("symbols", _IterationTrap(("BTCUSDT",))),
        ("symbols", _TruthLengthTrap(("BTCUSDT",))),
        ("ppo_seeds", _ShortIteration((2, 5))),
        ("ppo_seeds", _IterationTrap((2, 5))),
        ("ppo_seeds", _TruthLengthTrap((2, 5))),
        ("allowed_factors", _EmptyIteration((ControlledFactor.FEATURE_SET,))),
        ("allowed_factors", _IterationTrap((ControlledFactor.FEATURE_SET,))),
        ("allowed_factors", _TruthLengthTrap((ControlledFactor.FEATURE_SET,))),
    ],
)
def test_study_roster_subclasses(field: str, value: object) -> None:
    with pytest.raises(ContractViolationError, match=field):
        study_plan(**{field: value})


@pytest.mark.parametrize(
    "roster_type", [_IterationTrap, _EmptyIteration, _ShortIteration, _TruthLengthTrap]
)
def test_run_roster_subclass(roster_type: type) -> None:
    with pytest.raises(ContractViolationError, match="feature_names"):
        replace(resolved_config(), feature_names=roster_type(("signal", "volatility")))


def _freeze(decisions: tuple[str, ...]) -> StudyFreeze:
    return StudyFreeze(
        study_digest="a" * 64,
        experiment_decision_digests=decisions,
        outcome=StudyOutcome.NO_WINNER,
        selected_evidence_digest=None,
        selected_strategy=None,
        rationale="Synthetic metadata",
        frozen_by="test",
        frozen_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    "decisions", [_EmptyIteration(("b" * 64,)), _IterationTrap(("b" * 64,))]
)
def test_freeze_roster_subclasses(decisions: tuple[str, ...]) -> None:
    with pytest.raises(ContractViolationError, match="experiment_decision_digests"):
        _freeze(decisions)


@pytest.mark.parametrize(
    "roster_type", [_IterationTrap, _EmptyIteration, _ShortIteration, _TruthLengthTrap]
)
def test_nonempty_digest_roster_rejects_subclass(roster_type: type) -> None:
    with pytest.raises(ContractViolationError, match="decisions"):
        contract_sha256_tuple(
            roster_type(("b" * 64,)), field="decisions", allow_empty=False
        )


def test_native_rosters_unchanged() -> None:
    plan = study_plan()
    assert plan.symbols == ("BTCUSDT", "ETHUSDT")
    assert plan.ppo_seeds == (2, 5)
    assert plan.allowed_factors == (ControlledFactor.FEATURE_SET,)
    assert _freeze(()).experiment_decision_digests == ()
    assert _freeze(("b" * 64,)).experiment_decision_digests == ("b" * 64,)

    assert resolved_config().feature_names == ("signal", "volatility")
    for roster in (
        plan.symbols,
        plan.ppo_seeds,
        plan.allowed_factors,
        resolved_config().feature_names,
        _freeze(()).experiment_decision_digests,
    ):
        assert type(roster) is tuple
    assert contract_sha256_tuple(("b" * 64,), field="decisions", allow_empty=False) == (
        "b" * 64,
    )
    with pytest.raises(ContractViolationError, match="decisions"):
        contract_sha256_tuple((), field="decisions", allow_empty=False)
