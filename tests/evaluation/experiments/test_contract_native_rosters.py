"""Synthetic counterexamples for immutable public contract rosters."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.codec import _resolved_from_payload
from trade_rl.evaluation.experiments.contracts import (
    ControlledFactor,
    StudyFreeze,
    StudyOutcome,
)
from trade_rl.evaluation.experiments.contracts._common import contract_sha256_tuple
from trade_rl.evaluation.experiments.errors import ContractViolationError
from trade_rl.strategies.rl.intent import (
    PPO_GLOBAL_FEATURE_NAMES,
    PPO_OBSERVATION_SCHEMA,
)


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


class _FalseTruth(tuple):
    def __bool__(self):
        return False


@pytest.mark.parametrize(
    ("index_field", "name_field", "name"),
    [
        ("feature_indices", "feature_names", "signal"),
        ("fit_symbol_indices", "fit_symbol_names", "BTCUSDT"),
    ],
)
@pytest.mark.parametrize(
    "roster",
    [
        _ShortIteration((0, 999)),
        _EmptyIteration((0, 999)),
        _IterationTrap((0, 999)),
        _TruthLengthTrap((0, 999)),
    ],
)
def test_run_index_rosters_reject_non_native_before_hooks(
    index_field, name_field, name, roster
):
    # The short iterator would otherwise discard a declared index and make
    # the observed roster agree with a one-name input.
    with pytest.raises(ContractViolationError, match=index_field):
        replace(resolved_config(), **{index_field: roster, name_field: (name,)})


@pytest.mark.parametrize("version", range(1, 8))
@pytest.mark.parametrize(
    "roster",
    [
        [],
        _FalseTruth(("forbidden",)),
        _EmptyIteration(("forbidden",)),
        _IterationTrap(()),
        _TruthLengthTrap(()),
        _ShortIteration(()),
    ],
)
def test_run_global_feature_roster_requires_native_tuple(version, roster):
    config = resolved_config()
    fields = {"schema_version": f"resolved_run_config_v{version}"}
    if version >= 2:
        fields["ppo_observation_schema"] = PPO_OBSERVATION_SCHEMA
    with pytest.raises(ContractViolationError, match="ppo_global_feature_names"):
        replace(config, ppo_global_feature_names=roster, **fields)


@pytest.mark.parametrize("version", range(1, 8))
def test_native_run_rosters_preserve_payload_and_digest(version):
    fields = {"schema_version": f"resolved_run_config_v{version}"}
    if version >= 2:
        fields["ppo_observation_schema"] = PPO_OBSERVATION_SCHEMA
    config = replace(
        resolved_config(), ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES, **fields
    )
    assert config.feature_indices == (0, 1)
    assert config.fit_symbol_indices == (0, 1)
    assert config.ppo_global_feature_names == ()
    payload = config.to_payload()
    assert payload["feature_indices"] == [0, 1]
    assert payload["fit_symbol_indices"] == [0, 1]
    assert ("ppo_global_feature_names" in payload) is (version >= 2)
    if version >= 2:
        assert payload["ppo_global_feature_names"] == []
    assert config.digest == content_digest(payload)
    restored = _resolved_from_payload(payload, field="resolved")
    assert restored == config
    assert restored.to_payload() == payload
    assert restored.digest == config.digest
