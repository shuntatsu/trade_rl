from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime

import pytest

from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.codec import _resolved_from_payload
from trade_rl.evaluation.experiments.contracts.decision import (
    ExperimentDecision,
    ExperimentDecisionKind,
)
from trade_rl.evaluation.experiments.contracts.experiment import (
    ControlledFactor,
    ExperimentDefinition,
    ExperimentFailure,
)
from trade_rl.evaluation.experiments.contracts.run import ResolvedRunConfig
from trade_rl.evaluation.experiments.contracts.study import (
    CANDIDATE_STRATEGY_NAMES,
    CONTROL_STRATEGY_NAMES,
    PPO_HOLDING_DURATION_SELECTION_RULE,
    StudyFreeze,
    StudyOutcome,
    StudyPlan,
    StudyProtocol,
)
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)
from trade_rl.risk import PreTradeRiskConfig
from trade_rl.strategies.rl.ppo import (
    PPO_GLOBAL_FEATURE_NAMES,
    PPO_OBSERVATION_SCHEMA,
    PPO_OBSERVATION_SCHEMA_V3,
)


def resolved_config(*, ppo_seed: int = 2) -> ResolvedRunConfig:
    return ResolvedRunConfig(
        signal_name="signal",
        signal_index=0,
        feature_names=("signal", "volatility"),
        feature_indices=(0, 1),
        fit_symbol_names=("BTCUSDT", "ETHUSDT"),
        fit_symbol_indices=(0, 1),
        fit_cutoff="2026-01-01T00:00:00.000000000",
        rule_entry_threshold=0.1,
        rule_exit_threshold=0.02,
        forecast_entry_threshold=0.01,
        forecast_exit_threshold=0.002,
        ppo_total_timesteps=256,
        ppo_seed=ppo_seed,
        evaluation_start="2026-02-01T00:00:00.000000000",
        evaluation_stop_exclusive="2026-03-01T00:00:00.000000000",
        gross_budget=0.5,
        initial_capital=100_000.0,
        execution_overlay="zero_overlay_dataset_fields_authoritative",
    )


def study_plan(**overrides: object) -> StudyPlan:
    values: dict[str, object] = {
        "research_question": "Does one controlled feature family improve robustness?",
        "dataset_id": "a" * 64,
        "dataset_artifact_schema": "market_dataset_artifact_v3",
        "dataset_artifact_digest": "b" * 64,
        "symbols": ("BTCUSDT", "ETHUSDT"),
        "baseline_config": resolved_config(),
        "ppo_seeds": (2, 5),
        "allowed_factors": (ControlledFactor.FEATURE_SET,),
        "max_experiments": 4,
        "n_bootstrap": 1_000,
        "bootstrap_seed": 7,
        "implementation_digest": "c" * 64,
        "runtime_environment_digest": "d" * 64,
    }
    values.update(overrides)
    return StudyPlan(**values)  # type: ignore[arg-type]


def test_resolved_run_config_is_frozen_and_digest_stable() -> None:
    config = resolved_config()
    assert config.digest == content_digest(config.to_payload())
    assert config.to_payload()["feature_names"] == ["signal", "volatility"]
    with pytest.raises(FrozenInstanceError):
        config.ppo_seed = 99  # type: ignore[misc]


def test_resolved_run_config_accepts_full_gross_budget_boundary() -> None:
    config = replace(resolved_config(), gross_budget=1.0)

    assert config.gross_budget == 1.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        pytest.param(
            "gross_budget",
            0.0,
            "gross_budget must be within \\(0, 1\\]",
            id="zero-gross-budget",
        ),
        pytest.param(
            "gross_budget",
            -0.1,
            "gross_budget must be within \\(0, 1\\]",
            id="negative-gross-budget",
        ),
        pytest.param(
            "gross_budget",
            1.0000000000000002,
            "gross_budget must be within \\(0, 1\\]",
            id="gross-budget-above-one",
        ),
        pytest.param(
            "initial_capital",
            0.0,
            "initial_capital must be finite and positive",
            id="zero-initial-capital",
        ),
        pytest.param(
            "initial_capital",
            -1.0,
            "initial_capital must be finite and positive",
            id="negative-initial-capital",
        ),
    ),
)
def test_resolved_run_config_rejects_unexecutable_budget_contract(
    field: str,
    value: float,
    message: str,
) -> None:
    with pytest.raises(ContractViolationError, match=message):
        replace(resolved_config(), **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    (
        pytest.param("gross_budget", 0.0, id="zero-gross-budget"),
        pytest.param("gross_budget", -0.1, id="negative-gross-budget"),
        pytest.param(
            "gross_budget",
            1.0000000000000002,
            id="gross-budget-above-one",
        ),
        pytest.param("initial_capital", 0.0, id="zero-initial-capital"),
        pytest.param("initial_capital", -1.0, id="negative-initial-capital"),
    ),
)
def test_resolved_run_payload_reader_rejects_unexecutable_budget_contract(
    field: str,
    value: float,
) -> None:
    payload = resolved_config().to_payload()
    payload[field] = value

    with pytest.raises(
        ArtifactIntegrityError,
        match="violates resolved-run contract",
    ):
        _resolved_from_payload(payload, field="candidate_config")


def test_study_plan_rejects_nondefault_supervised_forecast_horizon() -> None:
    baseline = replace(
        resolved_config(),
        schema_version="resolved_run_config_v6",
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
        supervised_forecast_horizon_hours=72,
    )

    with pytest.raises(
        ContractViolationError, match="24-hour supervised forecast horizon"
    ):
        study_plan(baseline_config=baseline)


def test_experiment_definition_rejects_nondefault_supervised_forecast_horizon() -> None:
    candidate = replace(
        resolved_config(),
        schema_version="resolved_run_config_v6",
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
        supervised_forecast_horizon_hours=72,
    )

    with pytest.raises(
        ContractViolationError, match="24-hour supervised forecast horizon"
    ):
        ExperimentDefinition(
            study_digest="a" * 64,
            sequence=1,
            hypothesis="Compare only a previously approved fixed horizon.",
            baseline_evidence_digest="b" * 64,
            factor=ControlledFactor.FEATURE_SET,
            candidate_requested_config_digest="c" * 64,
            candidate_config=candidate,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("research_question", "", "research_question"),
        ("ppo_seeds", (2,), "ppo_seeds"),
        ("ppo_seeds", (2, 2), "ppo_seeds"),
        ("ppo_seeds", (-1, 2), "ppo_seeds"),
        ("max_experiments", 0, "max_experiments"),
        ("max_experiments", 10_001, "max_experiments"),
        ("n_bootstrap", 0, "n_bootstrap"),
        ("bootstrap_seed", -1, "bootstrap_seed"),
        ("symbols", (), "symbols"),
        ("symbols", ("BTCUSDT", "BTCUSDT"), "symbols"),
        ("allowed_factors", (), "allowed_factors"),
        (
            "allowed_factors",
            (ControlledFactor.FEATURE_SET, ControlledFactor.FEATURE_SET),
            "allowed_factors",
        ),
    ],
)
def test_study_plan_rejects_invalid_contract(
    field: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(ContractViolationError, match=message):
        study_plan(**{field: value})


def test_study_plan_requires_baseline_seed_to_equal_first_registered_seed() -> None:
    with pytest.raises(ContractViolationError, match="baseline.*ppo_seed"):
        study_plan(baseline_config=resolved_config(ppo_seed=5), ppo_seeds=(2, 5))


def test_ppo_holding_study_plan_requires_the_exact_preregistered_risk_profile() -> None:
    baseline = replace(
        resolved_config(ppo_seed=0),
        schema_version="resolved_run_config_v5",
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA_V3,
        ppo_minimum_hold_bars=0,
        ppo_settle_terminal_position=True,
        pretrade_risk_config=PreTradeRiskConfig(
            max_gross=0.5,
            max_abs_weight=0.1,
            max_turnover=1.0,
            drawdown_start=0.1,
            drawdown_stop=0.2,
        ),
    )

    with pytest.raises(
        ContractViolationError,
        match="violates the PPO holding-duration protocol",
    ):
        study_plan(
            research_question=(
                "Compare PPO hold durations.\n\n" + PPO_HOLDING_DURATION_SELECTION_RULE
            ),
            baseline_config=baseline,
            ppo_seeds=(0, 1, 2, 3, 4),
            allowed_factors=(ControlledFactor.PPO_MINIMUM_HOLD,),
            max_experiments=4,
            protocol=StudyProtocol.PPO_HOLDING_DURATION,
            schema_version="controlled_study_plan_v4",
        )


def test_study_plan_binds_fixed_candidate_and_control_rosters() -> None:
    plan = study_plan()
    assert plan.candidate_strategy_names == (
        "trend",
        "mean_reversion",
        "ridge24",
        "lightgbm24",
        "ppo",
    )
    assert plan.control_strategy_names == (
        "cash",
        "constant_long",
        "constant_short",
    )
    assert plan.candidate_strategy_names == CANDIDATE_STRATEGY_NAMES
    assert plan.control_strategy_names == CONTROL_STRATEGY_NAMES
    assert not set(plan.candidate_strategy_names) & set(plan.control_strategy_names)
    assert plan.digest == content_digest(plan.to_payload())


def test_study_plan_v2_binds_preregistered_final_window() -> None:
    plan = study_plan(
        final_evaluation_start="2026-03-01T00:00:00.000000000",
        final_evaluation_stop_exclusive="2026-04-01T00:00:00.000000000",
        schema_version="controlled_study_plan_v2",
    )

    assert plan.final_evaluation_start == "2026-03-01T00:00:00.000000000"
    assert plan.final_evaluation_stop_exclusive == "2026-04-01T00:00:00.000000000"
    payload = plan.to_payload()
    assert payload["schema_version"] == "controlled_study_plan_v2"
    assert payload["final_evaluation_start"] == plan.final_evaluation_start
    assert payload["final_evaluation_stop_exclusive"] == (
        plan.final_evaluation_stop_exclusive
    )
    assert plan.digest == content_digest(payload)


def test_study_plan_preserves_legacy_positional_schema_version() -> None:
    expected = study_plan(
        final_evaluation_start="2026-03-01T00:00:00.000000000",
        final_evaluation_stop_exclusive="2026-04-01T00:00:00.000000000",
        schema_version="controlled_study_plan_v2",
    )

    plan = StudyPlan(
        expected.research_question,
        expected.dataset_id,
        expected.dataset_artifact_schema,
        expected.dataset_artifact_digest,
        expected.symbols,
        expected.baseline_config,
        expected.ppo_seeds,
        expected.allowed_factors,
        expected.max_experiments,
        expected.n_bootstrap,
        expected.bootstrap_seed,
        expected.implementation_digest,
        expected.runtime_environment_digest,
        expected.final_evaluation_start,
        expected.final_evaluation_stop_exclusive,
        expected.research_context,
        expected.schema_version,
    )

    assert plan.schema_version == "controlled_study_plan_v2"
    assert plan.protocol is None


def test_study_plan_v1_forbids_final_window_fields() -> None:
    with pytest.raises(ContractViolationError, match="v1.*final|final.*v1"):
        study_plan(
            final_evaluation_start="2026-03-01T00:00:00.000000000",
            final_evaluation_stop_exclusive="2026-04-01T00:00:00.000000000",
        )


@pytest.mark.parametrize(
    ("start", "stop", "match"),
    (
        (None, "2026-04-01T00:00:00.000000000", "requires.*final|final.*requires"),
        ("2026-03-01T00:00:00.000000000", None, "requires.*final|final.*requires"),
        (
            "2026-02-28T23:00:00.000000000",
            "2026-04-01T00:00:00.000000000",
            "development|evaluation",
        ),
        (
            "2026-03-01T00:00:00.000000000",
            "2026-03-01T00:00:00.000000000",
            "strictly later|stop",
        ),
        (
            "2026-03-01T00:00:00",
            "2026-04-01T00:00:00.000000000",
            "canonical|nanosecond",
        ),
    ),
)
def test_study_plan_v2_rejects_invalid_final_window(
    start: str | None,
    stop: str | None,
    match: str,
) -> None:
    with pytest.raises(ContractViolationError, match=match):
        study_plan(
            final_evaluation_start=start,
            final_evaluation_stop_exclusive=stop,
            schema_version="controlled_study_plan_v2",
        )


def test_experiment_definition_is_digest_bound_and_sequence_positive() -> None:
    definition = ExperimentDefinition(
        study_digest="a" * 64,
        sequence=1,
        hypothesis="Adding volatility features improves development robustness.",
        baseline_evidence_digest="b" * 64,
        factor=ControlledFactor.FEATURE_SET,
        candidate_requested_config_digest="c" * 64,
        candidate_config=resolved_config(),
    )
    assert definition.digest == content_digest(definition.to_payload())
    with pytest.raises(ContractViolationError, match="sequence"):
        ExperimentDefinition(
            study_digest="a" * 64,
            sequence=0,
            hypothesis="hypothesis",
            baseline_evidence_digest="b" * 64,
            factor=ControlledFactor.FEATURE_SET,
            candidate_requested_config_digest="c" * 64,
            candidate_config=resolved_config(),
        )


def test_experiment_definition_rejects_empty_hypothesis() -> None:
    with pytest.raises(ContractViolationError, match="hypothesis"):
        ExperimentDefinition(
            study_digest="a" * 64,
            sequence=1,
            hypothesis="",
            baseline_evidence_digest="b" * 64,
            factor=ControlledFactor.FEATURE_SET,
            candidate_requested_config_digest="c" * 64,
            candidate_config=resolved_config(),
        )


def test_decision_is_immutable_and_requires_aware_time_and_non_empty_audit_fields() -> (
    None
):
    decision = ExperimentDecision(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        verification_digest="c" * 64,
        comparison_digest="d" * 64,
        decision=ExperimentDecisionKind.ACCEPT_CANDIDATE,
        rationale="Candidate improves the registered evidence without hidden drift.",
        decided_by="researcher",
        decided_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    assert decision.digest == content_digest(decision.to_payload())

    with pytest.raises(ContractViolationError, match="timezone-aware"):
        ExperimentDecision(
            study_digest="a" * 64,
            experiment_digest="b" * 64,
            verification_digest="c" * 64,
            comparison_digest="d" * 64,
            decision=ExperimentDecisionKind.KEEP_BASELINE,
            rationale="Keep the baseline.",
            decided_by="researcher",
            decided_at=datetime(2026, 9, 9),
        )
    with pytest.raises(ContractViolationError, match="rationale"):
        ExperimentDecision(
            study_digest="a" * 64,
            experiment_digest="b" * 64,
            verification_digest="c" * 64,
            comparison_digest="d" * 64,
            decision=ExperimentDecisionKind.INCONCLUSIVE,
            rationale="",
            decided_by="researcher",
            decided_at=datetime(2026, 9, 9, tzinfo=UTC),
        )


def test_failed_attempt_is_terminal_audit_record_with_aware_time() -> None:
    failure = ExperimentFailure(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        reason="candidate execution failed before a complete EvidenceSet was published",
        recorded_by="agent",
        recorded_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    assert failure.digest == content_digest(failure.to_payload())
    with pytest.raises(ContractViolationError, match="timezone-aware"):
        ExperimentFailure(
            study_digest="a" * 64,
            experiment_digest="b" * 64,
            reason="failure",
            recorded_by="agent",
            recorded_at=datetime(2026, 9, 9),
        )


def test_study_freeze_winner_requires_candidate_selection() -> None:
    freeze = StudyFreeze(
        study_digest="a" * 64,
        experiment_decision_digests=("b" * 64,),
        outcome=StudyOutcome.WINNER,
        selected_evidence_digest="c" * 64,
        selected_strategy="ridge24",
        rationale="The accepted candidate is the supported development winner.",
        frozen_by="researcher",
        frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    assert freeze.digest == content_digest(freeze.to_payload())

    with pytest.raises(ContractViolationError, match="candidate strategy"):
        StudyFreeze(
            study_digest="a" * 64,
            experiment_decision_digests=("b" * 64,),
            outcome=StudyOutcome.WINNER,
            selected_evidence_digest="c" * 64,
            selected_strategy="cash",
            rationale="invalid control winner",
            frozen_by="researcher",
            frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
        )


def test_study_freeze_no_winner_forbids_selected_fields() -> None:
    freeze = StudyFreeze(
        study_digest="a" * 64,
        experiment_decision_digests=("b" * 64,),
        outcome=StudyOutcome.NO_WINNER,
        selected_evidence_digest=None,
        selected_strategy=None,
        rationale="No candidate is supported by development evidence.",
        frozen_by="researcher",
        frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    assert freeze.selected_strategy is None

    with pytest.raises(ContractViolationError, match="NO_WINNER"):
        StudyFreeze(
            study_digest="a" * 64,
            experiment_decision_digests=("b" * 64,),
            outcome=StudyOutcome.NO_WINNER,
            selected_evidence_digest="c" * 64,
            selected_strategy="ridge24",
            rationale="invalid no-winner payload",
            frozen_by="researcher",
            frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
        )


@pytest.mark.parametrize("field", ("gross_budget", "initial_capital"))
def test_resolved_run_huge_integer_fails_with_contract_error(field: str) -> None:
    """The typed contract owns invalid conversion, not native float overflow."""
    with pytest.raises(ContractViolationError, match=f"{field} must be finite"):
        replace(resolved_config(), **{field: 10**1000})


@pytest.mark.parametrize("field", ("gross_budget", "initial_capital"))
def test_resolved_reader_rejects_huge_integer_as_integrity_error(
    field: str,
) -> None:
    payload = resolved_config().to_payload()
    payload[field] = 10**1000
    with pytest.raises(
        ArtifactIntegrityError, match=rf"candidate_config\.{field} must be finite"
    ):
        _resolved_from_payload(payload, field="candidate_config")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ppo_minimum_hold_bars": 1}, "must not define duration semantics"),
        ({"ppo_minimum_hold_bars": -1}, "must not define duration semantics"),
        ({"ppo_minimum_hold_bars": True}, "must not define duration semantics"),
        ({"ppo_minimum_hold_bars": None}, "must not define duration semantics"),
        ({"pretrade_risk_config": {}}, "must not define pre-trade risk"),
        ({"pretrade_risk_config": False}, "must not define pre-trade risk"),
        ({"pretrade_risk_config": 0}, "must not define pre-trade risk"),
        ({"pretrade_risk_config": ""}, "must not define pre-trade risk"),
        ({"ppo_settle_terminal_position": True}, "must not define duration semantics"),
        ({"ppo_minimum_hold_bars": False}, "must not define duration semantics"),
        ({"ppo_minimum_hold_bars": 0.0}, "must not define duration semantics"),
        ({"ppo_settle_terminal_position": 0}, "must not define duration semantics"),
        ({"ppo_settle_terminal_position": ""}, "must not define duration semantics"),
        ({"ppo_settle_terminal_position": None}, "must not define duration semantics"),
        (
            {
                "pretrade_risk_config": PreTradeRiskConfig(
                    max_gross=0.5,
                    max_abs_weight=0.1,
                    max_turnover=1.0,
                    drawdown_start=0.1,
                    drawdown_stop=0.2,
                )
            },
            "must not define pre-trade risk",
        ),
    ],
)
def test_resolved_run_v1_refuses_unencoded_semantics(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ContractViolationError, match=message):
        replace(resolved_config(), **overrides)


def test_resolved_run_v1_default_semantics_round_trip() -> None:
    config = resolved_config()
    payload = config.to_payload()
    assert type(config.ppo_minimum_hold_bars) is int
    assert config.ppo_minimum_hold_bars == 0
    assert config.ppo_settle_terminal_position is False
    assert config.pretrade_risk_config is None
    assert not {
        "ppo_minimum_hold_bars",
        "ppo_settle_terminal_position",
        "pretrade_risk_config",
    }.intersection(payload)
    restored = _resolved_from_payload(payload, field="legacy")
    assert restored == config
    assert type(restored.ppo_minimum_hold_bars) is int
    assert restored.ppo_minimum_hold_bars == 0
    assert restored.ppo_settle_terminal_position is False
    assert restored.pretrade_risk_config is None
    assert restored.to_payload() == payload
    assert restored.digest == config.digest == content_digest(payload)


@pytest.mark.parametrize(
    "schema",
    ("resolved_run_config_v1", "resolved_run_config_v2", "resolved_run_config_v3"),
)
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ppo_minimum_hold_bars", 0),
        ("ppo_minimum_hold_bars", False),
        ("ppo_minimum_hold_bars", 1),
        ("ppo_settle_terminal_position", False),
        ("ppo_settle_terminal_position", True),
        ("pretrade_risk_config", None),
        ("pretrade_risk_config", {}),
    ],
)
def test_resolved_reader_legacy_refuses_unencoded_fields(
    schema: str, field: str, value: object
) -> None:
    config = resolved_config()
    if schema != "resolved_run_config_v1":
        config = replace(
            config,
            schema_version=schema,
            ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
            ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
        )
    payload = config.to_payload()
    payload[field] = value
    with pytest.raises(
        ArtifactIntegrityError, match=rf"keys differ from contract: .*extra=\[.*{field}"
    ):
        _resolved_from_payload(payload, field="legacy")


@pytest.mark.parametrize("schema", ("resolved_run_config_v2", "resolved_run_config_v3"))
@pytest.mark.parametrize(
    "overrides",
    [
        {"ppo_minimum_hold_bars": False},
        {"ppo_minimum_hold_bars": 0.0},
        {"ppo_settle_terminal_position": 0},
        {"ppo_settle_terminal_position": ""},
        {"ppo_settle_terminal_position": None},
    ],
)
def test_resolved_legacy_observation_config_rejects_duration_aliases(
    schema: str, overrides: dict[str, object]
) -> None:
    config = replace(
        resolved_config(),
        schema_version=schema,
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
    )
    with pytest.raises(
        ContractViolationError, match="cannot define duration semantics"
    ):
        replace(config, **overrides)


@pytest.mark.parametrize("schema", ("resolved_run_config_v2", "resolved_run_config_v3"))
def test_resolved_legacy_observation_default_duration_round_trip(schema: str) -> None:
    config = replace(
        resolved_config(),
        schema_version=schema,
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
    )
    payload = config.to_payload()
    assert "ppo_minimum_hold_bars" not in payload
    assert "ppo_settle_terminal_position" not in payload
    assert "pretrade_risk_config" not in payload
    restored = _resolved_from_payload(payload, field="legacy")
    assert restored == config
    assert restored.pretrade_risk_config is None
    assert type(restored.ppo_minimum_hold_bars) is int
    assert restored.ppo_minimum_hold_bars == 0
    assert restored.ppo_settle_terminal_position is False
    assert restored.to_payload() == payload
    assert restored.digest == config.digest == content_digest(payload)


@pytest.mark.parametrize(
    "schema",
    ("resolved_run_config_v2", "resolved_run_config_v3", "resolved_run_config_v4"),
)
@pytest.mark.parametrize(
    "risk",
    [
        {},
        False,
        0,
        "",
        PreTradeRiskConfig(
            max_gross=0.5,
            max_abs_weight=0.1,
            max_turnover=1.0,
            drawdown_start=0.1,
            drawdown_stop=0.2,
        ),
    ],
)
def test_resolved_legacy_observation_config_rejects_unencoded_risk(
    schema: str, risk: object
) -> None:
    config = replace(
        resolved_config(),
        schema_version=schema,
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
    )
    with pytest.raises(ContractViolationError, match="cannot define pre-trade risk"):
        replace(config, **{"pretrade_risk_config": risk})


@pytest.mark.parametrize("risk", [None, {}])
def test_resolved_reader_v4_refuses_unencoded_risk(risk: object) -> None:
    config = replace(
        resolved_config(),
        schema_version="resolved_run_config_v4",
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
    )
    payload = config.to_payload()
    assert "pretrade_risk_config" not in payload
    assert payload["ppo_minimum_hold_bars"] == 0
    assert payload["ppo_settle_terminal_position"] is False
    restored = _resolved_from_payload(payload, field="legacy")
    assert restored == config
    assert restored.pretrade_risk_config is None
    assert restored.digest == config.digest == content_digest(payload)
    payload["pretrade_risk_config"] = risk
    with pytest.raises(
        ArtifactIntegrityError,
        match=r"keys differ from contract: .*extra=\[.*pretrade_risk_config",
    ):
        _resolved_from_payload(payload, field="legacy")
