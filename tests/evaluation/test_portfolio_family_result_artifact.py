from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
    FourFamilyPortfolioAttemptIdentity,
    four_family_portfolio_attempt_identity_payload,
)


def _identity(**overrides: object) -> FourFamilyPortfolioAttemptIdentity:
    from trade_rl.risk.pretrade import PreTradeRiskConfig
    from trade_rl.simulation.execution import ExecutionCostConfig
    from trade_rl.simulation.objectives.binding import BoundObjectiveClock
    from trade_rl.simulation.objectives.clock import FinancialClockContract
    from trade_rl.simulation.objectives.contract import (
        CapitalContract,
        ObjectiveContract,
    )
    from trade_rl.strategies.forecasts.ridge_artifact import (
        RidgeForecastArtifactBinding,
    )
    from trade_rl.strategies.rules.trend import TrendIntentConfig

    start = datetime(2026, 1, 1, tzinfo=UTC)
    stop = start + timedelta(hours=2)
    bound = BoundObjectiveClock(
        ObjectiveContract(
            capital=CapitalContract("shared_portfolio", "USDT", (1_000.0,)),
            evaluation_start=start,
            evaluation_stop_exclusive=stop,
            terminal_valuation="settled",
            economics_digest="4" * 64,
            risk_digest="5" * 64,
            deployment_recipe_digest="6" * 64,
            maximum_drawdown=0.2,
        ),
        FinancialClockContract(
            decision_interval_seconds=3_600,
            execution_interval_seconds=3_600,
            reward_interval_seconds=3_600,
            economic_horizon_seconds=2 * 3_600,
            rollout_steps=2,
            gamma=1.0,
            gae_lambda=0.95,
            reward_schema="equity_delta_v1",
        ),
    )
    ridge_binding = RidgeForecastArtifactBinding(
        dataset_id="a" * 64,
        dataset_schema_version="market_dataset_v1",
        dataset_artifact_sha256="b" * 64,
        fit_symbol_indices=(0,),
        fit_symbol_names=("AAA",),
        feature_names=("signal",),
        feature_indices=(0,),
        fit_cutoff_ns=1_767_225_600_000_000_000,
        horizon_hours=1,
        alpha_hex=float(1.0).hex(),
        n_samples=2,
        vintage_id="synthetic-vintage",
        source_commit="1" * 40,
        implementation_sha256="2" * 64,
        runtime_sha256="3" * 64,
    )
    values: dict[str, object] = {
        "attempt_id": "synthetic-attempt-001",
        "research_context_digest": "c" * 64,
        "source_repository": "shuntatsu/trade_rl",
        "source_commit": "1" * 40,
        "source_tree": "2" * 40,
        "expected_implementation_digest": "3" * 64,
        "expected_runtime_environment_digest": "4" * 64,
        "expected_dataset_artifact_sha256": "b" * 64,
        "expected_symbols": ("AAA",),
        "ridge_artifact_sha256": "5" * 64,
        "expected_ridge_binding": ridge_binding,
        "expected_bundle_sha256": "6" * 64,
        "expected_manifest_sha256": "7" * 64,
        "expected_completion_sha256": "8" * 64,
        "expected_training_context_sha256": "9" * 64,
        "expected_checkpoint_sha256": "a" * 64,
        "bound": bound,
        "start_index": 0,
        "stop_index": 2,
        "initial_capital": 1_000.0,
        "target_abs_weights": (0.5,),
        "trend_config": TrendIntentConfig(
            signal_index=0,
            entry_threshold=0.5,
            exit_threshold=0.1,
        ),
        "ridge_entry_threshold": 0.005,
        "ridge_exit_threshold": 0.001,
        "ridge_one_way_switch_cost": None,
        "execution_cost": ExecutionCostConfig(
            fee_rate=0.01,
            maker_fee_rate=0.0,
            taker_fee_rate=0.0,
            spread_rate=0.0,
            impact_rate=0.0,
            max_participation_rate=1.0,
            max_leverage=1.0,
            maintenance_margin_rate=0.0,
            borrow_rate_multiplier=1.0,
            order_latency_bars=0,
            allow_short=True,
        ),
        "risk_config": PreTradeRiskConfig(
            max_gross=1.0,
            max_abs_weight=0.5,
            max_turnover=None,
            drawdown_start=0.1,
            drawdown_stop=0.2,
        ),
        "market_order_profile": None,
    }
    values.update(overrides)
    return FourFamilyPortfolioAttemptIdentity(**values)  # type: ignore[arg-type]


def _synthetic_precompletion_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ridge_one_way_switch_cost: float | None = None,
) -> tuple[Path, object, FourFamilyPortfolioAttemptIdentity, dict[str, object]]:
    """Build synthetic replay rows without fitting or loading a trained PPO bundle."""
    from dataclasses import replace

    from tests.evaluation.test_portfolio_family_comparison import (
        _FixedPPOPolicy,
        _prepared_inputs,
    )
    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs import (
        portfolio_family_comparison as comparison_module,
    )
    from trade_rl.evaluation.runs.portfolio_family_comparison import (
        run_four_family_shared_portfolio_replay,
    )
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        _family_payload,
        four_family_portfolio_attempt_identity_payload,
    )
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance

    inputs, _ = _prepared_inputs(tmp_path)
    inputs["ridge_one_way_switch_cost"] = ridge_one_way_switch_cost
    monkeypatch.setattr(
        comparison_module,
        "load_portfolio_inference_bundle",
        lambda *args, **kwargs: _FixedPPOPolicy(),
    )
    result = run_four_family_shared_portfolio_replay(**inputs)
    provenance = build_candidate_run_provenance(research_context_digest="c" * 64)
    identity = replace(
        _identity(),
        expected_implementation_digest=provenance["implementation_digest"],
        expected_runtime_environment_digest=provenance["runtime_environment_digest"],
        expected_dataset_artifact_sha256=inputs["expected_dataset_artifact_sha256"],
        expected_symbols=inputs["expected_symbols"],
        ridge_artifact_sha256=inputs["expected_ridge_artifact_sha256"],
        expected_ridge_binding=inputs["expected_ridge_binding"],
        expected_bundle_sha256=inputs["expected_bundle_sha256"],
        expected_manifest_sha256=inputs["expected_manifest_sha256"],
        expected_completion_sha256=inputs["expected_completion_sha256"],
        expected_training_context_sha256=inputs["expected_training_context_sha256"],
        expected_checkpoint_sha256=inputs["expected_checkpoint_sha256"],
        bound=inputs["bound"],
        start_index=inputs["start_index"],
        stop_index=inputs["stop_index"],
        initial_capital=inputs["initial_capital"],
        target_abs_weights=inputs["target_abs_weights"],
        trend_config=inputs["trend_config"],
        ridge_entry_threshold=inputs["ridge_entry_threshold"],
        ridge_exit_threshold=inputs["ridge_exit_threshold"],
        ridge_one_way_switch_cost=inputs["ridge_one_way_switch_cost"],
        execution_cost=inputs["execution_cost"],
        risk_config=inputs["risk_config"],
        market_order_profile=inputs["market_order_profile"],
    )
    root = tmp_path / "attempt"
    root.mkdir()
    started = {
        "declared_roots": {
            "bundle_root": str(inputs["bundle_root"]),
            "dataset_artifact_root": str(inputs["dataset_artifact_root"]),
            "ridge_artifact_root": str(inputs["ridge_artifact_root"]),
        },
        "identity": four_family_portfolio_attempt_identity_payload(identity),
        "schema_version": "four_family_portfolio_attempt_started_v1",
    }
    started_path = root / "started" / "record.json"
    started_path.parent.mkdir(parents=True)
    started_path.write_bytes(canonical_json_bytes(started))
    for position in ("before", "after"):
        provenance_path = root / "provenance" / position / "record.json"
        provenance_path.parent.mkdir(parents=True)
        provenance_path.write_bytes(
            canonical_json_bytes(
                {
                    "provenance": provenance,
                    "schema_version": "four_family_portfolio_provenance_v1",
                }
            )
        )
    for outcome in result.families:
        family_path = root / "families" / outcome.family / "record.json"
        family_path.parent.mkdir(parents=True)
        family_path.write_bytes(canonical_json_bytes(_family_payload(outcome)))
    return root, result, identity, provenance


def _rewrite_result_identity_for_compatibility_test(
    root: Path, *, field: str, value: object
) -> tuple[str, str]:
    """Build an exact-v1-style identity in a synthetic result fixture."""
    import hashlib
    import json

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.artifacts.hashing import content_digest

    started_path = root / "started" / "record.json"
    started = json.loads(started_path.read_bytes())
    result_path = root / "result" / "manifest.json"
    envelope = json.loads(result_path.read_bytes())
    payload = envelope["payload"]
    legacy_identity = dict(payload["identity"])
    legacy_identity[field] = value
    started["identity"] = legacy_identity
    started_raw = canonical_json_bytes(started)
    started_path.write_bytes(started_raw)

    payload["identity"] = legacy_identity
    identity_digest = content_digest(legacy_identity)
    payload["identity_digest"] = identity_digest
    payload["started_record"]["sha256"] = hashlib.sha256(started_raw).hexdigest()
    payload["started_record"]["size_bytes"] = len(started_raw)
    result_digest = hashlib.sha256(
        b"trade_rl.four_family_portfolio_result_v1\0" + canonical_json_bytes(payload)
    ).hexdigest()
    envelope["artifact_digest"] = result_digest
    result_path.write_bytes(canonical_json_bytes(envelope))
    return result_digest, identity_digest


def test_identity_payload_binds_every_declared_input_without_host_paths() -> None:
    identity = _identity()

    payload = four_family_portfolio_attempt_identity_payload(identity)

    assert payload["attempt_id"] == identity.attempt_id
    assert payload["source_commit"] == identity.source_commit
    assert payload["source_tree"] == identity.source_tree
    assert payload["expected_dataset_artifact_sha256"] == "b" * 64
    assert payload["expected_ridge_binding"]["dataset_id"] == "a" * 64
    assert payload["market_order_profile"] is None
    assert set(payload) == {
        "attempt_id",
        "bound",
        "expected_bundle_sha256",
        "expected_checkpoint_sha256",
        "expected_completion_sha256",
        "expected_dataset_artifact_sha256",
        "expected_implementation_digest",
        "expected_manifest_sha256",
        "expected_ridge_binding",
        "expected_runtime_environment_digest",
        "expected_symbols",
        "expected_training_context_sha256",
        "execution_cost",
        "initial_capital",
        "market_order_profile",
        "research_context_digest",
        "ridge_artifact_sha256",
        "ridge_entry_threshold",
        "ridge_exit_threshold",
        "ridge_one_way_switch_cost",
        "risk_config",
        "source_commit",
        "source_repository",
        "source_tree",
        "start_index",
        "stop_index",
        "target_abs_weights",
        "trend_config",
        "schema_version",
    }
    assert "dataset_artifact_root" not in payload
    assert "attempt_root" not in payload


def test_identity_normalizes_optional_ridge_switch_cost_before_digest_binding() -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        four_family_portfolio_attempt_identity_digest,
    )

    integer_zero = _identity(ridge_one_way_switch_cost=0)
    float_zero = _identity(ridge_one_way_switch_cost=0.0)

    assert type(integer_zero.ridge_one_way_switch_cost) is float
    assert four_family_portfolio_attempt_identity_payload(
        integer_zero
    ) == four_family_portfolio_attempt_identity_payload(float_zero)
    assert four_family_portfolio_attempt_identity_digest(
        integer_zero
    ) == four_family_portfolio_attempt_identity_digest(float_zero)
    assert _identity(ridge_one_way_switch_cost=None).ridge_one_way_switch_cost is None
    unchanged_float = _identity(ridge_one_way_switch_cost=0.25)
    assert unchanged_float.ridge_one_way_switch_cost == 0.25
    assert (
        four_family_portfolio_attempt_identity_payload(unchanged_float)["attempt_id"]
        == integer_zero.attempt_id
    )


def test_legacy_integer_switch_cost_has_fixed_v1_identity_digest() -> None:
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        four_family_portfolio_attempt_identity_payload,
    )

    legacy_payload = four_family_portfolio_attempt_identity_payload(
        _identity(ridge_one_way_switch_cost=0.0)
    )
    legacy_payload["ridge_one_way_switch_cost"] = 0
    current_payload = four_family_portfolio_attempt_identity_payload(
        _identity(ridge_one_way_switch_cost=0.0)
    )

    # The fixture's default execution cost uses causal previous-completed-bar
    # capacity since 2026-11-28, so its identity vector changed with it.
    assert content_digest(legacy_payload) == (
        "f62e7c45c09776ac6716ed59f3967dc1c19f6535ad739e6669721dee0bec2d73"
    )
    assert content_digest(current_payload) == (
        "41cc2828d761c57724d7ef01b6ab6d56dc580f0854296355ac3676385677b57e"
    )
    # The identity rule is unchanged: explicit same-bar capacity reproduces
    # the previously captured v1 vectors.
    same_bar = _identity(ridge_one_way_switch_cost=0.0)
    same_bar = replace(
        same_bar,
        execution_cost=replace(
            same_bar.execution_cost, processing_bar_volume_capacity=True
        ),
    )
    same_bar_legacy = four_family_portfolio_attempt_identity_payload(same_bar)
    same_bar_legacy["ridge_one_way_switch_cost"] = 0
    assert content_digest(same_bar_legacy) == (
        "b589eb0a57f2e448a12875f2da4ea35714558b54c89b61eb008b456aa7aba6d5"
    )
    assert content_digest(four_family_portfolio_attempt_identity_payload(same_bar)) == (
        "a6af36396db55a089373ec4fec21d7fe7088db04b873eca457d2479c033f6b86"
    )


def test_legacy_cost_match_uses_exact_integer_float_equality() -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        _identity_payload_matches_expected,
        four_family_portfolio_attempt_identity_payload,
    )

    expected = four_family_portfolio_attempt_identity_payload(
        _identity(ridge_one_way_switch_cost=float(2**53))
    )
    exactly_representable = dict(expected)
    exactly_representable["ridge_one_way_switch_cost"] = 2**53
    rounded_neighbor = dict(exactly_representable)
    rounded_neighbor["ridge_one_way_switch_cost"] = 2**53 + 1

    assert _identity_payload_matches_expected(exactly_representable, expected)
    assert not _identity_payload_matches_expected(rounded_neighbor, expected)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("start_index", True, (TypeError, ValueError)),
        ("initial_capital", True, (TypeError, ValueError)),
        ("expected_implementation_digest", "not-a-digest", (ValueError,)),
        ("expected_runtime_environment_digest", "A" * 64, (ValueError,)),
    ],
)
def test_identity_rejects_noncanonical_or_nonfinite_declarations(
    field: str, value: object, error: type[Exception] | tuple[type[Exception], ...]
) -> None:
    with pytest.raises(error):
        _identity(**{field: value})


def test_strict_result_loader_rejects_missing_attempt_records(
    tmp_path: Path,
) -> None:
    """A missing attempt inventory is rejected independently of completion."""

    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
    )

    with pytest.raises(ValueError, match="missing or unexpected result files"):
        load_four_family_portfolio_result_artifact(
            tmp_path,
            expected_digest="d" * 64,
            expected_identity=_identity(),
        )


def test_strict_result_loader_does_not_require_completion_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        four_family_portfolio_attempt_identity_digest,
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )

    digest = publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    assert not (root / "complete" / "record.json").exists()

    loaded = load_four_family_portfolio_result_artifact(
        root,
        expected_digest=digest,
        expected_identity=identity,
    )

    assert loaded.artifact_digest == digest
    assert loaded.payload["identity_digest"] == (
        four_family_portfolio_attempt_identity_digest(identity)
    )
    assert len(loaded.payload["families"]) == 4
    with pytest.raises(ValueError, match="digest mismatch"):
        load_four_family_portfolio_result_artifact(
            root,
            expected_digest="e" * 64,
            expected_identity=identity,
        )


def test_publisher_and_loader_allow_empty_terminal_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    complete_dir = root / "complete"
    failure_dir = root / "failure"
    complete_dir.mkdir()
    failure_dir.mkdir()

    digest = publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    loaded = load_four_family_portfolio_result_artifact(
        root,
        expected_digest=digest,
        expected_identity=identity,
    )

    assert loaded.artifact_digest == digest
    assert complete_dir.is_dir() and not tuple(complete_dir.iterdir())
    assert failure_dir.is_dir() and not tuple(failure_dir.iterdir())


def test_publisher_rejects_second_result_publication_without_rewriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    digest = publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(FileExistsError):
        publish_four_family_portfolio_result_artifact(
            root,
            result,
            identity,
            before_provenance=provenance,
            after_provenance=provenance,
        )

    assert {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    } == before
    assert (
        load_four_family_portfolio_result_artifact(
            root,
            expected_digest=digest,
            expected_identity=identity,
        ).artifact_digest
        == digest
    )


@pytest.mark.parametrize("switch_cost", (0.0, 1.0))
def test_strict_result_loader_reads_legacy_integer_switch_cost_without_rewriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    switch_cost: float,
) -> None:
    import json

    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch, ridge_one_way_switch_cost=switch_cost
    )
    publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    expected_result_digest, expected_identity_digest = (
        _rewrite_result_identity_for_compatibility_test(
            root,
            field="ridge_one_way_switch_cost",
            value=int(switch_cost),
        )
    )
    result_path = root / "result" / "manifest.json"
    started_path = root / "started" / "record.json"
    result_before = result_path.read_bytes()
    started_before = started_path.read_bytes()

    loaded = load_four_family_portfolio_result_artifact(
        root,
        expected_digest=expected_result_digest,
        expected_identity=identity,
    )

    assert loaded.artifact_digest == expected_result_digest
    assert loaded.payload["identity_digest"] == expected_identity_digest
    assert json.loads(result_before)["payload"]["identity"][
        "ridge_one_way_switch_cost"
    ] == int(switch_cost)
    assert (
        type(
            json.loads(result_before)["payload"]["identity"][
                "ridge_one_way_switch_cost"
            ]
        )
        is int
    )
    assert result_path.read_bytes() == result_before
    assert started_path.read_bytes() == started_before


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("ridge_one_way_switch_cost", 1),
        ("ridge_one_way_switch_cost", True),
        ("ridge_one_way_switch_cost", 9_007_199_254_740_993),
        ("initial_capital", 1_000),
    ),
    ids=("different-cost", "boolean-cost", "rounded-cost", "other-number-type"),
)
def test_result_loader_rejects_noncanonical_legacy_identity_variants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch, ridge_one_way_switch_cost=0.0
    )
    publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    result_digest, _ = _rewrite_result_identity_for_compatibility_test(
        root, field=field, value=value
    )

    with pytest.raises(ValueError, match="result identity"):
        load_four_family_portfolio_result_artifact(
            root,
            expected_digest=result_digest,
            expected_identity=identity,
        )


def test_started_identity_must_match_result_identity_canonical_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import json

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch, ridge_one_way_switch_cost=0.0
    )
    publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    result_path = root / "result" / "manifest.json"
    started_path = root / "started" / "record.json"
    envelope = json.loads(result_path.read_bytes())
    started = json.loads(started_path.read_bytes())
    started["identity"]["ridge_one_way_switch_cost"] = 0
    started_raw = canonical_json_bytes(started)
    started_path.write_bytes(started_raw)

    payload = envelope["payload"]
    payload["started_record"]["sha256"] = hashlib.sha256(started_raw).hexdigest()
    payload["started_record"]["size_bytes"] = len(started_raw)
    result_digest = hashlib.sha256(
        b"trade_rl.four_family_portfolio_result_v1\0" + canonical_json_bytes(payload)
    ).hexdigest()
    envelope["artifact_digest"] = result_digest
    result_path.write_bytes(canonical_json_bytes(envelope))

    with pytest.raises(ValueError, match="started record identity differs from result"):
        load_four_family_portfolio_result_artifact(
            root,
            expected_digest=result_digest,
            expected_identity=identity,
        )


def test_publisher_rejects_noncanonical_started_identity_before_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        four_family_portfolio_attempt_identity_payload,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch, ridge_one_way_switch_cost=0.0
    )
    started_path = root / "started" / "record.json"
    started = json.loads(started_path.read_bytes())
    started["identity"]["ridge_one_way_switch_cost"] = 0
    assert started["identity"] == four_family_portfolio_attempt_identity_payload(
        identity
    )
    started_path.write_bytes(canonical_json_bytes(started))
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError, match="started record identity differs"):
        publish_four_family_portfolio_result_artifact(
            root,
            result,
            identity,
            before_provenance=provenance,
            after_provenance=provenance,
        )

    assert not (root / "result" / "manifest.json").exists()
    assert {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    } == before


@pytest.mark.parametrize(
    "mutation",
    ("missing-key", "extra-key", "empty-value", "non-string-value"),
)
def test_publisher_rejects_invalid_started_roots_before_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    import json

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    started_path = root / "started" / "record.json"
    started = json.loads(started_path.read_bytes())
    roots = started["declared_roots"]
    assert isinstance(roots, dict)
    if mutation == "missing-key":
        roots.pop("bundle_root")
    elif mutation == "extra-key":
        roots["unexpected_root"] = "synthetic-path"
    elif mutation == "empty-value":
        roots["bundle_root"] = ""
    else:
        roots["bundle_root"] = None
    started_path.write_bytes(canonical_json_bytes(started))
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError):
        publish_four_family_portfolio_result_artifact(
            root,
            result,
            identity,
            before_provenance=provenance,
            after_provenance=provenance,
        )

    assert not (root / "result" / "manifest.json").exists()
    assert {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    } == before


@pytest.mark.parametrize(
    "entry", ("unexpected-file", "complete-marker", "failure-marker")
)
def test_publisher_rejects_nonpremanifest_entries_before_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    if entry == "unexpected-file":
        (root / "unexpected.synthetic-marker").write_bytes(b"synthetic")
    else:
        marker_name = "complete" if entry == "complete-marker" else "failure"
        marker_path = root / marker_name / "record.json"
        marker_path.parent.mkdir(parents=True)
        marker_path.write_bytes(canonical_json_bytes({"synthetic": True}))
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError):
        publish_four_family_portfolio_result_artifact(
            root,
            result,
            identity,
            before_provenance=provenance,
            after_provenance=provenance,
        )

    assert not (root / "result" / "manifest.json").exists()
    assert {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    } == before


def test_publisher_rejects_provenance_arguments_that_differ_from_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    mismatched_after = dict(provenance)
    mismatched_after["research_context_digest"] = "f" * 64

    with pytest.raises(ValueError):
        publish_four_family_portfolio_result_artifact(
            root,
            result,
            identity,
            before_provenance=provenance,
            after_provenance=mismatched_after,
        )

    assert not (root / "result" / "manifest.json").exists()
    assert all(
        (root / "families" / family / "record.json").is_file()
        for family in ("cash", "fixed_trend", "ridge_forecast", "joint_ppo")
    )


def test_publisher_rejects_on_disk_provenance_outside_identity_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    mismatched_after = dict(provenance)
    mismatched_after["research_context_digest"] = "f" * 64
    after_path = root / "provenance" / "after" / "record.json"
    after_path.write_bytes(
        canonical_json_bytes(
            {
                "provenance": mismatched_after,
                "schema_version": "four_family_portfolio_provenance_v1",
            }
        )
    )

    with pytest.raises(ValueError, match="differs from expected pins"):
        publish_four_family_portfolio_result_artifact(
            root,
            result,
            identity,
            before_provenance=provenance,
            after_provenance=mismatched_after,
        )

    assert not (root / "result" / "manifest.json").exists()


@pytest.mark.parametrize("huge_integer", (10**500, -(10**500)))
def test_resealed_four_family_cash_overflow_has_typed_field_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    huge_integer: int,
) -> None:
    """A self-consistent reseal cannot evade the numeric validator."""
    import hashlib
    import json

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    row_path = root / "families" / "cash" / "record.json"
    row = json.loads(row_path.read_bytes())
    row["book"]["cash"] = huge_integer
    row_raw = canonical_json_bytes(row)
    row_path.write_bytes(row_raw)

    manifest_path = root / "result" / "manifest.json"
    envelope = json.loads(manifest_path.read_bytes())
    references = envelope["payload"]["families"]
    cash_ref = next(item for item in references if item["family"] == "cash")
    cash_ref["sha256"] = hashlib.sha256(row_raw).hexdigest()
    cash_ref["size_bytes"] = len(row_raw)
    envelope["artifact_digest"] = hashlib.sha256(
        b"trade_rl.four_family_portfolio_result_v1\0"
        + canonical_json_bytes(envelope["payload"])
    ).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(envelope))

    with pytest.raises(ValueError, match=r"family\.book\.cash must be finite"):
        load_four_family_portfolio_result_artifact(
            root,
            expected_digest=envelope["artifact_digest"],
            expected_identity=identity,
        )


def test_four_family_number_keeps_finite_large_integer_conversion() -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        _require_number,
    )

    value = 10**308
    assert _require_number(value, "family.book.cash") == float(value)


def test_public_result_loader_rejects_a_tampered_family_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    digest = publish_four_family_portfolio_result_artifact(
        root,
        result,
        identity,
        before_provenance=provenance,
        after_provenance=provenance,
    )
    row_path = root / "families" / "cash" / "record.json"
    row = json.loads(row_path.read_text(encoding="utf-8"))
    row["actual_interval_count"] = 0
    row_path.write_bytes(canonical_json_bytes(row))

    with pytest.raises(ValueError, match="digest"):
        load_four_family_portfolio_result_artifact(
            root,
            expected_digest=digest,
            expected_identity=identity,
        )


def test_publisher_rejects_ledger_execution_policy_digest_outside_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from trade_rl.artifacts.canonical import canonical_json_bytes
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        _family_payload,
        publish_four_family_portfolio_result_artifact,
    )

    root, result, identity, provenance = _synthetic_precompletion_case(
        tmp_path, monkeypatch
    )
    changed_outcomes = []
    for outcome in result.families:
        ledger = outcome.replay.ledger_evidence
        assert ledger is not None
        changed_intervals = replace(
            ledger.intervals,
            execution_policy_digest="f" * 64,
        )
        changed_ledger = replace(ledger, intervals=changed_intervals)
        changed_replay = replace(outcome.replay, ledger_evidence=changed_ledger)
        changed_outcome = replace(outcome, replay=changed_replay)
        changed_outcomes.append(changed_outcome)
        row_path = root / "families" / outcome.family / "record.json"
        row_path.write_bytes(canonical_json_bytes(_family_payload(changed_outcome)))

    changed_result = replace(result, families=tuple(changed_outcomes))
    with pytest.raises(ValueError, match="execution policy digest"):
        publish_four_family_portfolio_result_artifact(
            root,
            changed_result,
            identity,
            before_provenance=provenance,
            after_provenance=provenance,
        )

    assert not (root / "result" / "manifest.json").exists()


def test_expected_ledger_policy_digest_includes_verified_market_profile() -> None:
    from dataclasses import replace

    from tests.integrations.test_binance_market_order_profile import (
        _dataset,
        _profile,
        _snapshot,
    )
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        _expected_execution_policy_digest,
    )
    from trade_rl.simulation.execution import MarketExecutor

    dataset = _dataset(("BTCUSDT",))
    profile = _profile(dataset, _snapshot())
    base_identity = _identity()
    binding = replace(
        base_identity.expected_ridge_binding,
        dataset_id=dataset.dataset_id,
        fit_symbol_names=dataset.symbols,
    )
    identity = replace(
        base_identity,
        expected_symbols=dataset.symbols,
        expected_ridge_binding=binding,
        market_order_profile=profile,
    )
    executor = MarketExecutor(
        dataset,
        identity.execution_cost,
        market_order_profile=profile,
    )

    expected = _expected_execution_policy_digest(identity)
    assert expected == executor.execution_policy_digest
    assert expected != identity.execution_cost.execution_policy_digest


@pytest.mark.parametrize(
    "raw",
    [
        b'{"field":1,"field":2}',
        b'{"field": 1}',
    ],
    ids=("duplicate-key", "noncanonical-spacing"),
)
def test_strict_json_rejects_duplicate_keys_and_noncanonical_bytes(raw: bytes) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import _strict_json

    with pytest.raises(ValueError, match="duplicate JSON key|not canonical JSON"):
        _strict_json(raw, field="synthetic record")


@pytest.mark.parametrize("shape", ["array", "object"])
def test_result_manifest_decoder_recursion_is_typed(tmp_path: Path, shape: str) -> None:
    from trade_rl.evaluation.runs.portfolio_family_result_artifact import (
        load_four_family_portfolio_result_artifact,
    )

    for name in (
        "started/record.json",
        "provenance/before/record.json",
        "provenance/after/record.json",
        "families/cash/record.json",
        "families/fixed_trend/record.json",
        "families/ridge_forecast/record.json",
        "families/joint_ppo/record.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
    manifest = tmp_path / "result" / "manifest.json"
    manifest.parent.mkdir()
    opening, closing = (b"[", b"]") if shape == "array" else (b'{"x":', b"}")
    raw = opening * 10_000 + b"0" + closing * 10_000
    manifest.write_bytes(raw)

    with pytest.raises(
        ValueError, match="result manifest is not valid UTF-8 JSON"
    ) as exc:
        load_four_family_portfolio_result_artifact(
            tmp_path, expected_digest="0" * 64, expected_identity=_identity()
        )
    assert isinstance(exc.value.__cause__, RecursionError)
    assert manifest.read_bytes() == raw


def test_strict_result_json_canonical_recursion_is_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trade_rl.evaluation.runs import portfolio_family_result_artifact as module

    failure = RecursionError("synthetic canonical serializer fault")

    def fail(value: object) -> bytes:
        assert value == {"field": [0]}
        raise failure

    with monkeypatch.context() as context:
        context.setattr(module, "canonical_json_bytes", fail)
        with pytest.raises(
            ValueError, match="synthetic record exceeds canonical JSON recursion limit"
        ) as exc:
            module._strict_json(b'{"field":[0]}', field="synthetic record")
        assert exc.value.__cause__ is failure

    assert module._strict_json(b'{"field":[0]}', field="synthetic record") == {
        "field": [0]
    }
