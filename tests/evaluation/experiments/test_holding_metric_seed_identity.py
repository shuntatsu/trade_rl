"""Synthetic comparison roster must retain exact integer JSON identity."""

from __future__ import annotations

import json
from hashlib import sha256

import pytest

from tests.evaluation.experiments.test_ppo_cross_seed_aggregation import (
    HOLDING_PROTOCOL_SCHEMA,
    SHARED_CASH_HOLDING_PROTOCOL_SCHEMA,
    _run,
    _with_shared_cash_portfolio,
    _with_terminal_settlement,
)
from trade_rl.evaluation.experiments.analysis import compare_evidence_sets
from trade_rl.evaluation.experiments.contracts import ExperimentComparison
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.protocols import (
    ppo_holding_metrics,
    ppo_shared_cash_holding_metrics,
)

SEEDS = (0, 1, 2, 3, 4)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "index,replacement",
    [(0, False), (0, 0.0), (0, 0), (1, True), (1, 1.0), (1, 1), (4, 4.0)],
)
def test_selection_seed_roster_exact_json_type(
    shared: bool, index: int, replacement: object
) -> None:
    if shared:
        baseline = {
            seed: _with_shared_cash_portfolio(_run(seed), (0.0, 0.0, 0.0, 0.0))
            for seed in SEEDS
        }
        candidate = {
            seed: _with_shared_cash_portfolio(
                _run(seed, candidate_shift=0.01), (0.01, 0.0, 0.0, 0.0)
            )
            for seed in SEEDS
        }
    else:
        baseline = {seed: _with_terminal_settlement(_run(seed)) for seed in SEEDS}
        candidate = {
            seed: _with_terminal_settlement(_run(seed, candidate_shift=0.01))
            for seed in SEEDS
        }
    body = dict(
        compare_evidence_sets(
            baseline,
            candidate,
            n_bootstrap=32,
            bootstrap_seed=13,
            schema_version=(
                SHARED_CASH_HOLDING_PROTOCOL_SCHEMA
                if shared
                else HOLDING_PROTOCOL_SCHEMA
            ),
        )
    )
    original_digest = body.pop("analysis_digest")
    roster = list(SEEDS)
    roster[index] = replacement
    body["seeds"] = roster
    digest = sha256(
        json.dumps(
            body,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=dict,
        ).encode("utf-8")
    ).hexdigest()
    assert (digest == original_digest) == (type(replacement) is int)
    comparison = ExperimentComparison(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        baseline_evidence_digest="c" * 64,
        candidate_evidence_digest="d" * 64,
        verification_digest="e" * 64,
        baseline_analysis_digest="f" * 64,
        candidate_analysis_digest="1" * 64,
        factor_effect_digest=digest,
        factor_effect={**body, "analysis_digest": digest},
    )

    def select():
        if shared:
            return ppo_shared_cash_holding_metrics(comparison, expected_seeds=SEEDS)
        return ppo_holding_metrics(
            comparison, expected_seeds=SEEDS, expected_symbols=("BTCUSDT", "ETHUSDT")
        )

    if type(replacement) is int:
        assert select().terminal_settlement_complete
    else:
        with pytest.raises(ArtifactIntegrityError, match="seed roster is incomplete"):
            select()


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("kind", ["tuple", "list-subclass"])
def test_selector_rejects_non_native_wire_roster(shared, kind, monkeypatch):
    class _ListTrap(list):
        def __iter__(self):
            raise AssertionError("iteration before native roster admission")

    roster = tuple(SEEDS) if kind == "tuple" else _ListTrap(SEEDS)
    payload = {
        "factor_effect": {
            "schema_version": (
                SHARED_CASH_HOLDING_PROTOCOL_SCHEMA
                if shared
                else HOLDING_PROTOCOL_SCHEMA
            ),
            "seeds": roster,
        }
    }
    # No valid ExperimentComparison emits these values. The boundary must
    # reject them before attempting any metric or element processing.
    monkeypatch.setattr(ExperimentComparison, "to_payload", lambda self: payload)
    comparison = object.__new__(ExperimentComparison)
    with pytest.raises(ArtifactIntegrityError, match="seed roster is incomplete"):
        if shared:
            ppo_shared_cash_holding_metrics(comparison, expected_seeds=SEEDS)
        else:
            ppo_holding_metrics(
                comparison,
                expected_seeds=SEEDS,
                expected_symbols=("BTCUSDT", "ETHUSDT"),
            )
