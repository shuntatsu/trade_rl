"""Cross-account gross exposure must not disappear through signed netting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.evaluation.test_shared_portfolio_replay import _market
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.replay import run_shared_portfolio_replay
from trade_rl.evaluation.replay_exposure import (
    AccountExposureLedger,
    audit_account_exposure_from_ledgers,
    mean_pre_interval_gross_from_ledger,
)
from trade_rl.simulation.execution import ExecutionCostConfig
from trade_rl.simulation.quantities import project_quantity
from trade_rl.strategies.portfolio import (
    PortfolioDecisionSnapshot,
    PortfolioTargetProposal,
)


class _Constant:
    def __init__(self, weights: tuple[float, ...]) -> None:
        self.weights = weights

    def decide_portfolio(
        self, snapshot: PortfolioDecisionSnapshot
    ) -> PortfolioTargetProposal:
        return PortfolioTargetProposal(self.weights)


def _input(name, payload):
    raw = canonical_json_bytes(payload)
    return AccountExposureLedger(
        account_id=name,
        ledger=raw,
        expected_ledger_digest=hashlib.sha256(raw).hexdigest(),
        expected_execution_policy_digest=payload["execution_policy_digest"],
    )


def _native_input(dataset, name, capital, weights):
    result = run_shared_portfolio_replay(
        dataset,
        _Constant(weights),
        start_index=0,
        stop_index=3,
        initial_capital=capital,
        execution_cost=ExecutionCostConfig.zero(),
        settle_terminal_position=True,
        capture_ledger_evidence=True,
        capture_exposure_evidence=True,
    )
    assert result.ledger_evidence is not None
    return _input(name, result.ledger_evidence.to_mapping())


def _audit(accounts, *, dataset_id="a" * 64, symbols=("A", "B"), stop=1):
    return audit_account_exposure_from_ledgers(
        accounts,
        expected_dataset_id=dataset_id,
        expected_symbols=symbols,
        expected_start_index=0,
        expected_stop_index=stop,
    )


def test_native_opposite_accounts_use_actual_equity_and_pre_interval_positions():
    dataset = replace(_market(), contract_multipliers=np.array([2.0, 3.0]))
    accounts = (
        _native_input(dataset, "long", 1000.0, (0.25, 0.0)),
        _native_input(dataset, "short", 2000.0, (-0.125, 0.0)),
    )
    audit = _audit(
        accounts, dataset_id=dataset.dataset_id, symbols=dataset.symbols, stop=3
    )
    assert audit.account_ids == ("long", "short")
    assert [r.start_index for r in audit.rows] == [0, 1, 2]
    assert audit.rows[0].gross_exposure == 0.0
    # $250 long and $250 short; $3,000 combined equity, not the arithmetic
    # mean of the two accounts' leverage. The terminal-reserve row is included.
    for row in audit.rows[1:]:
        assert row.total_equity == 3000.0
        assert row.gross_notional == 500.0
        assert row.netted_gross_notional == 0.0
        assert row.net_notional == 0.0
        assert row.gross_exposure == 1 / 6
        assert row.netted_gross_exposure == 0.0
        assert row.net_exposure == 0.0


def _payload(quantities, cash, equity):
    return {
        "schema_version": "shared_cash_portfolio_replay_ledger_v2",
        "dataset_id": "a" * 64,
        "execution_policy_digest": "b" * 64,
        "start_index": 0,
        "stop_index": 1,
        "termination_reason": None,
        "pre_interval_exposure": {
            "symbols": ["A", "B"],
            "rows": [
                {
                    "start_index": 0,
                    "timestamp_ns": 123,
                    "mark_prices": [10.0, 20.0],
                    "contract_multipliers": [2.0, 3.0],
                },
            ],
        },
        "intervals": [
            {
                "start_index": 0,
                "next_index": 1,
                "exact_quantities_before": quantities,
                "cash_before": cash,
                "portfolio_value_before": equity,
                "termination_reason": None,
            },
        ],
    }


def test_literal_two_symbol_oracle_distinguishes_gross_netted_and_signed():
    # A: positions +40/-60; B: positions -20/+120. Combined equity $200.
    a = _input("a", _payload(["2", "-1"], 120.0, 100.0))
    b = _input("b", _payload(["-1", "2"], 0.0, 100.0))
    row = _audit((a, b)).rows[0]
    assert row.timestamp_ns == 123
    assert row.gross_notional == 240.0
    assert row.netted_gross_notional == 80.0
    assert row.net_notional == 80.0
    assert row.gross_exposure == 1.2
    assert row.netted_gross_exposure == 0.4
    assert row.net_exposure == 0.4

    # Same-account cross-symbol long/short offset reduces signed net only.
    row = _audit((a,)).rows[0]
    assert row.gross_notional == row.netted_gross_notional == 100.0
    assert row.net_exposure == -0.2


@pytest.mark.parametrize(
    "fault",
    [
        "timestamp",
        "marks",
        "multiplier",
        "termination",
        "zero_equity",
        "wrong_digest",
        "duplicate_account",
        "empty",
        "wrong_dataset",
        "wrong_window",
        "noncanonical",
    ],
)
def test_cross_account_requires_aligned_complete_positive_equity_evidence(fault):
    a = _input("a", _payload(["0", "0"], 100.0, 100.0))
    p = _payload(["0", "0"], 100.0, 100.0)
    row = p["pre_interval_exposure"]["rows"][0]
    if fault == "timestamp":
        row["timestamp_ns"] += 1
    elif fault == "marks":
        row["mark_prices"][0] *= 2
    elif fault == "multiplier":
        row["contract_multipliers"][0] *= 2
    elif fault == "termination":
        p["termination_reason"] = "insolvency"
        p["intervals"][0]["termination_reason"] = "insolvency"
    elif fault == "zero_equity":
        p["intervals"][0]["cash_before"] = p["intervals"][0][
            "portfolio_value_before"
        ] = 0.0
    elif fault == "wrong_dataset":
        p["dataset_id"] = "c" * 64
    elif fault == "wrong_window":
        p["stop_index"] = 2
    b = _input("b", p)
    if fault == "wrong_digest":
        b = replace(b, expected_ledger_digest="0" * 64)
    elif fault == "duplicate_account":
        b = replace(b, account_id="a")
    elif fault == "noncanonical":
        raw = b.ledger + b" "
        b = replace(
            b, ledger=raw, expected_ledger_digest=hashlib.sha256(raw).hexdigest()
        )
    with pytest.raises(ValueError):
        _audit(() if fault == "empty" else (a, b))


def test_native_projection_is_distinct_from_frozen_legacy_reporting_mean():
    quantity = Fraction(5, 6)
    projected = project_quantity(quantity)
    assert projected < float(quantity)
    payload = _payload([str(quantity), "0"], 0.0, projected)
    row = payload["pre_interval_exposure"]["rows"][0]
    row["mark_prices"] = [1.0, 1.0]
    row["contract_multipliers"] = [1.0, 1.0]
    account = _input("a", payload)
    assert _audit((account,)).rows[0].gross_exposure == 1.0
    assert (
        mean_pre_interval_gross_from_ledger(
            account.ledger,
            expected_ledger_digest=account.expected_ledger_digest,
            expected_dataset_id="a" * 64,
            expected_execution_policy_digest=account.expected_execution_policy_digest,
            expected_symbols=("A", "B"),
            expected_start_index=0,
            expected_stop_index=1,
        )
        > 1.0
    )


def test_account_identity_is_not_inferred_from_equal_ledger_contents():
    a = _input("a", _payload(["2", "-1"], 120.0, 100.0))
    b = replace(a, account_id="b")
    row = _audit((a, b)).rows[0]
    assert row.total_equity == 200.0
    assert row.gross_notional == 200.0
    assert row.gross_exposure == 1.0


@pytest.mark.parametrize("account_id", ["", " ", " a", "a ", True, 1])
def test_rejects_invalid_account_identity(account_id):
    a = _input(account_id, _payload(["0", "0"], 100.0, 100.0))
    with pytest.raises(ValueError, match="account IDs"):
        _audit((a,))


def test_rejects_nonrepresentable_aggregate_equity_or_nonzero_ratio():
    a = _input("a", _payload(["0", "0"], 1e308, 1e308))
    b = replace(a, account_id="b")
    with pytest.raises(ValueError, match="aggregate exposure"):
        _audit((a, b))
    tiny = _input("a", _payload([str(Fraction("1e-300")), "0"], 1e308, 1e308))
    with pytest.raises(ValueError, match="aggregate exposure"):
        _audit((tiny,))


def test_rejects_incomplete_ledger_or_late_cross_account_clock_mismatch():
    dataset = _market()
    a = _native_input(dataset, "a", 1000.0, (0.25, 0.0))
    b = _native_input(dataset, "b", 1000.0, (0.0, 0.0))
    for fault in ("incomplete", "late_clock"):
        payload = json.loads(b.ledger)
        rows = payload["pre_interval_exposure"]["rows"]
        if fault == "incomplete":
            rows.pop()
            payload["intervals"].pop()
        else:
            rows[-1]["timestamp_ns"] += 1
        with pytest.raises(ValueError):
            _audit(
                (a, _input("b", payload)),
                dataset_id=dataset.dataset_id,
                symbols=dataset.symbols,
                stop=3,
            )
