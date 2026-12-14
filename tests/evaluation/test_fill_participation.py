from dataclasses import replace

import numpy as np
import pytest

from tests.evaluation.test_shared_cash_replay import FixedIntent, _market
from tests.evaluation.test_shared_portfolio_replay import (
    _HoldPartialFill,
)
from tests.evaluation.test_shared_portfolio_replay import (
    _market as _portfolio_market,
)
from trade_rl.data.contracts import VolumeUnit
from trade_rl.evaluation.replay import (
    run_shared_cash_replay,
    run_shared_portfolio_replay,
)
from trade_rl.evaluation.robustness.fill_participation import audit_fill_participation
from trade_rl.risk import PreTradeRisk, PreTradeRiskConfig
from trade_rl.simulation import ExecutionCostConfig
from trade_rl.strategies.position_intent import PositionIntent


def _dataset(unit, volume=10_000.0):
    return replace(
        _market(np.full((6, 1), 100.0), volume=volume),
        volume_units=(unit,),
        contract_multipliers=np.array([2.0]),
    )


def _ledger(dataset, side):
    result = run_shared_cash_replay(
        dataset,
        (FixedIntent(side),),
        start_index=0,
        stop_index=5,
        gross_budget=0.25,
        initial_capital=1_000.0,
        execution_cost=ExecutionCostConfig.zero(),
        settle_terminal_position=True,
        capture_ledger_evidence=True,
    )
    assert result.ledger_evidence is not None
    return result.ledger_evidence


@pytest.mark.parametrize(
    ("unit", "expected_volume"),
    [
        (VolumeUnit.QUOTE_NOTIONAL, 500.0),
        (VolumeUnit.BASE_ASSET, 5.0),
        (VolumeUnit.CONTRACTS, 2.5),
    ],
)
def test_gross_fills_across_accounts_use_processing_bar_and_native_units(
    unit, expected_volume
):
    dataset = _dataset(unit)
    ledgers = {
        "long": _ledger(dataset, PositionIntent.LONG),
        "short": _ledger(dataset, PositionIntent.SHORT),
    }
    # Equal and opposite fills consume liquidity twice, including settlement.
    audit = audit_fill_participation(dataset, ledgers, limit=0.01)
    assert audit.account_count == 2
    assert [row.processing_index for row in audit.rows] == [1, 5]
    assert [row.symbol for row in audit.rows] == ["SYM0", "SYM0"]
    assert [row.fill_count for row in audit.rows] == [2, 2]
    for row in audit.rows:
        assert row.volume_unit is unit
        assert row.gross_filled_notional == 500.0
        assert row.gross_filled_volume == expected_volume
        assert row.market_volume == 10_000.0
        assert row.participation == expected_volume / 10_000
        assert row.exceeds_limit == (expected_volume / 10_000 > 0.01)
    assert audit.all_observed_within_limit == (unit is not VolumeUnit.QUOTE_NOTIONAL)


def test_processing_bar_zero_volume_is_unknown_not_zero_or_pass():
    # Causal execution uses previous completed bar volume, not the processing
    # bar's final volume. A fill can therefore coincide with zero actual volume.
    volume = np.full((6, 1), 10_000.0)
    volume[1, 0] = 0.0
    dataset = _dataset(VolumeUnit.QUOTE_NOTIONAL, volume)
    ledger = _ledger(dataset, PositionIntent.LONG)
    audit = audit_fill_participation(dataset, {"a": ledger}, limit=0.01)
    row = audit.rows[0]
    assert row.processing_index == 1
    assert row.gross_filled_notional == 250.0
    assert row.market_volume == 0.0
    assert row.participation is None
    assert row.exceeds_limit is None
    assert not audit.all_observed_within_limit


def test_exact_boundary_and_no_fill_are_not_breaches():
    dataset = _dataset(VolumeUnit.QUOTE_NOTIONAL, 25_000.0)
    ledger = _ledger(dataset, PositionIntent.LONG)
    audit = audit_fill_participation(dataset, {"a": ledger}, limit=0.01)
    assert [row.participation for row in audit.rows] == [0.01, 0.01]
    assert audit.all_observed_within_limit
    flat = _ledger(dataset, PositionIntent.FLAT)
    audit = audit_fill_participation(dataset, {"a": flat}, limit=0.01)
    assert audit.rows == ()
    assert audit.all_observed_within_limit


def test_rejects_foreign_incomplete_and_terminated_ledgers():
    dataset = _dataset(VolumeUnit.QUOTE_NOTIONAL)
    ledger = _ledger(dataset, PositionIntent.LONG)
    for invalid in (
        replace(ledger, dataset_id="e" * 64),
        replace(ledger, intervals=()),
        replace(ledger, intervals=ledger.intervals[:-1]),
        replace(ledger, termination_reason="margin_call"),
    ):
        with pytest.raises(ValueError):
            audit_fill_participation(dataset, {"a": invalid}, limit=0.01)
    with pytest.raises(ValueError):
        audit_fill_participation(dataset, {}, limit=0.01)
    with pytest.raises(ValueError):
        audit_fill_participation(dataset, {"a": ledger, "b": ledger}, limit=0.01)


def test_rejects_foreign_misaligned_or_duplicate_events():
    dataset = _dataset(VolumeUnit.QUOTE_NOTIONAL)
    ledger = _ledger(dataset, PositionIntent.LONG)
    first = ledger.intervals[0]
    fill = first.order_events[-1]
    assert fill.filled_quantity != 0
    for events in (
        first.order_events + (fill,),
        first.order_events[:-1] + (replace(fill, timestamp_ns=0),),
        first.order_events[:-1] + (replace(fill, processing_index=0),),
        first.order_events[:-1] + (replace(fill, dataset_id="e" * 64),),
        first.order_events[:-1] + (replace(fill, filled_notional=0.0),),
    ):
        invalid = replace(
            ledger,
            intervals=(replace(first, order_events=events), *ledger.intervals[1:]),
        )
        with pytest.raises(ValueError):
            audit_fill_participation(dataset, {"a": invalid}, limit=0.01)


@pytest.mark.parametrize("limit", [0.0, -0.1, float("nan"), float("inf"), 1.01, True])
def test_rejects_invalid_limit(limit):
    dataset = _dataset(VolumeUnit.QUOTE_NOTIONAL)
    ledger = _ledger(dataset, PositionIntent.LONG)
    with pytest.raises(ValueError):
        audit_fill_participation(dataset, {"a": ledger}, limit=limit)


def test_portfolio_partial_fill_uses_observed_quantity_not_proposal():
    volume = np.full((4, 2), 1000.0)
    volume[0, 0] = 1.0
    dataset = _portfolio_market(volume=volume)
    result = run_shared_portfolio_replay(
        dataset,
        _HoldPartialFill(),
        start_index=0,
        stop_index=2,
        initial_capital=1000.0,
        execution_cost=replace(ExecutionCostConfig.zero(), lot_size=0.1),
        risk=PreTradeRisk(
            PreTradeRiskConfig(
                max_gross=0.5,
                max_abs_weight=0.5,
                max_turnover=None,
                drawdown_start=1.0,
                drawdown_stop=1.0,
            )
        ),
        capture_ledger_evidence=True,
    )
    assert result.ledger_evidence is not None
    ledger = result.ledger_evidence.intervals
    assert any(
        event.event_type == "partial_fill" for event in ledger.intervals[0].order_events
    )
    audit = audit_fill_participation(dataset, {"portfolio": ledger}, limit=0.01)
    assert len(audit.rows) == 1
    row = audit.rows[0]
    assert row.processing_index == 1
    assert row.symbol == "BTCUSDT"
    assert row.gross_filled_notional == 100.0
    assert row.gross_filled_volume == 1.0
    assert row.market_volume == 1000.0
    assert row.participation == 0.001
    assert audit.all_observed_within_limit
