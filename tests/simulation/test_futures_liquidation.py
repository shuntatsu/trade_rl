"""Exact caller-priced liquidation transitions, not venue execution evidence."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_product_accounts import _intent
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount


def _state(*, side=1, mark=F(85), wallet=F(200), quantity=F(10), other=False):
    contracts = (
        LinearContract("AAA", F(1), F(10), F(10), F(1, 10)),
        LinearContract("BBB", F(1), F(10), F(10), F(1, 10)),
    )
    account = FuturesAccount.open("USDT", wallet, contracts, (F(100), F(100)))
    account = account.fill("AAA", side * quantity, F(100), F(0))
    if other:
        account = account.fill("BBB", F(2), F(100), F(0))
    return FuturesMarginAccount.open(account, dataset_id="d" * 64).mark(
        (mark, F(100)), processing_index=1
    )


def _policy(**changes):
    from trade_rl.simulation.product_accounts.liquidation import LiquidationRule

    return LiquidationRule(
        **(
            {
                "symbol": "AAA",
                "quote_currency": "USDT",
                "lot_size": F(1),
                "execution_fee_rate": F(0),
                "liquidation_fee_rate": F(0),
                "source_sha256": "a" * 64,
                "dataset_id": "d" * 64,
                "known_at_index": 0,
                "effective_from_index": 0,
                "valid_until_index": 10,
            }
            | changes
        )
    )


def _run(state, policy=None, **changes):
    from trade_rl.simulation.product_accounts.liquidation import liquidate_futures

    return liquidate_futures(
        state,
        _policy() if policy is None else policy,
        **(
            {
                "processing_index": state.mark_index,
                "execution_price": state.account.positions[0].mark_price,
                "max_executable_quantity": F(10),
            }
            | changes
        ),
    )


@pytest.mark.parametrize("side,mark,expected", [(1, F(85), 5), (-1, F(115), 6)])
def test_minimum_lots_restore_strict_maintenance(side, mark, expected):
    state = _state(side=side, mark=mark)
    before = state.digest
    result = _run(state)
    assert result.status == "restored"
    assert result.closed_quantity == F(-side * expected)
    assert result.after.account.positions[0].quantity == side * (10 - expected)
    assert result.after.account.equity_quote == F(50)
    assert result.after.account.wallet_quote == 200 - expected * 15
    assert result.after.margin.maintenance_quote == (10 - expected) * mark / 10
    assert (11 - expected) * mark / 10 >= 50
    assert not result.after.margin.maintenance_breached
    assert state.digest == before


def test_exact_equality_is_not_a_cure():
    state = _state(mark=F(90), wallet=F(154))  # equity 54, 6 remaining need 54
    result = _run(state)
    assert result.closed_quantity == -5
    assert result.after.margin.maintenance_quote == 45
    assert result.after.account.equity_quote == 54


def test_actual_price_and_distinct_fees_increase_required_reduction():
    state = _state()
    result = _run(
        state,
        _policy(execution_fee_rate=F(1, 100), liquidation_fee_rate=F(1, 100)),
        execution_price=F(84),
    )
    # surplus gain per lot = 8.5 - 1 - 1.68 = 5.82; need >35 => 7 lots.
    assert result.closed_quantity == -7
    assert result.execution_fee_quote == result.liquidation_fee_quote == F(147, 25)
    assert result.after.account.fees_quote == F(294, 25)
    assert result.after.account.realized_pnl_quote == -112
    assert result.after.account.unrealized_pnl_quote == -45
    assert result.after.account.equity_quote == F(781, 25)
    assert result.after.margin.maintenance_quote == F(51, 2)
    assert result.status == "restored"


def test_cancel_all_pending_reservations_and_keep_partial_capacity_deficit():
    s = FuturesMarginAccount.open(_state(mark=F(100)).account, dataset_id="d" * 64)
    a = s.reserve(
        _intent(s, -4, reduce_only=True), price_ceiling=F(100), fee_rate_ceiling=F(0)
    )
    b = a.reserve(_intent(a, 1, symbol=1), price_ceiling=F(100), fee_rate_ceiling=F(0))
    state = b.mark((F(85), F(100)), processing_index=1)
    result = _run(state, max_executable_quantity=F(7, 2))
    assert result.closed_quantity == -3
    assert result.status == "still_breached"
    assert result.after.account.positions[0].quantity == 7
    assert not result.after.order_book.active_orders and not result.after.reservations
    assert set(result.cancelled_order_ids) == {
        o.order_id for o in state.order_book.active_orders
    }
    assert all(
        o.terminal_reason == "liquidation_cancelled"
        for o in result.after.order_book.terminal_orders
    )
    assert result.after.margin.reserved_initial_quote == 0
    assert len(state.order_book.active_orders) == 2


def test_full_close_preserves_negative_wallet_and_residual_debt():
    state = _state(mark=F(70))
    result = _run(state, _policy(liquidation_fee_rate=F(1, 100)))
    assert result.status == "default"
    assert result.closed_quantity == -10
    assert result.after.account.positions[0].quantity == 0
    assert result.after.account.wallet_quote == -107
    assert result.residual_debt_quote == 107
    assert result.liquidation_fee_quote == 7


def test_no_capacity_does_not_manufacture_a_fill():
    state = _state()
    result = _run(state, max_executable_quantity=F(1, 2))
    assert result.status == "still_breached"
    assert result.closed_quantity == 0
    assert result.after.account == state.account
    assert result.liquidation_fee_quote == 0
    assert result.residual_debt_quote == 0


def test_other_symbol_maintenance_is_included_in_minimum_lots():
    state = _state(other=True)
    result = _run(state)
    assert result.closed_quantity == -7
    assert result.after.account.positions[1].quantity == 2
    assert result.after.margin.maintenance_quote == F(91, 2)
    assert result.status == "restored"


def test_fee_dominated_relief_can_leave_a_breach_or_default():
    state = _state()
    result = _run(
        state, _policy(liquidation_fee_rate=F(1, 5)), max_executable_quantity=F(2)
    )
    assert result.closed_quantity == -2
    assert result.after.account.equity_quote == 16
    assert result.status == "still_breached"
    assert result.after.margin.maintenance_breached


@pytest.mark.parametrize(
    "change",
    [
        {"processing_index": 2},
        {"execution_price": F(86)},
        {"max_executable_quantity": F(-1)},
    ],
)
def test_invalid_execution_inputs_fail_before_state_change(change):
    state = _state()
    before = state.payload()
    with pytest.raises(ValueError):
        _run(state, **change)
    assert state.payload() == before


def test_healthy_or_initial_only_deficit_not_liquidated():
    state = _state(mark=F(100), wallet=F(105))
    assert not state.margin.maintenance_breached
    with pytest.raises(ValueError, match="maintenance"):
        _run(state)


def test_result_binds_policy_input_and_output_and_is_replay_verifiable():
    from trade_rl.simulation.product_accounts.liquidation import (
        verify_liquidation_receipt,
    )

    state = _state()
    rule = _policy()
    result = _run(state, rule)
    payload = result.payload()
    assert payload["before_digest"] == state.digest
    assert payload["after_digest"] == result.after.digest
    assert payload["policy_digest"] == rule.digest
    assert (
        verify_liquidation_receipt(state, rule, payload, expected_digest=result.digest)
        == result
    )
    with pytest.raises(ValueError, match="receipt"):
        verify_liquidation_receipt(
            state,
            replace(rule, source_sha256="b" * 64),
            payload,
            expected_digest=result.digest,
        )
    bad = payload | {"closed_quantity": "-1"}
    from trade_rl.artifacts.hashing import content_digest

    with pytest.raises(ValueError, match="receipt"):
        verify_liquidation_receipt(
            state, rule, bad, expected_digest=content_digest(bad)
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"known_at_index": 2},
        {"effective_from_index": 2},
        {"valid_until_index": 1},
        {"dataset_id": "c" * 64},
        {"quote_currency": "USD"},
        {"symbol": "BBB"},
    ],
)
def test_rule_identity_and_observed_validity_fail_closed(changes):
    state = _state()
    before = state.digest
    with pytest.raises(ValueError):
        _run(state, _policy(**changes))
    assert state.digest == before


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("fee", [F(0), F(1, 100), F(1, 5)])
@pytest.mark.parametrize("capacity", [F(0), F(2), F(7), F(10)])
def test_minimum_lots_matches_independent_exhaustive_oracle(side, fee, capacity):
    mark = F(100 - side * 15)
    price = mark - side * F(1, 2)
    state = _state(side=side, mark=mark)
    result = _run(
        state,
        _policy(liquidation_fee_rate=fee),
        execution_price=price,
        max_executable_quantity=capacity,
    )
    # Independent exhaustive arithmetic, not the production margin or fill helper.
    cap = int(capacity)
    possible = []
    for n in range(1, cap + 1):
        equity = F(50) + n * side * (price - mark) - n * price * fee
        required = (10 - n) * mark / 10
        if equity > required:
            possible.append(n)
    expected = min(possible) if possible else cap
    assert result.closed_quantity == -side * expected
    assert (
        result.after.account.equity_quote
        == F(50) + expected * side * (price - mark) - expected * price * fee
    )
    assert result.after.margin.maintenance_quote == (10 - expected) * mark / 10


def test_off_grid_remainder_is_not_silently_erased():
    state = _state(quantity=F(19, 2), mark=F(70))
    result = _run(state)
    assert result.closed_quantity == -9
    assert result.after.account.positions[0].quantity == F(1, 2)
    assert result.status == "still_breached"
    assert result.after.account.equity_quote == -85
    assert result.residual_debt_quote == 0  # debt not realized flat yet


def test_post_funding_liquidation_preserves_event_barrier_and_restore():
    state = _state().fund("AAA", F(85), F(1, 100), processing_index=1)
    result = _run(state)
    assert result.after.account.funding_pnl_quote == F(-17, 2)
    assert result.after.funded_symbols == ("AAA",)
    assert result.after.account.equity_quote == F(83, 2)
    restored = FuturesMarginAccount.from_payload(
        result.after.payload(), expected_digest=result.after.digest
    )
    assert restored == result.after
    with pytest.raises(ValueError, match="already applied"):
        restored.fund("AAA", F(85), F(1, 100), processing_index=1)


def test_initial_only_deficit_not_liquidated():
    a = FuturesAccount.open(
        "USDT", F(150), (LinearContract("AAA", F(1), F(4), F(4), F(1, 10)),), (F(100),)
    ).fill("AAA", F(10), F(100), F(0))
    state = FuturesMarginAccount.open(a, dataset_id="d" * 64, mark_index=1)
    assert state.margin.initial_deficit_quote == 100
    assert not state.margin.maintenance_breached
    with pytest.raises(ValueError, match="maintenance"):
        _run(state)


def test_unbounded_lot_search_refuses_before_mutation():
    state = _state()
    before = state.digest
    with pytest.raises(ValueError, match="bounded search"):
        _run(state, _policy(lot_size=F(1, 2**64)))
    assert state.digest == before


def test_receipt_rejects_foreign_payload_hooks_before_replay():
    from trade_rl.simulation.product_accounts.liquidation import (
        verify_liquidation_receipt,
    )

    state = _state()
    rule = _policy()
    result = _run(state, rule)

    class Foreign(str):
        def __eq__(self, other):
            pytest.fail("foreign equality hook reached")

    with pytest.raises(ValueError, match="receipt"):
        verify_liquidation_receipt(
            state,
            rule,
            result.payload() | {"status": Foreign("restored")},
            expected_digest=result.digest,
        )
