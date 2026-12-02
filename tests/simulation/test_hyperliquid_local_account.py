"""Synthetic offline product wallet and event-clock oracles."""

from fractions import Fraction as F

import pytest

from tests.simulation.test_futures_liquidation import _policy, _run
from tests.simulation.test_hyperliquid_rules import _meta, _rules
from tests.simulation.test_product_accounts import _intent
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

HOUR = 3_600_000_000_000
DATASET = "d" * 64


def _local_rules(*, symbols=("BTC",), tier_bound="1500.0"):
    meta = _meta()
    meta["marginTables"][0][1]["marginTiers"][1].update(
        lowerBound=tier_bound, maxLeverage=5
    )
    meta["universe"].append(
        {"name": "ETH", "szDecimals": 3, "maxLeverage": 20, "marginTableId": 20}
    )
    return _rules(meta, symbols=symbols, observed_at_ns=0, valid_until_ns=5 * HOUR)


def _state(
    *,
    wallet=F(1000),
    quantity=F(0),
    mark=F(1000),
    leverage=10,
    timestamp=HOUR - 1,
    rules=None,
):
    if rules is None:
        rules = _local_rules()
    a = FuturesAccount.open(
        "USDC",
        wallet,
        (LinearContract("BTC", F(1), F(leverage), F(leverage), F(1, 80)),),
        (mark,),
    )
    if quantity:
        a = a.fill("BTC", quantity, mark, F(0))
    return FuturesMarginAccount.open(
        a, dataset_id=DATASET, hyperliquid_rules=rules, mark_time_ns=timestamp
    )


def _mark(s, stamp, price=F(1000)):
    return s.mark((price,), processing_index=s.mark_index + 1, mark_time_ns=stamp)


def _event(
    *, symbol="BTC", stamp=HOUR, oracle=F(900), rate=F(1, 1000), dataset=DATASET
):
    from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidFundingEvent

    return HyperliquidFundingEvent(dataset, symbol, stamp, oracle, rate)


def test_actual_native_order_and_wallet_use_selected_leverage_not_tier_initial():
    s = _state(leverage=5)
    order = _intent(s, 2)
    a = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(1, 1000))
    assert a.margin.reserved_initial_quote == 400 and a.margin.reserved_fee_quote == 2
    b = _mark(a, HOUR).fill(
        order.order_id, quantity=2.0, price=F(1000), fee_quote=F(2), processing_index=1
    )
    assert b.account.wallet_quote == 998
    assert b.margin.position_initial_quote == 400
    assert b.margin.maintenance_quote == F(1500, 80) + F(500, 10)
    assert b.account.positions[0].quantity == 2
    c = b.fund_hyperliquid_hour((_event(),))
    assert c.account.funding_pnl_quote == F(-9, 5)
    assert c.account.equity_quote == F(4981, 5)
    assert c.account.positions == b.account.positions


def test_tier_cap_refuses_order_and_repriced_fill_with_enough_equity():
    s = _state(wallet=F(10000))
    with pytest.raises(ValueError, match="tier leverage"):
        s.reserve(_intent(s, 2), price_ceiling=F(1000), fee_rate_ceiling=F(0))
    order = _intent(s, 1)
    a = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    marked = _mark(a, HOUR, F(1600))
    before = marked.digest
    with pytest.raises(ValueError, match="tier leverage"):
        marked.fill(
            order.order_id,
            quantity=1.0,
            price=F(1600),
            fee_quote=F(0),
            processing_index=1,
        )
    assert marked.digest == before and marked.account.positions[0].quantity == 0


def test_marked_overcap_position_remains_valued_and_reduce_only_is_possible():
    s = _state(quantity=F(1), wallet=F(10000))
    a = _mark(s, HOUR, F(1600))
    assert a.margin.position_initial_quote == 160
    assert a.margin.maintenance_quote == F(1500, 80) + 10
    b = a.fund_hyperliquid_hour((_event(rate=F(0)),))
    order = _intent(b, -1, seq=1, reduce_only=True)
    c = b.reserve(order, price_ceiling=F(1600), fee_rate_ceiling=F(0))
    d = _mark(c, HOUR + 1, F(1600)).fill(
        order.order_id, quantity=-1.0, price=F(1600), fee_quote=F(0), processing_index=2
    )
    assert d.account.wallet_quote == 10600 and d.margin.maintenance_quote == 0


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("rate", [F(1, 1000), F(-1, 1000), F(0), F(1, 200)])
def test_hourly_funding_oracle_price_exact_and_single_charge(side, rate):
    s = _mark(_state(quantity=F(side)), HOUR, F(1100))
    a = s.fund_hyperliquid_hour((_event(rate=rate),))
    assert a.account.funding_pnl_quote == -side * 900 * rate
    assert a.account.equity_quote == 1000 + side * 100 - side * 900 * rate
    assert a.account.fees_quote == 0
    restored = FuturesMarginAccount.from_payload(
        a.payload(), expected_digest=a.digest, hyperliquid_rules=a.hyperliquid_rules
    )
    assert restored == a
    with pytest.raises(ValueError, match="already"):
        restored.fund_hyperliquid_hour((_event(rate=rate),))
    assert _mark(restored, HOUR + 1).funded_symbols == ()


def test_missing_hour_and_incomplete_funding_cannot_be_skipped():
    s = _state(quantity=F(1))
    with pytest.raises(ValueError, match="hour"):
        _mark(s, HOUR + 1)
    a = _mark(s, HOUR)
    with pytest.raises(ValueError, match="funding"):
        _mark(a, HOUR + 1)
    with pytest.raises(ValueError, match="funding"):
        a.reserve(
            _intent(a, -1, seq=1, reduce_only=True),
            price_ceiling=F(1000),
            fee_rate_ceiling=F(0),
        )
    with pytest.raises(ValueError, match="roster"):
        a.fund_hyperliquid_hour(())
    with pytest.raises(ValueError, match="hourly"):
        a.fund("BTC", F(900), F(1, 1000), processing_index=1)


@pytest.mark.parametrize(
    "changes",
    [
        {"stamp": HOUR + 1},
        {"dataset": "c" * 64},
        {"symbol": "ETH"},
        {"rate": F(1, 100)},
        {"rate": F(-1, 100)},
        {"oracle": F(0)},
    ],
)
def test_invalid_funding_does_not_modify_wallet(changes):
    s = _mark(_state(quantity=F(1)), HOUR)
    before = s.digest
    with pytest.raises(ValueError):
        s.fund_hyperliquid_hour((_event(**changes),))
    assert s.digest == before


def test_funding_requires_complete_ordered_roster():
    r = _local_rules(symbols=("BTC", "ETH"))
    a = FuturesAccount.open(
        "USDC",
        F(1000),
        (
            LinearContract("BTC", F(1), F(5), F(5), F(1, 80)),
            LinearContract("ETH", F(1), F(5), F(5), F(1, 40)),
        ),
        (F(1000), F(200)),
    )
    a = a.fill("BTC", F(1), F(1000), F(0)).fill("ETH", F(-2), F(200), F(0))
    s = FuturesMarginAccount.open(
        a, dataset_id=DATASET, hyperliquid_rules=r, mark_time_ns=HOUR - 1
    ).mark((F(1000), F(200)), processing_index=1, mark_time_ns=HOUR)
    btc = _event()
    eth = _event(symbol="ETH", oracle=F(190))
    for events in ((btc,), (eth, btc), (btc, btc)):
        with pytest.raises(ValueError, match="roster"):
            s.fund_hyperliquid_hour(events)
    result = s.fund_hyperliquid_hour((btc, eth))
    assert result.account.funding_pnl_quote == F(-13, 25)
    assert result.funded_symbols == ("BTC", "ETH")


def test_checkpoint_requires_exact_rules_and_keeps_legacy_contracts_separate():
    s = _state()
    with pytest.raises(ValueError, match="rules"):
        FuturesMarginAccount.from_payload(s.payload(), expected_digest=s.digest)
    with pytest.raises(ValueError, match="rules"):
        FuturesMarginAccount.from_payload(
            s.payload(),
            expected_digest=s.digest,
            hyperliquid_rules=_local_rules(tier_bound="1501"),
        )
    assert (
        FuturesMarginAccount.from_payload(
            s.payload(), expected_digest=s.digest, hyperliquid_rules=s.hyperliquid_rules
        )
        == s
    )
    with pytest.raises(ValueError, match="legacy"):
        old = FuturesMarginAccount.open(s.account, dataset_id=DATASET)
        FuturesMarginAccount.from_payload(
            old.payload(),
            expected_digest=old.digest,
            hyperliquid_rules=s.hyperliquid_rules,
        )
    with pytest.raises(ValueError, match="lot"):
        s.reserve(_intent(s, 0.000001), price_ceiling=F(1000), fee_rate_ceiling=F(0))


def test_liquidation_threshold_uses_marked_wallet_and_not_generic_minimum_lot():
    s = _state(wallet=F(25, 2), quantity=F(1), leverage=5, timestamp=HOUR - 2_000_000)
    assert s.margin.equity_quote == s.margin.maintenance_quote == F(25, 2)
    assert not s.margin.maintenance_breached
    assert s.hyperliquid_liquidation_target("BTC").requested_quantity == 0
    a = _mark(s, HOUR - 1_000_000, F(999))
    assert a.margin.maintenance_breached
    assert a.hyperliquid_liquidation_target("BTC").requested_quantity == -1
    with pytest.raises(ValueError, match="Hyperliquid"):
        _run(a, _policy(symbol="BTC", quote_currency="USDC"), execution_price=F(999))


def test_local_liquidation_decision_waits_for_hourly_funding():
    s = _mark(_state(quantity=F(1), wallet=F(25, 2)), HOUR)
    assert not s.margin.maintenance_breached
    with pytest.raises(ValueError, match="funding"):
        s.hyperliquid_liquidation_target("BTC")
    after = s.fund_hyperliquid_hour((_event(),))
    assert after.account.equity_quote == F(58, 5)
    assert after.margin.maintenance_breached
    assert after.hyperliquid_liquidation_target("BTC").requested_quantity == -1


def test_local_clock_requires_next_observed_index_not_a_gap():
    s = _state()
    with pytest.raises(ValueError, match="index"):
        s.mark((F(1000),), processing_index=2, mark_time_ns=HOUR)


def test_native_funding_receipt_fields_reject_noncanonical_state():
    from dataclasses import replace

    from trade_rl.artifacts.hashing import content_digest

    s = _mark(_state(quantity=F(1)), HOUR).fund_hyperliquid_hour((_event(),))
    assert s.funding_event_digests == (_event().digest,)
    for invalid in (([],), ("0" * 64,), (), ("1" * 64, "2" * 64)):
        with pytest.raises(ValueError, match="funding"):
            replace(s, funding_event_digests=invalid)
    p = s.payload() | {"funding_event_digests": [[]]}
    with pytest.raises(ValueError, match="funding"):
        FuturesMarginAccount.from_payload(
            p, expected_digest=content_digest(p), hyperliquid_rules=s.hyperliquid_rules
        )


def test_hourly_events_with_equal_payment_have_distinct_receipts():
    s = _mark(_state(quantity=F(1)), HOUR)
    a = s.fund_hyperliquid_hour((_event(oracle=F(900), rate=F(1, 1000)),))
    b = s.fund_hyperliquid_hour((_event(oracle=F(450), rate=F(1, 500)),))
    assert a.account == b.account
    assert a.funding_event_digests != b.funding_event_digests and a.digest != b.digest


def test_hourly_funding_blocks_ordinary_pending_fill_after_event():
    s = _state(leverage=5)
    order = _intent(s, 1)
    a = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    b = _mark(a, HOUR).fund_hyperliquid_hour((_event(),))
    with pytest.raises(ValueError, match="funding"):
        b.fill(
            order.order_id,
            quantity=1.0,
            price=F(1000),
            fee_quote=F(0),
            processing_index=1,
        )


def _simulate(state, *, capacity, price=F(54500), fee_rate=F(1, 1000)):
    from trade_rl.simulation.product_accounts.liquidation import (
        simulate_hyperliquid_book_liquidation,
    )

    return simulate_hyperliquid_book_liquidation(
        state,
        "BTC",
        execution_price=price,
        max_executable_quantity=capacity,
        taker_fee_rate=fee_rate,
    )


def _distressed_large():
    s = _state(
        wallet=F(12000),
        quantity=F(2),
        mark=F(60000),
        rules=_local_rules(tier_bound="1000000000"),
        timestamp=HOUR - 50_000_000_000,
    )
    return _mark(s, HOUR - 40_000_000_000, F(54550))


def test_simulated_book_liquidation_uses_capacity_and_charges_normal_fee_once():
    s = _distressed_large()
    assert s.account.equity_quote == 1100
    result = _simulate(s, capacity=F(1, 5))
    assert result.requested_quantity == F(-2, 5)
    assert result.filled_quantity == F(-1, 5)
    assert result.ordinary_fee_quote == F(109, 10)
    assert result.clearance_fee_quote == 0
    assert result.after.account.fees_quote == F(109, 10)
    assert result.after.account.positions[0].quantity == F(9, 5)
    assert result.after.account.equity_quote == F(10791, 10)
    assert result.after.margin.maintenance_quote == F(9819, 8)
    assert result.status == "still_breached"
    assert s.account.positions[0].quantity == 2
    assert result.payload()["before_digest"] == s.digest
    assert result.payload()["after_digest"] == result.after.digest


def test_partial_cooldown_survives_checkpoint_and_single_attempt_consumption():
    s = _mark(
        _state(
            wallet=F(18000),
            quantity=F(3),
            mark=F(60000),
            rules=_local_rules(tier_bound="1000000000"),
            timestamp=HOUR - 50_000_000_000,
        ),
        HOUR - 40_000_000_000,
        F(54550),
    )
    result = _simulate(s, capacity=F(1, 5))
    restored = FuturesMarginAccount.from_payload(
        result.after.payload(),
        expected_digest=result.after.digest,
        hyperliquid_rules=s.hyperliquid_rules,
    )
    assert restored == result.after
    assert abs(restored.account.positions[0].mark_notional) > 100_000
    assert restored.margin.maintenance_breached
    with pytest.raises(ValueError, match="attempt"):
        _simulate(restored, capacity=F(1, 5))
    assert restored.mark_time_ns is not None
    next_mark = _mark(restored, restored.mark_time_ns + 1_000_000, F(54550))
    target = next_mark.hyperliquid_liquidation_target("BTC")
    assert target.requested_quantity == F(-14, 5) and not target.partial
    expired = _mark(restored, restored.mark_time_ns + 30_000_000_000, F(54550))
    assert expired.hyperliquid_liquidation_target("BTC").requested_quantity == F(
        -14, 25
    )
    after = _simulate(next_mark, capacity=F(4, 5))
    assert after.filled_quantity == F(-4, 5)
    assert after.after.account.positions[0].quantity == 2
    assert after.status == "restored"


def test_simulated_zero_capacity_is_not_a_fill_or_vault_transfer():
    s = _distressed_large()
    result = _simulate(s, capacity=F(0))
    assert result.filled_quantity == result.ordinary_fee_quote == 0
    assert result.after.account == s.account
    assert result.status == "still_breached"
    assert result.after.hyperliquid_last_partial_ms is None
    assert result.after.hyperliquid_last_attempt_ms == s.mark_time_ns // 1_000_000
    with pytest.raises(ValueError, match="attempt"):
        _simulate(result.after, capacity=F(1))


def test_simulated_full_close_retains_negative_wallet_not_automatic_vault():
    s = _mark(
        _state(wallet=F(200), quantity=F(1), timestamp=HOUR - 2_000_000),
        HOUR - 1_000_000,
        F(700),
    )
    result = _simulate(s, capacity=F(1), price=F(699), fee_rate=F(1, 100))
    assert result.filled_quantity == -1
    assert result.status == "default"
    assert result.after.account.wallet_quote == F(-10799, 100)
    assert result.residual_debt_quote == F(10799, 100)
    assert result.clearance_fee_quote == 0


def test_simulated_liquidation_cancels_pending_orders_without_spending_reserve():
    s = _state(
        wallet=F(12000),
        quantity=F(2),
        mark=F(60000),
        rules=_local_rules(tier_bound="1000000000"),
        timestamp=HOUR - 50_000_000_000,
    )
    intent = _intent(s, -1, reduce_only=True)
    reserved = s.reserve(intent, price_ceiling=F(60000), fee_rate_ceiling=F(0))
    marked = _mark(reserved, HOUR - 40_000_000_000, F(54550))
    result = _simulate(marked, capacity=F(1, 5))
    assert result.cancelled_order_ids == (intent.order_id,)
    assert not result.after.order_book.active_orders and not result.after.reservations
    assert (
        result.after.order_book.terminal_orders[0].terminal_reason
        == "liquidation_cancelled"
    )


def test_simulated_off_lot_raw_target_uses_conservative_lot_floor():
    s = _state(
        wallet=F(1000),
        quantity=F(200001, 100000),
        mark=F(60000),
        rules=_local_rules(tier_bound="1000000000"),
        timestamp=HOUR - 1_000_000,
    )
    result = _simulate(s, capacity=F(1), price=F(60000), fee_rate=F(0))
    assert result.requested_quantity == F(-200001, 500000)
    assert result.filled_quantity == F(-2, 5)
    assert result.after.account.positions[0].quantity == F(160001, 100000)
    tiny = _simulate(s, capacity=F(1, 1000000), price=F(60000), fee_rate=F(0))
    assert tiny.filled_quantity == 0 and tiny.after.account == s.account


def test_zero_capacity_does_not_start_partial_cooldown():
    s = _distressed_large()
    a = _simulate(s, capacity=F(0)).after
    assert a.hyperliquid_last_partial_ms is None
    b = _mark(a, a.mark_time_ns + 1_000_000, F(54550))
    assert b.hyperliquid_liquidation_target("BTC").requested_quantity == F(-2, 5)


def test_simulated_liquidation_rejects_invalid_history_and_healthy_account():
    from dataclasses import replace

    s = _distressed_large()
    for changes in (
        {"hyperliquid_last_partial_ms": 1},
        {"hyperliquid_last_attempt_ms": True},
        {"hyperliquid_last_attempt_ms": s.mark_time_ns // 1_000_000 + 1},
    ):
        with pytest.raises(ValueError):
            replace(s, **changes)
    healthy = _state(quantity=F(1), timestamp=HOUR - 1_000_000)
    with pytest.raises(ValueError, match="maintenance"):
        _simulate(healthy, capacity=F(1), price=F(1000))


def test_simulated_receipt_replays_exact_inputs_and_rejects_tampering():
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.simulation.product_accounts.liquidation import (
        verify_hyperliquid_book_liquidation_receipt,
    )

    s = _distressed_large()
    result = _simulate(s, capacity=F(1, 5))
    assert (
        verify_hyperliquid_book_liquidation_receipt(
            s, result.payload(), expected_digest=result.digest
        )
        == result
    )
    bad = result.payload() | {"ordinary_fee_quote": "0"}
    with pytest.raises(ValueError, match="receipt"):
        verify_hyperliquid_book_liquidation_receipt(
            s, bad, expected_digest=content_digest(bad)
        )
