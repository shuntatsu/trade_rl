"""Synthetic pinned futures/collateral events and immutable cursor contracts."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_futures_multi_collateral import _observation, _policy
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.futures import LinearContract
from trade_rl.simulation.product_accounts.liquidation import LiquidationRule

DAY = 86400 * 10**9


def _case(
    *, third_mark=F(70), last_capacity=F(16), third_btc=F(100), fee=F(0), offset=0
):
    from trade_rl.simulation.product_accounts.collateral_event import (
        MultiCollateralEventPolicy,
        MultiCollateralMarketEvent,
        MultiCollateralMarketRow,
    )
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    c = _policy()
    policy = MultiCollateralEventPolicy(
        c,
        F(100),
        (LinearContract("X", F(1), F(5), F(5), F(1, 10)),),
        (
            LiquidationRule(
                "X",
                "USDC",
                F(1),
                fee,
                F(0),
                "c" * 64,
                c.dataset_id,
                offset,
                offset,
                offset + 4,
            ),
        ),
    )
    events = []
    for i, mark in enumerate((F(100), F(100), third_mark, F(80)), offset):
        t = (i + 1) * DAY
        observation = _observation(c, i, btc=third_btc if i == offset + 2 else F(100))
        row = MultiCollateralMarketRow(
            "X",
            mark,
            mark,
            mark,
            last_capacity if i >= offset + 2 else F(16),
            F(100) if i == offset + 1 else None,
            F(1, 1000) if i == offset + 1 else F(0),
        )
        events.append(
            MultiCollateralMarketEvent(
                policy.digest, i, t, t, "e" * 64, observation, (row,)
            )
        )
    return policy, MultiCollateralEventTape(tuple(events))


def _session(policy, tape):
    from trade_rl.simulation.stateful.multi_collateral_session import (
        MultiCollateralSession,
    )

    return MultiCollateralSession.open(
        tape,
        policy,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )


def test_full_tape_funding_liquidation_and_conversion_exact_replay():
    from trade_rl.simulation.product_accounts.collateral_event import (
        verify_multi_collateral_event,
    )
    from trade_rl.simulation.stateful.multi_collateral_session import (
        MultiCollateralSession,
    )

    p, t = _case()
    s = _session(p, t)
    assert s.state.account.equity_quote == 500
    assert not s.at_end and not s.cash_settled
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = s.advance()
    assert r.fills[0].quantity == 16
    assert a.state.account.funding_pnl_quote == -F(8, 5)
    assert r.reward == -F(2, 625)
    assert (
        verify_multi_collateral_event(
            s.state,
            p,
            t.events[1],
            r.payload(),
            expected_policy_digest=p.digest,
            expected_event_digest=t.event_digests[1],
            expected_digest=r.digest,
        )
        == r
    )
    b, r2 = a.advance()
    assert r2.liquidation is not None
    assert r2.liquidation.closed_quantity == -16
    assert r2.liquidation.status == "default"
    assert b.state.account.wallet_quote == -F(1908, 5)
    assert b.state.account.equity_quote == F(92, 5)
    assert r2.reward == -F(24, 25)
    end, r3 = b.advance()
    assert end.at_end and not end.cash_settled
    end, c1 = end.convert("BTC", F(-2))
    end, c2 = end.convert("EUR", F(-200))
    assert end.cash_settled
    assert end.state.account.wallet_quote == F(72, 5)
    assert sum((r.reward, r2.reward, r3.reward), F(0)) + (
        c1.after.account.equity_quote
        - b.state.account.equity_quote
        + c2.after.account.equity_quote
        - c1.after.account.equity_quote
    ) / 500 == F(-607, 625)
    restored = MultiCollateralSession.from_payload(
        end.payload(),
        tape=t,
        policy=p,
        expected_tape_digest=t.digest,
        expected_policy_digest=p.digest,
        expected_digest=end.digest,
    )
    assert restored == end
    with pytest.raises(ValueError, match="end"):
        end.advance()
    assert s.state.mark_index == 0


def test_partial_ioc_then_maintenance_uses_remaining_capacity_and_no_future_cash():
    p, t = _case(third_mark=F(84), last_capacity=F(2))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    s, r = s.advance()
    assert r.fills[0].quantity == 16
    # An already reserved reduction consumes one of two contracts of capacity.
    s = s.reserve(
        _intent(s.state, -1, seq=1, reduce_only=True, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = s.advance()
    assert r.fills[0].quantity == -1
    assert r.liquidation is not None
    assert r.liquidation.closed_quantity == -1
    assert r.remaining_capacity == (F(0),)
    assert a.state.account.positions[0].quantity == 14
    assert a.state.account.collateral.quantities == (F(2), F(200))


def test_future_collateral_change_cannot_change_current_receipt():
    p, t = _case(third_btc=F(1))
    p2, t2 = _case(third_btc=F(1000))
    a = _session(p, t)
    b = _session(p2, t2)
    assert a.state == b.state and a.current_event == b.current_event
    assert a.digest != b.digest
    a, r = a.advance()
    b, r2 = b.advance()
    assert r == r2 and a.state == b.state
    assert a.advance()[0].state != b.advance()[0].state


def test_tape_and_checkpoint_reject_resealed_wrong_clock_and_capacity():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )
    from trade_rl.simulation.stateful.multi_collateral_session import (
        MultiCollateralSession,
    )

    p, t = _case()
    assert (
        MultiCollateralEventTape.from_payload(t.payload(), expected_digest=t.digest)
        == t
    )
    with pytest.raises(ValueError, match="clock"):
        MultiCollateralEventTape(
            (
                t.events[0],
                replace(
                    t.events[1],
                    timestamp_ns=t.events[0].timestamp_ns,
                    available_at_ns=t.events[0].timestamp_ns,
                ),
                *t.events[2:],
            )
        )
    s, c = _session(p, t).convert("BTC", F(-1))
    restored = MultiCollateralSession.from_payload(
        s.payload(),
        tape=t,
        policy=p,
        expected_policy_digest=p.digest,
        expected_tape_digest=t.digest,
        expected_digest=s.digest,
    )
    with pytest.raises(ValueError, match="capacity"):
        restored.convert("BTC", F(-2))
    forged = s.payload() | {"tape_digest": "f" * 64}
    with pytest.raises(ValueError, match="tape"):
        MultiCollateralSession.from_payload(
            forged,
            tape=t,
            policy=p,
            expected_tape_digest=t.digest,
            expected_policy_digest=p.digest,
            expected_digest=content_digest(forged),
        )
    invalid = replace(
        t.events[2],
        collateral=replace(
            t.events[2].collateral,
            prices=(
                replace(
                    t.events[2].collateral.prices[0],
                    mark_quote=F(77),
                    buy_quote=F(77),
                    sell_quote=F(77),
                ),
                t.events[2].collateral.prices[1],
            ),
        ),
    )
    other = MultiCollateralEventTape((*t.events[:2], invalid, t.events[3]))
    s, _ = s.advance()
    s, _ = s.advance()
    forged = s.payload() | {"tape_digest": other.digest}
    with pytest.raises(ValueError, match="observation"):
        MultiCollateralSession.from_payload(
            forged,
            tape=other,
            policy=p,
            expected_tape_digest=other.digest,
            expected_policy_digest=p.digest,
            expected_digest=content_digest(forged),
        )


def test_preflight_full_rule_window_and_lot_restrictions():
    p, t = _case()
    with pytest.raises(ValueError, match="rule"):
        bad = replace(
            p, liquidation_rules=(replace(p.liquidation_rules[0], valid_until_index=2),)
        )
        _session(bad, t)
    with pytest.raises(ValueError, match="lot"):
        replace(
            p, liquidation_rules=(replace(p.liquidation_rules[0], lot_size=F(1, 3)),)
        )
    s = _session(p, t)
    with pytest.raises(ValueError, match="lot"):
        s.reserve(_intent(s.state, 0.5), price_ceiling=F(100), fee_rate_ceiling=F(0))


@pytest.mark.parametrize("side", [1, -1])
def test_fractional_lot_multiplier_fee_funding_and_ioc_expiry(side):
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _case(fee=F(1, 100))
    p = replace(
        p,
        contracts=(replace(p.contracts[0], multiplier=F(2)),),
        liquidation_rules=(replace(p.liquidation_rules[0], lot_size=F(1, 4)),),
    )
    t = MultiCollateralEventTape(
        tuple(
            replace(
                e,
                policy_digest=p.digest,
                rows=(replace(e.rows[0], executable_contracts=F(3, 4)),),
            )
            for e in t.events
        )
    )
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, side * 1.5, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(1, 100),
    )
    a, r = s.advance()
    (fill,) = r.fills
    assert fill.quantity == side * F(3, 4) and fill.fee_quote == F(3, 2)
    assert r.remaining_capacity == (F(0),)
    assert r.expired_order_ids == (fill.order_id,)
    assert not a.state.order_book.active_orders
    assert a.state.account.positions[0].quantity == side * F(3, 4)
    assert a.state.account.funding_pnl_quote == -side * F(3, 20)
    assert a.state.account.wallet_quote == 100 - F(3, 2) - side * F(3, 20)
    assert r.reward == (-F(3, 2) - side * F(3, 20)) / 500


def test_price_ceiling_refusal_consumes_no_capacity_or_fee():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _case(fee=F(1, 100))
    event = t.events[1]
    altered = replace(event, rows=(replace(event.rows[0], buy_price=F(101)),))
    t = MultiCollateralEventTape((t.events[0], altered, *t.events[2:]))
    s = _session(p, t)
    s = s.reserve(_intent(s.state, 1), price_ceiling=F(100), fee_rate_ceiling=F(1, 100))
    a, r = s.advance()
    assert r.fills[0].outcome == "reservation_ceiling"
    assert r.fills[0].quantity == r.fills[0].fee_quote == 0
    assert r.remaining_capacity == (F(16),)
    assert a.state.account.wallet_quote == 100
    assert not a.state.order_book.active_orders


def test_reduce_only_reservation_and_terminal_purchase_refused():
    p, t = _case()
    s = _session(p, t)
    with pytest.raises(ValueError, match="reduce-only"):
        s.reserve(
            _intent(s.state, -1, reduce_only=True),
            price_ceiling=F(100),
            fee_rate_ceiling=F(0),
        )
    while not s.at_end:
        s, _ = s.advance()
    with pytest.raises(ValueError, match="end"):
        s.convert("BTC", F(1, 2))
    assert not s.cash_settled


def test_resealed_event_receipt_not_accepted():
    from trade_rl.simulation.product_accounts.collateral_event import (
        verify_multi_collateral_event,
    )

    p, t = _case()
    s = _session(p, t)
    _, r = s.advance()
    forged = r.payload() | {"net_equity_delta_quote": "1"}
    with pytest.raises(ValueError):
        verify_multi_collateral_event(
            s.state,
            p,
            t.events[1],
            forged,
            expected_policy_digest=p.digest,
            expected_event_digest=t.event_digests[1],
            expected_digest=content_digest(forged),
        )


@pytest.mark.parametrize("direction", (1, -1))
def test_terminal_settlement_retries_next_row_reduce_only_and_reconciles(direction):
    p, t = _case(third_mark=F(100), last_capacity=F(1), fee=F(1, 100))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, direction * 2, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(1, 100),
    ).advance()[0]
    before = s.state.account.equity_quote
    result = s.settle_terminal(price_buffer_rate=F(1, 2))
    assert result.after.cash_settled
    assert result.after.state.account.positions[0].quantity == 0
    assert [step.event.fills[0].quantity for step in result.steps if step.event] == [
        -direction,
        -direction,
    ]
    # Closing 1 at 100 and 1 at 80: directional P&L, fees, and collateral sales.
    assert result.reward == (F(-20 * direction) - F(9, 5) - 4) / 500
    assert result.reward == (result.after.state.account.equity_quote - before) / 500
    assert result.after.state.account.collateral.quantities == (0, 0)
    assert s.state.account.positions[0].quantity == direction * 2
    assert s.settle_terminal(price_buffer_rate=F(1, 2)).payload() == result.payload()


def test_terminal_settlement_never_invents_capacity_or_sells_while_exposed():
    p, t = _case(third_mark=F(100), last_capacity=F(1))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 3, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    ).advance()[0]
    result = s.settle_terminal(price_buffer_rate=F(1, 2))
    assert result.after.at_end and not result.after.cash_settled
    assert result.after.state.account.positions[0].quantity == 1
    assert result.after.state.account.collateral.quantities == (2, 200)
    assert not any(step.conversions for step in result.steps)


def test_terminal_settlement_cancels_pending_and_consumes_only_current_capacity():
    p, t = _case()
    s = _session(p, t)
    s, _ = s.convert("BTC", F(-1))
    # One remaining unit of the observed BTC capacity and all owned EUR can sell.
    s = s.reserve(
        _intent(s.state, 2),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    result = s.settle_terminal(price_buffer_rate=F(0))
    assert result.after.cash_settled
    assert result.steps[0].cancelled_order_ids == (
        s.state.order_book.active_orders[0].order_id,
    )
    assert [c.quantity_units for c in result.steps[0].conversions] == [-1, -200]
    assert not any(step.submitted_order_ids for step in result.steps)
    assert result.reward == -F(3, 500)


def test_terminal_settlement_is_causal_and_receipt_verifies():
    from trade_rl.simulation.stateful.multi_collateral_session import (
        verify_terminal_settlement,
    )

    p, a = _case(third_mark=F(100))
    _, b = _case(third_mark=F(150))
    sa, sb = _session(p, a), _session(p, b)
    ra = sa.settle_terminal(price_buffer_rate=F(0))
    rb = sb.settle_terminal(price_buffer_rate=F(0))
    assert ra.steps[0].payload() == rb.steps[0].payload()
    assert verify_terminal_settlement(sa, ra.payload(), expected_digest=ra.digest) == ra
    forged = ra.payload()
    forged["reward"] = "100"
    with pytest.raises(ValueError):
        verify_terminal_settlement(sa, forged, expected_digest=content_digest(forged))
    with pytest.raises(ValueError):
        sa.settle_terminal(price_buffer_rate=F(-1))


def test_terminal_settlement_retains_negative_cash_after_all_collateral_sold():
    p, t = _case(third_mark=F(40))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    ).advance()[0]
    s = s.advance()[0]
    assert s.state.account.positions[0].quantity == 0
    assert s.state.account.equity_quote < 0
    result = s.settle_terminal(price_buffer_rate=F(0))
    assert result.after.at_end and not result.after.cash_settled
    assert result.after.state.account.collateral.quantities == (0, 0)
    assert result.after.state.account.wallet_quote == -F(2328, 5)
    assert result.reward == -F(1, 125)


def test_terminal_settlement_respects_remaining_conversion_capacity():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _case()
    # BTC may be sold only 1/4 unit per row, even at the endpoint.
    t = MultiCollateralEventTape(
        tuple(
            replace(
                e,
                collateral=replace(
                    e.collateral,
                    prices=(
                        replace(e.collateral.prices[0], executable_units=F(1, 4)),
                        e.collateral.prices[1],
                    ),
                ),
            )
            for e in t.events
        )
    )
    result = _session(p, t).settle_terminal(price_buffer_rate=F(0))
    assert result.after.at_end and not result.after.cash_settled
    assert result.after.state.account.collateral.quantities == (1, 0)
    assert result.reward == -F(3, 500)
    assert all(step.conversions[0].quantity_units == -F(1, 4) for step in result.steps)
    # Retrying the last row cannot refresh already-used market capacity.
    retry = result.after.settle_terminal(price_buffer_rate=F(0))
    assert retry.after == result.after and retry.reward == 0


def test_terminal_settlement_rejects_adverse_price_then_retries_without_phantom_fee():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _case(third_mark=F(100), fee=F(1, 100))
    adverse = replace(
        t.events[2], rows=(replace(t.events[2].rows[0], buy_price=F(200)),)
    )
    t = MultiCollateralEventTape((t.events[0], t.events[1], adverse, t.events[3]))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, -2, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(1, 100),
    ).advance()[0]
    r = s.settle_terminal(price_buffer_rate=F(0))
    rejected = r.steps[0].event
    assert rejected.fills[0].outcome == "reservation_ceiling"
    assert rejected.fills[0].fee_quote == rejected.fills[0].quantity == 0
    assert rejected.remaining_capacity == (16,)
    assert r.steps[1].event.fills[0].quantity == 2
    assert r.after.cash_settled
    assert r.reward == (40 - F(8, 5) - 4) / 500


def test_terminal_settlement_nonpositive_equity_does_not_forge_order_decision():
    p, t = _case(third_mark=F(40), last_capacity=F(1))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    ).advance()[0]
    s = s.advance()[0]
    assert s.state.account.equity_quote < 0
    assert s.state.account.positions[0].quantity == 15
    result = s.settle_terminal(price_buffer_rate=F(1))
    assert result.after.at_end and not result.after.cash_settled
    assert result.steps[0].submitted_order_ids == ()
    assert result.steps[0].event.liquidation is not None
    assert result.after.state.account.positions[0].quantity == 14


def _affordable_case(
    *, limit=None, fee=F(0), collateral_btc=F(60), collateral_eur=F(9, 10)
):
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    policy, tape = _case(fee=fee)
    if limit is not None:
        policy = replace(policy, affordable_ioc_lot_limit=limit)
    events = tuple(replace(e, policy_digest=policy.digest) for e in tape.events)
    next_event = replace(
        events[1],
        collateral=_observation(
            policy.collateral, 1, btc=collateral_btc, eur=collateral_eur
        ),
        rows=(replace(events[1].rows[0], funding_price_quote=None, funding_rate=F(0)),),
    )
    return policy, MultiCollateralEventTape((events[0], next_event, *events[2:]))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("fee", [F(0), F(1, 100)])
@pytest.mark.parametrize("btc,eur", [(F(60), F(9, 10)), (F(1), F(1, 10))])
def test_opt_in_affordable_ioc_uses_maximal_exact_admissible_lot(side, fee, btc, eur):
    from trade_rl.simulation.product_accounts.collateral_event import (
        verify_multi_collateral_event,
    )

    p, t = _affordable_case(limit=16, fee=fee, collateral_btc=btc, collateral_eur=eur)
    s = _session(p, t)
    requested = 15 if fee else 16
    intent = _intent(s.state, side * requested, tif=TimeInForce.IOC)
    s = s.reserve(intent, price_ceiling=F(100), fee_rate_ceiling=fee)
    before = s.digest
    # Independently derive initial credit from caps/ratios and exact cash fees.
    equity = F(100) + btc / 2 + 200 * eur * F(9, 10)
    expected = min(requested, equity // (20 + 100 * fee))
    after, receipt = s.advance()
    assert s.digest == before
    assert receipt.fills[0].outcome == "filled"
    assert receipt.fills[0].quantity == side * expected
    assert receipt.fills[0].fee_quote == expected * 100 * fee
    assert after.state.account.positions[0].quantity == side * expected
    assert after.state.account.wallet_quote == 100 - expected * 100 * fee
    assert receipt.remaining_capacity == (16 - expected,)
    assert not after.state.order_book.active_orders
    assert receipt.expired_order_ids == (intent.order_id,)
    assert (
        verify_multi_collateral_event(
            s.state,
            p,
            t.events[1],
            receipt.payload(),
            expected_policy_digest=p.digest,
            expected_event_digest=t.event_digests[1],
            expected_digest=receipt.digest,
        )
        == receipt
    )


@pytest.mark.parametrize("limit,tif", [(None, TimeInForce.IOC), (16, TimeInForce.GTC)])
def test_affordable_ioc_keeps_legacy_and_gtc_refusal(limit, tif):
    p, t = _affordable_case(limit=limit)
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=tif), price_ceiling=F(100), fee_rate_ceiling=F(0)
    )
    a, r = s.advance()
    assert r.fills[0].outcome == "initial_margin"
    assert r.fills[0].quantity == r.fills[0].fee_quote == 0
    assert a.state.account.wallet_quote == 100
    assert r.remaining_capacity == (16,)
    assert not a.state.order_book.active_orders


def test_affordable_ioc_bound_is_explicit_and_atomic():
    p, t = _affordable_case(limit=2)
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    before = s.digest
    with pytest.raises(ValueError, match="affordable.*bound"):
        s.advance()
    assert s.digest == before
    for invalid in (True, 0, -1, 1025, 1.0):
        with pytest.raises(ValueError, match="affordable"):
            replace(p, affordable_ioc_lot_limit=invalid)


def test_affordable_ioc_policy_preserves_legacy_digest_and_pins_opt_in():
    from trade_rl.evaluation.multi_collateral_dataset import (
        multi_collateral_tape_provenance,
    )

    old, t = _affordable_case()
    new, nt = _affordable_case(limit=16)
    expected_v1 = {
        "schema": "local_multi_collateral_event_policy_v1",
        "collateral_policy": old.collateral.payload(),
        "initial_quote": str(old.initial_quote),
        "contracts": [c.payload() for c in old.contracts],
        "liquidation_rules": [r.payload() for r in old.liquidation_rules],
        "clock": "mark_prior_orders_close_funding_one_forced_reduction",
        "conversion": "explicit_current_mark_only_no_auto_sale",
    }
    assert old.payload() == expected_v1
    assert old.digest == content_digest(expected_v1)
    assert new.payload()["schema"] == "local_multi_collateral_event_policy_v2"
    assert new.payload()["affordable_ioc_lot_limit"] == 16
    assert old.digest != new.digest
    original = multi_collateral_tape_provenance(t, old)[
        "multi_collateral_event_binding"
    ]
    changed = multi_collateral_tape_provenance(nt, new)[
        "multi_collateral_event_binding"
    ]
    assert original["events_digest"] == changed["events_digest"]
    assert original["normalized_policy_digest"] != changed["normalized_policy_digest"]
    with pytest.raises(ValueError):
        _session(new, t)


@pytest.mark.parametrize("side", [-1, 1])
def test_affordable_ioc_reversal_maximizes_fill_not_opening_position(side):
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    e = t.events[2]
    row = replace(e.rows[0], mark_price=F(100), buy_price=F(100), sell_price=F(100))
    e = replace(
        e, collateral=_observation(p.collateral, 2, btc=F(1), eur=F(1, 10)), rows=(row,)
    )
    t = MultiCollateralEventTape((*t.events[:2], e, t.events[3]))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, side * 4, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    s, _ = s.advance()
    s = s.reserve(
        _intent(s.state, -side * 12, seq=1, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = s.advance()
    # Marked initial credit = 100 + .5 + 18; at 20 per lot,
    # reversal can close all four held lots and open five opposite lots.
    assert r.fills[0].quantity == -side * 9
    assert a.state.account.positions[0].quantity == -side * 5
    assert a.state.account.wallet_quote == 100
    assert r.remaining_capacity == (7,)
    assert r.liquidation is None


def test_affordable_ioc_refuses_when_even_one_lot_does_not_fit():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _affordable_case(limit=16, collateral_btc=F(1), collateral_eur=F(1, 10))
    e = t.events[1]
    row = replace(e.rows[0], mark_price=F(600), buy_price=F(600), sell_price=F(600))
    t = MultiCollateralEventTape((t.events[0], replace(e, rows=(row,)), *t.events[2:]))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = s.advance()
    assert r.fills[0].outcome == "initial_margin"
    assert r.fills[0].quantity == r.fills[0].fee_quote == 0
    assert r.remaining_capacity == (16,)
    assert a.state.account.positions[0].quantity == 0
    assert a.state.account.wallet_quote == 100


def test_affordable_ioc_does_not_search_when_full_capacity_is_accepted():
    p, t = _affordable_case(limit=1, collateral_btc=F(100), collateral_eur=F(1))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = s.advance()
    assert r.fills[0].quantity == 16
    assert r.remaining_capacity == (0,)
    assert a.state.account.positions[0].quantity == 16


def test_affordable_ioc_price_refusal_is_not_searchable():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _affordable_case(limit=1)
    e = t.events[1]
    t = MultiCollateralEventTape(
        (
            t.events[0],
            replace(e, rows=(replace(e.rows[0], buy_price=F(101)),)),
            *t.events[2:],
        )
    )
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = s.advance()
    assert r.fills[0].outcome == "reservation_ceiling"
    assert r.fills[0].quantity == r.fills[0].fee_quote == 0
    assert r.remaining_capacity == (16,)
    assert a.state.account.wallet_quote == 100


def _weight_config(*, cap=1.0, gross=None):
    from trade_rl.risk.pretrade import PreTradeRiskConfig
    from trade_rl.simulation.stateful.multi_collateral_session import (
        MultiCollateralWeightConfig,
    )

    return MultiCollateralWeightConfig(
        risk_config=PreTradeRiskConfig(
            max_gross=cap if gross is None else gross,
            max_abs_weight=cap,
            max_turnover=None,
            drawdown_start=0.1,
            drawdown_stop=0.2,
        ),
        price_buffer_rate=F(1, 10),
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_weight_step_rechecks_actual_equity_not_submission_equity(side):
    p, t = _affordable_case(limit=16, collateral_btc=F(60), collateral_eur=F(9, 10))
    s = _session(p, t)
    before = s.digest
    config = _weight_config()
    result = s.step_weights((float(side),), config=config, drawdown=F(0))
    assert s.digest == before
    assert result.target_quantities == (F(side * 5),)
    assert result.approved_weights == (float(side),)
    assert result.event.fills[0].outcome == "hard_risk"
    assert result.event.fills[0].quantity == result.event.fills[0].fee_quote == 0
    assert result.event.remaining_capacity == (F(16),)
    assert result.after.state.account.positions[0].quantity == 0
    assert result.reward == -F(100, 500)
    assert not result.after.state.order_book.active_orders


@pytest.mark.parametrize("side", [-1, 1])
def test_weight_step_hold_preserves_units_and_hard_projection_reduces(side):
    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    e = t.events[2]
    t = MultiCollateralEventTape(
        (
            *t.events[:2],
            replace(
                e,
                rows=(
                    replace(
                        e.rows[0],
                        mark_price=F(100),
                        buy_price=F(100),
                        sell_price=F(100),
                    ),
                ),
            ),
            t.events[3],
        )
    )
    s = _session(p, t)
    config = _weight_config(cap=2.0)
    opened = s.step_weights((float(side),), config=config, drawdown=F(0))
    assert opened.after.state.account.positions[0].quantity == side * 5
    hold = opened.after.step_weights((None,), config=config, drawdown=F(0))
    assert hold.effective_holds == (0,)
    assert hold.event.fills == ()
    assert hold.after.state.account.positions[0].quantity == side * 5
    emergency = opened.after.step_weights((None,), config=config, drawdown=F(1, 5))
    assert emergency.effective_holds == ()
    assert emergency.target_quantities == (F(0),)
    assert emergency.event.fills[0].quantity == -side * 5
    assert emergency.after.state.account.positions[0].quantity == 0


def test_weight_step_replay_binds_config_and_actual_limits():
    from trade_rl.simulation.stateful.multi_collateral_session import (
        verify_multi_collateral_weight_step,
    )

    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    s = _session(p, t)
    c = _weight_config()
    r = s.step_weights((0.6,), config=c, drawdown=F(0))
    assert r.after.state.account.positions[0].quantity == 3
    assert r.event.payload()["fill_limits"] == {"max_gross": "1", "max_abs_weight": "1"}
    assert (
        verify_multi_collateral_weight_step(
            s, r.payload(), config=c, expected_digest=r.digest
        )
        == r
    )
    forged = r.payload() | {"reward": "5"}
    with pytest.raises(ValueError):
        verify_multi_collateral_weight_step(
            s, forged, config=c, expected_digest=content_digest(forged)
        )
    with pytest.raises(ValueError):
        verify_multi_collateral_weight_step(
            s, r.payload(), config=_weight_config(cap=2.0), expected_digest=r.digest
        )
    with pytest.raises(ValueError):
        s.step_weights((True,), config=c, drawdown=F(0))
    with pytest.raises(ValueError):
        s.step_weights((0.6,), config=c, drawdown=F(2))
    pending = s.reserve(
        _intent(s.state, 1), price_ceiling=F(100), fee_rate_ceiling=F(0)
    )
    with pytest.raises(ValueError, match="pending"):
        pending.step_weights((0.6,), config=c, drawdown=F(0))


def test_weight_step_fees_reduce_actual_risk_headroom():
    p, t = _affordable_case(
        limit=16, fee=F(1, 100), collateral_btc=F(100), collateral_eur=F(1)
    )
    s = _session(p, t)
    r = s.step_weights((1.0,), config=_weight_config(), drawdown=F(0))
    # Gross equity at decision 500; actual fill fee 5 leaves 495, so
    # marked notional 500 is outside exact 1x limit, regardless of margin.
    assert r.event.fills[0].outcome == "hard_risk"
    assert r.event.fills[0].quantity == r.event.fills[0].fee_quote == 0
    assert r.after.state.account.equity_quote == 500


def test_actual_risk_gate_requires_next_event_ioc_and_external_replay_pin():
    from trade_rl.simulation.product_accounts.collateral_event import (
        verify_multi_collateral_event,
    )
    from trade_rl.simulation.product_accounts.event import HyperliquidFillLimits

    p, t = _affordable_case(limit=16)
    s = _session(p, t)
    limits = HyperliquidFillLimits(F(1), F(1))
    gtc = s.reserve(_intent(s.state, 1), price_ceiling=F(100), fee_rate_ceiling=F(0))
    with pytest.raises(ValueError, match="IOC"):
        gtc.advance(fill_limits=limits)
    ioc = s.reserve(
        _intent(s.state, 1, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    a, r = ioc.advance(fill_limits=limits)
    kwargs = dict(
        expected_policy_digest=p.digest,
        expected_event_digest=t.event_digests[1],
        expected_digest=r.digest,
    )
    assert (
        verify_multi_collateral_event(
            ioc.state, p, t.events[1], r.payload(), fill_limits=limits, **kwargs
        )
        == r
    )
    with pytest.raises(ValueError):
        verify_multi_collateral_event(ioc.state, p, t.events[1], r.payload(), **kwargs)
    with pytest.raises(ValueError):
        s.advance(fill_limits=True)


def _two_contract_case(*, second_multiplier=F(1)):
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _affordable_case(limit=16)
    p = replace(
        p,
        contracts=(
            *p.contracts,
            replace(p.contracts[0], symbol="Y", multiplier=second_multiplier),
        ),
        liquidation_rules=(
            *p.liquidation_rules,
            replace(p.liquidation_rules[0], symbol="Y"),
        ),
    )
    events = tuple(
        replace(
            e, policy_digest=p.digest, rows=(*e.rows, replace(e.rows[0], symbol="Y"))
        )
        for e in t.events
    )
    return p, MultiCollateralEventTape(events)


def test_weight_step_portfolio_gross_rechecks_prior_same_event_fills():
    p, t = _two_contract_case()
    s = _session(p, t)
    r = s.step_weights((0.6, -0.4), config=_weight_config(), drawdown=F(0))
    assert r.target_quantities == (F(3), F(-2))
    # Actual equity fell from 500 to 400. First 300 notional fits; the
    # second would take aggregate gross to 500 despite each symbol fitting.
    assert [x.outcome for x in r.event.fills] == ["filled", "hard_risk"]
    assert tuple(p.quantity for p in r.after.state.account.positions) == (F(3), F(0))
    assert r.event.remaining_capacity == (F(13), F(16))
    assert r.after.state.account.equity_quote == 400
    assert r.after.state.account.wallet_quote == 100


def test_weight_step_contract_multiplier_and_exact_gross_equality():
    p, t = _two_contract_case(second_multiplier=F(2))
    r = _session(p, t).step_weights((0.4, -0.4), config=_weight_config(), drawdown=F(0))
    assert r.target_quantities == (F(2), F(-1))
    assert tuple(p.quantity for p in r.after.state.account.positions) == (F(2), F(-1))
    assert r.after.state.margin.gross_notional_quote == 400
    assert r.after.state.account.equity_quote == 400
    assert [x.outcome for x in r.event.fills] == ["filled", "filled"]


def test_weight_step_per_symbol_ceiling_is_not_net_or_gross_ceiling():
    p, t = _two_contract_case()
    r = _session(p, t).step_weights(
        (0.8, -0.8), config=_weight_config(cap=0.8, gross=1.6), drawdown=F(0)
    )
    assert r.target_quantities == (F(4), F(-4))
    assert [x.outcome for x in r.event.fills] == ["hard_risk", "hard_risk"]
    assert r.after.state.margin.gross_notional_quote == 0
    assert r.event.remaining_capacity == (F(16), F(16))


def test_weight_step_causal_prefix_is_invariant_to_future_collateral():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )

    p, t = _affordable_case(limit=16)
    e = t.events[-1]
    changed = replace(
        e, collateral=_observation(p.collateral, e.index, btc=F(1), eur=F(1, 10))
    )
    other = MultiCollateralEventTape((*t.events[:-1], changed))
    c = _weight_config()
    a = _session(p, t).step_weights((0.6,), config=c, drawdown=F(0))
    b = _session(p, other).step_weights((0.6,), config=c, drawdown=F(0))
    assert a.before_digest != b.before_digest
    assert a.target_quantities == b.target_quantities
    assert a.submitted_order_ids == b.submitted_order_ids
    assert a.event == b.event
    assert a.after.state == b.after.state
