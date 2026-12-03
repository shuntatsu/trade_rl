"""Synthetic isolated/cross collateral partition conservation and fail-closed replay."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_event import MS, _row
from tests.simulation.test_hyperliquid_local_account import (
    DATASET,
    HOUR,
    _event,
    _local_rules,
)
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderDomainError
from trade_rl.simulation.product_accounts.event import HyperliquidMarketEvent
from trade_rl.simulation.product_accounts.reservation import FuturesAdmissionError


def _policy(*, all_isolated=False, initial=F(1000)):
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )

    return HyperliquidCollateralPolicy(
        _local_rules(symbols=("BTC", "ETH")),
        DATASET,
        initial,
        (5, 5),
        (("BTC", F(400)), ("ETH", F(300))) if all_isolated else (("BTC", F(400)),),
    )


def _market(
    p,
    index,
    stamp,
    *,
    btc=F(1000),
    eth=F(100),
    btc_capacity=F(10),
    eth_capacity=F(10),
    fee=F(0),
    rate=F(0),
):
    rows = (
        _row(symbol="BTC", mark=btc, capacity=btc_capacity, fee=fee),
        _row(symbol="ETH", mark=eth, capacity=eth_capacity, fee=fee),
    )
    funding = (
        tuple(
            _event(symbol=r.symbol, stamp=stamp, oracle=r.mark_price, rate=rate)
            for r in rows
        )
        if stamp % HOUR == 0
        else ()
    )
    return HyperliquidMarketEvent(
        p.dataset_id, p.rules.digest, "a" * 64, index, stamp, stamp, rows, funding
    )


def _open(*, all_isolated=False):
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPortfolio,
    )

    policy = _policy(all_isolated=all_isolated)
    first = _market(policy, 0, HOUR - 3 * MS)
    return HyperliquidCollateralPortfolio.open(
        policy,
        first,
        expected_policy_digest=policy.digest,
        expected_event_digest=first.digest,
    )


def _reserve(s, name, quantity, *, fee=F(0), reduce_only=False):
    scope = s.scope_for_symbol(name)
    i = scope.account._index(name)
    order = _intent(
        scope, quantity, symbol=i, seq=scope.mark_index, reduce_only=reduce_only
    )
    return s.reserve(
        name,
        order,
        price_ceiling=scope.account.positions[i].mark_price,
        fee_rate_ceiling=fee,
    )


def _advance(s, **kwargs):
    from trade_rl.simulation.product_accounts.isolated_event import (
        advance_partitioned_hyperliquid_event,
    )

    event = _market(s.policy, s.mark_index + 1, s.mark_time_ns + MS, **kwargs)
    return advance_partitioned_hyperliquid_event(
        s, event, expected_event_digest=event.digest
    )


def test_mixed_scope_reservation_and_collateral_transfer_conservation():
    from trade_rl.simulation.product_accounts.isolated import verify_collateral_transfer

    s = _open()
    assert s.wallet_quote == s.equity_quote == 1000
    assert s.unallocated_quote == 0
    assert s.scope_for_symbol("BTC").account.wallet_quote == 400
    assert s.scope_for_symbol("ETH").account.wallet_quote == 600
    # BTC cannot spend cross margin, even if aggregate equity would admit.
    with pytest.raises(FuturesAdmissionError):
        _reserve(s, "BTC", 3)
    moved = s.transfer("BTC", F(250), processing_index=0)
    assert moved.after.wallet_quote == 1000 and moved.after.equity_quote == 1000
    assert moved.after.scope_for_symbol("BTC").account.wallet_quote == 650
    assert moved.after.scope_for_symbol("ETH").account.wallet_quote == 350
    assert (
        verify_collateral_transfer(s, moved.payload(), expected_digest=moved.digest)
        == moved
    )
    a = _reserve(moved.after, "BTC", 3)
    assert a.scope_for_symbol("BTC").margin.reserved_initial_quote == 600
    with pytest.raises(FuturesAdmissionError):
        a.transfer("BTC", F(-51), processing_index=0)
    b = a.transfer("BTC", F(-50), processing_index=0).after
    assert b.scope_for_symbol("BTC").margin.available_quote == 0
    assert b.equity_quote == s.equity_quote
    assert b.scope_for_symbol("ETH").account.wallet_quote == 400


def test_isolated_gap_liquidation_does_not_spend_cross_or_cancel_other_order():
    s = _reserve(_open(), "BTC", 2)
    s = _reserve(s, "ETH", -10)
    s = _advance(s).after
    s = _reserve(s, "ETH", -1)
    before = s.digest
    r = _advance(s, btc=F(700), eth=F(100), eth_capacity=F(0))
    iso = r.after.scope_for_symbol("BTC")
    cross = r.after.scope_for_symbol("ETH")
    assert iso.account.positions[0].quantity == 0
    assert iso.account.wallet_quote == -200
    assert r.after.realized_debt_quote == 200
    assert cross.account.wallet_quote == 600
    assert cross.account.positions[0].quantity == -10
    assert len(cross.order_book.active_orders) == 1
    assert r.after.equity_quote == 400
    assert r.net_equity_delta_quote == -600
    assert r.reward == -F(3, 5)
    assert r.results[0].liquidation is None
    assert r.results[1].liquidation.status == "default"
    assert s.digest == before
    # No automatic use of positive cross collateral to pay isolated default.
    with pytest.raises(OrderDomainError, match="decision_equity"):
        _reserve(r.after, "BTC", 1)
    recap = r.after.transfer("BTC", F(300), processing_index=r.after.mark_index).after
    assert recap.realized_debt_quote == 0
    assert recap.equity_quote == 400
    assert recap.scope_for_symbol("BTC").account.wallet_quote == 100


def test_cross_liquidation_does_not_consume_isolated_collateral():
    s = _reserve(_open(), "ETH", 20)
    s = _reserve(s, "BTC", 1)
    s = _advance(s, eth_capacity=F(20)).after
    s = _reserve(s, "BTC", 1)
    r = _advance(s, eth=F(50), eth_capacity=F(20), btc_capacity=F(0))
    assert r.results[0].liquidation.status == "default"
    assert r.after.scope_for_symbol("ETH").account.wallet_quote == -400
    assert r.after.scope_for_symbol("BTC").account.wallet_quote == 400
    assert r.after.scope_for_symbol("BTC").account.positions[0].quantity == 1
    assert len(r.after.scope_for_symbol("BTC").order_book.active_orders) == 1
    assert r.after.realized_debt_quote == 400 and r.after.equity_quote == 0


def test_all_isolated_cash_pool_never_creates_money_and_explicit_release():
    s = _open(all_isolated=True)
    assert s.unallocated_quote == 300
    with pytest.raises(FuturesAdmissionError):
        s.transfer("BTC", F(301), processing_index=0)
    s = s.transfer("BTC", F(300), processing_index=0).after
    assert s.unallocated_quote == 0
    s = s.transfer("ETH", F(-300), processing_index=0).after
    assert s.unallocated_quote == 300
    assert s.scope_for_symbol("ETH").account.wallet_quote == 0
    assert s.wallet_quote == s.equity_quote == 1000
    with pytest.raises(OrderDomainError, match="decision_equity"):
        _reserve(s, "ETH", 1)


@pytest.mark.parametrize("side", [1, -1])
def test_fees_funding_and_marked_pnl_are_scope_local_and_reconcile(side):
    s = _reserve(_open(), "BTC", side, fee=F(1, 1000))
    s = _reserve(s, "ETH", -side * 5, fee=F(1, 1000))
    r = _advance(s, fee=F(1, 1000))
    assert r.after.wallet_quote == F(1997, 2)
    # Reach the hourly mark; each scoped event receives its original
    # symbol's explicit funding. No cross-scope averaging.
    r = _advance(r.after, btc=F(1050), eth=F(95))
    r = _advance(r.after, btc=F(1050), eth=F(95), rate=F(1, 1000))
    a = r.after
    btc = a.scope_for_symbol("BTC").account
    eth = a.scope_for_symbol("ETH").account
    assert btc.funding_pnl_quote == -side * F(1050, 1000)
    assert eth.funding_pnl_quote == side * F(475, 1000)
    assert btc.unrealized_pnl_quote == side * 50
    assert eth.unrealized_pnl_quote == side * 25
    assert a.equity_quote == F(1997, 2) + side * (75 - F(575, 1000))
    assert sum(x.net_equity_delta_quote for x in r.results) == r.net_equity_delta_quote


def test_restore_rejects_cross_scope_substitution_and_resealed_receipt():
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPortfolio,
        verify_collateral_transfer,
    )
    from trade_rl.simulation.product_accounts.isolated_event import (
        advance_partitioned_hyperliquid_event,
        verify_partitioned_hyperliquid_event,
    )

    s = _reserve(_open(), "BTC", 1)
    p = s.policy
    e = _market(p, 1, HOUR - 2 * MS)
    r = advance_partitioned_hyperliquid_event(s, e, expected_event_digest=e.digest)
    restored = HyperliquidCollateralPortfolio.from_payload(
        r.after.payload(),
        policy=p,
        expected_policy_digest=p.digest,
        expected_digest=r.after.digest,
    )
    assert restored == r.after
    assert (
        verify_partitioned_hyperliquid_event(
            s, e, r.payload(), expected_event_digest=e.digest, expected_digest=r.digest
        )
        == r
    )
    bad = r.payload() | {"net_equity_delta_quote": "1"}
    with pytest.raises(ValueError):
        verify_partitioned_hyperliquid_event(
            s,
            e,
            bad,
            expected_event_digest=e.digest,
            expected_digest=content_digest(bad),
        )
    raw = r.after.payload()
    raw["scopes"].reverse()
    with pytest.raises(ValueError):
        HyperliquidCollateralPortfolio.from_payload(
            raw,
            policy=p,
            expected_policy_digest=p.digest,
            expected_digest=content_digest(raw),
        )
    move = r.after.transfer("BTC", F(10), processing_index=1)
    bad = move.payload() | {"after_digest": "f" * 64}
    with pytest.raises(ValueError):
        verify_collateral_transfer(r.after, bad, expected_digest=content_digest(bad))
    with pytest.raises(ValueError):
        advance_partitioned_hyperliquid_event(
            r.after, e, expected_event_digest=e.digest
        )


def test_pinned_tape_session_resume_and_no_false_settlement():
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
    )

    p = _policy()
    tape = HyperliquidEventTape(
        tuple(
            _market(
                p,
                i,
                HOUR - (3 - i) * MS,
                btc=F(700) if i == 2 else F(1000),
                btc_capacity=F(20),
            )
            for i in range(3)
        )
    )
    s = HyperliquidCollateralSession.open(
        tape, p, expected_tape_digest=tape.digest, expected_policy_digest=p.digest
    )
    child = s.portfolio.scope_for_symbol("BTC")
    order = _intent(child, 2, seq=child.mark_index)
    s = s.reserve("BTC", order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    s1, r1 = s.advance()
    assert s.portfolio.mark_index == 0 and s1.portfolio.mark_index == 1
    checkpoint = s1.payload()
    restored = HyperliquidCollateralSession.from_payload(
        checkpoint,
        tape=tape,
        policy=p,
        expected_tape_digest=tape.digest,
        expected_policy_digest=p.digest,
        expected_digest=s1.digest,
    )
    assert restored == s1
    final, r2 = restored.advance()
    assert final.at_end and not final.cash_settled
    assert final.portfolio.realized_debt_quote == 200
    assert final.portfolio.equity_quote == 400
    assert r1.reward + r2.reward == -F(3, 5)
    with pytest.raises(ValueError, match="end"):
        final.advance()
    with pytest.raises(ValueError, match="end"):
        final.reserve("BTC", order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    with pytest.raises(ValueError, match="tape"):
        HyperliquidCollateralSession.from_payload(
            checkpoint,
            tape=tape,
            policy=p,
            expected_tape_digest="f" * 64,
            expected_policy_digest=p.digest,
            expected_digest=s1.digest,
        )
    # A valid external checkpoint digest does not permit a mixed tape clock.
    altered = HyperliquidEventTape(
        (
            tape.events[0],
            replace(
                tape.events[1],
                rows=(_row(symbol="BTC", mark=F(999)), tape.events[1].rows[1]),
            ),
            tape.events[2],
        )
    )
    forged = checkpoint | {"tape_digest": altered.digest}
    with pytest.raises(ValueError, match="mark"):
        HyperliquidCollateralSession.from_payload(
            forged,
            tape=altered,
            policy=p,
            expected_tape_digest=altered.digest,
            expected_policy_digest=p.digest,
            expected_digest=content_digest(forged),
        )


def test_unrealized_gain_transfer_respects_initial_margin_and_conservation():
    s = _reserve(_open(), "BTC", 1)
    s = _advance(s).after
    # Wallet stays 400 while unrealized gain is 500. Required margin 300.
    s = _advance(s, btc=F(1500)).after
    assert s.scope_for_symbol("BTC").account.equity_quote == 900
    with pytest.raises(FuturesAdmissionError):
        s.transfer("BTC", F(-601), processing_index=s.mark_index)
    move = s.transfer("BTC", F(-600), processing_index=s.mark_index)
    iso = move.after.scope_for_symbol("BTC")
    assert iso.account.wallet_quote == -200 and iso.account.equity_quote == 300
    assert iso.margin.available_quote == 0
    assert move.after.scope_for_symbol("ETH").account.wallet_quote == 1200
    assert move.after.wallet_quote == 1000 and move.after.equity_quote == 1500


def test_policy_roster_and_wallet_decoder_fail_closed():
    from trade_rl.simulation.product_accounts.futures import FuturesAccount
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPortfolio,
    )

    p = _policy()
    for changes in (
        {"isolated_allocations": ()},
        {"isolated_allocations": (("ETH", F(100)), ("BTC", F(100)))},
        {"isolated_allocations": (("BTC", F(0)),)},
        {"isolated_allocations": (("BTC", F(1000)),)},
        {"selected_leverages": (True, 5)},
        {"selected_leverages": (5, 11)},
        {"dataset_id": "0" * 64},
    ):
        with pytest.raises(ValueError):
            replace(p, **changes)
    s = _open()
    with pytest.raises(ValueError, match="scope"):
        replace(s, scopes=s.scopes[::-1])
    raw = s.payload()
    raw["scopes"][0]["state"]["account"]["net_collateral_transfers_quote"] = "1"
    raw["scopes"][0]["state_digest"] = content_digest(raw["scopes"][0]["state"])
    with pytest.raises(ValueError, match="conserve"):
        HyperliquidCollateralPortfolio.from_payload(
            raw,
            policy=p,
            expected_policy_digest=p.digest,
            expected_digest=content_digest(raw),
        )
    cross = s.scope_for_symbol("ETH").account
    legacy = replace(cross, collateral_scope=None)
    assert legacy.payload()["schema"] == "linear_futures_account_v1"
    with pytest.raises(ValueError):
        replace(legacy, net_collateral_transfers_quote=F(1))
    for state in (cross, legacy):
        assert (
            FuturesAccount.from_payload(state.payload(), expected_digest=state.digest)
            == state
        )


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("gain", [-100, -40, 0, 40, 100, 300])
@pytest.mark.parametrize("fee_rate", [F(0), F(1, 1000)])
def test_partitioned_close_and_release_match_independent_wallet_oracle(
    side, gain, fee_rate
):
    s = _open(all_isolated=True)
    # One position in each scope, with opposite side and different notional.
    s = _reserve(s, "BTC", side, fee=fee_rate)
    s = _reserve(s, "ETH", -side * 5, fee=fee_rate)
    s = _advance(s, fee=fee_rate).after
    # Close against the next observed marks, with fixed exact fees.
    s = _reserve(s, "BTC", -side, fee=fee_rate, reduce_only=True)
    s = _reserve(s, "ETH", side * 5, fee=fee_rate, reduce_only=True)
    # Use a price ceiling consistent with the future adverse price. Reprice
    # through the existing native order rule (mark can advance the ceiling).
    btc = F(1000 + gain)
    eth = F(100)
    r = _advance(s, btc=btc, eth=eth, fee=fee_rate)
    a = r.after
    btc_cash = F(400) + side * gain - fee_rate * (1000 + btc)
    eth_cash = F(300) - fee_rate * 1000
    assert a.scope_for_symbol("BTC").account.wallet_quote == btc_cash
    assert a.scope_for_symbol("ETH").account.wallet_quote == eth_cash
    assert a.equity_quote == 300 + btc_cash + eth_cash
    assert a.realized_debt_quote == 0
    released = a.transfer("BTC", -btc_cash, processing_index=a.mark_index).after
    released = released.transfer("ETH", -eth_cash, processing_index=a.mark_index).after
    assert released.unallocated_quote == a.equity_quote
    assert released.equity_quote == a.equity_quote


def test_cross_scope_still_shares_reservations_but_isolated_does_not():
    from tests.simulation.test_hyperliquid_rules import _meta, _rules
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
        HyperliquidCollateralPortfolio,
    )
    from trade_rl.simulation.product_accounts.isolated_event import (
        advance_partitioned_hyperliquid_event,
    )

    meta = _meta()
    meta["universe"] += [
        {"name": "ETH", "szDecimals": 3, "maxLeverage": 20, "marginTableId": 20},
        {"name": "SOL", "szDecimals": 3, "maxLeverage": 20, "marginTableId": 20},
    ]
    rules = _rules(
        meta, symbols=("ETH", "BTC", "SOL"), observed_at_ns=0, valid_until_ns=5 * HOUR
    )
    p = HyperliquidCollateralPolicy(
        rules, DATASET, F(1000), (5, 5, 5), (("BTC", F(400)),)
    )

    def observed(index, stamp):
        values = (
            _row(symbol="ETH", mark=F(100)),
            _row(symbol="BTC", mark=F(1000)),
            _row(symbol="SOL", mark=F(100)),
        )
        return HyperliquidMarketEvent(
            p.dataset_id, rules.digest, "a" * 64, index, stamp, stamp, values, ()
        )

    event = observed(0, HOUR - 3 * MS)
    s = HyperliquidCollateralPortfolio.open(
        p, event, expected_policy_digest=p.digest, expected_event_digest=event.digest
    )
    assert s.scope_for_symbol("ETH") is s.scope_for_symbol("SOL")
    assert s.policy.scope_symbols == (("ETH", "SOL"), ("BTC",))
    s = _reserve(s, "ETH", 20)
    s = _reserve(s, "BTC", 1)
    with pytest.raises(FuturesAdmissionError):
        _reserve(s, "SOL", -11)
    s = _reserve(s, "SOL", -10)
    before = s.digest
    with pytest.raises(FuturesAdmissionError):
        s.transfer("BTC", F(1), processing_index=0)
    assert s.digest == before
    event = observed(1, HOUR - 2 * MS)
    r = advance_partitioned_hyperliquid_event(
        s, event, expected_event_digest=event.digest
    )
    assert tuple(f.symbol for f in r.results[0].fills) == ("ETH", "SOL")
    assert tuple(f.symbol for f in r.results[1].fills) == ("BTC",)
    assert r.after.equity_quote == 1000


def test_simultaneous_isolated_breaches_have_independent_partial_capacity():
    s = _open(all_isolated=True)
    s = _reserve(s, "BTC", 2)
    s = _reserve(s, "ETH", -10)
    s = _advance(s).after
    r = _advance(s, btc=F(700), eth=F(140), btc_capacity=F(1), eth_capacity=F(4))
    assert all(result.liquidation is not None for result in r.results)
    assert r.results[0].liquidation.filled_quantity == -1
    assert r.results[1].liquidation.filled_quantity == 4
    assert r.after.scope_for_symbol("BTC").account.positions[0].quantity == 1
    assert r.after.scope_for_symbol("ETH").account.positions[0].quantity == -6
    assert r.after.unallocated_quote == 300
    assert r.after.equity_quote == 0
    assert r.net_equity_delta_quote == -1000
    assert r.results[0].remaining_capacity == (F(0),)
    assert r.results[1].remaining_capacity == (F(0),)


def test_legacy_order_cannot_be_transplanted_into_isolated_scope():
    s = _open()
    a = s.scope_for_symbol("BTC")
    legacy = replace(a, account=replace(a.account, collateral_scope=None))
    assert legacy.policy_digest != a.policy_digest
    intent = _intent(legacy, 1)
    with pytest.raises(ValueError, match="policy"):
        s.reserve("BTC", intent, price_ceiling=F(1000), fee_rate_ceiling=F(0))


@pytest.mark.parametrize("name", ["BTC", "ETH"])
@pytest.mark.parametrize("eligible_index", [2, 3])
def test_partition_checkpoint_enforces_tape_eligibility(name, eligible_index):
    from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
    )

    policy = _policy()
    tape = HyperliquidEventTape(
        tuple(_market(policy, i, HOUR - (3 - i) * MS) for i in range(3))
    )
    pins = {
        "expected_tape_digest": tape.digest,
        "expected_policy_digest": policy.digest,
    }
    session = HyperliquidCollateralSession.open(tape, policy, **pins)
    scope = session.portfolio.scope_for_symbol(name)
    intent = OrderIntent.create(
        dataset_id=scope.dataset_id,
        target_identity="eligibility-oracle",
        execution_policy_digest=scope.policy_digest,
        symbol_index=scope.account._index(name),
        requested_quantity=1.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=eligible_index,
        expiry_index=None,
        submission_reference_price=float(scope.account.positions[0].mark_price),
        decision_equity=float(scope.account.equity_quote),
        reduce_only=False,
    )
    kwargs = {
        "price_ceiling": scope.account.positions[0].mark_price,
        "fee_rate_ceiling": F(0),
    }
    portfolio = session.portfolio.reserve(name, intent, **kwargs)
    raw = session.payload() | {
        "portfolio": portfolio.payload(),
        "portfolio_digest": portfolio.digest,
    }
    if eligible_index > tape.events[-1].index:
        with pytest.raises(ValueError, match="eligibility outside pinned tape"):
            session.reserve(name, intent, **kwargs)
        with pytest.raises(ValueError, match="eligibility outside pinned tape"):
            HyperliquidCollateralSession.from_payload(
                raw,
                tape=tape,
                policy=policy,
                expected_digest=content_digest(raw),
                **pins,
            )
        with pytest.raises(ValueError, match="eligibility outside pinned tape"):
            replace(session, portfolio=portfolio)
    else:
        normal = session.reserve(name, intent, **kwargs)
        assert (
            HyperliquidCollateralSession.from_payload(
                raw,
                tape=tape,
                policy=policy,
                expected_digest=content_digest(raw),
                **pins,
            )
            == normal
        )
        assert replace(session, portfolio=portfolio) == normal


def _settlement_session(policy, events):
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
    )

    tape = HyperliquidEventTape(tuple(events))
    return HyperliquidCollateralSession.open(
        tape,
        policy,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )


def _session_order(session, name, quantity, *, reduce_only=False):
    scope = session.portfolio.scope_for_symbol(name)
    index = scope.account._index(name)
    intent = _intent(
        scope, quantity, symbol=index, seq=scope.mark_index, reduce_only=reduce_only
    )
    return session.reserve(
        name,
        intent,
        price_ceiling=scope.account.positions[index].mark_price,
        fee_rate_ceiling=F(0),
    )


def test_partition_terminal_partial_capacity_funding_and_exact_global_reward():
    p = _policy()
    events = [
        _market(p, 0, HOUR - 2 * MS),
        _market(p, 1, HOUR - MS),
        _market(
            p,
            2,
            HOUR,
            btc=F(1050),
            eth=F(90),
            btc_capacity=F(1),
            eth_capacity=F(4),
            fee=F(1, 1000),
            rate=F(1, 1000),
        ),
        _market(
            p,
            3,
            HOUR + MS,
            btc=F(1100),
            eth=F(90),
            btc_capacity=F(1),
            eth_capacity=F(6),
            fee=F(1, 1000),
        ),
    ]
    s = _settlement_session(p, events)
    s = _session_order(s, "BTC", 2)
    s = _session_order(s, "ETH", -10)
    s, _ = s.advance()
    s = _session_order(s, "BTC", -1, reduce_only=True)
    s = _session_order(s, "ETH", -1)
    before = s.digest
    cancelled = {
        o.order_id
        for scope in s.portfolio.scopes
        for o in scope.order_book.active_orders
    }
    result = s.settle_terminal(price_buffer_rate=F(1, 5), fee_rate_ceiling=F(1, 1000))
    assert s.digest == before
    assert result.after.at_end and result.after.cash_settled
    assert set(result.steps[0].cancelled_order_ids) == cancelled
    assert len(result.steps[0].submitted_order_ids) == 2
    assert len(result.steps[1].submitted_order_ids) == 2
    assert result.steps[-1].event is None
    assert [x.quantity for x in result.steps[0].event.results[0].fills] == [F(4)]
    assert [x.quantity for x in result.steps[0].event.results[1].fills] == [F(-1)]
    btc = result.after.portfolio.scope_for_symbol("BTC").account
    eth = result.after.portfolio.scope_for_symbol("ETH").account
    # Independent ledger: original allocation + realized price P&L - actual fee
    # +/- hourly funding on remaining inventory, with no internal transfers.
    assert btc.wallet_quote == 400 + 50 + 100 - F(215, 100) - F(105, 100)
    assert eth.wallet_quote == 600 + 100 - F(90, 100) + F(54, 100)
    assert btc.net_collateral_transfers_quote == eth.net_collateral_transfers_quote == 0
    assert result.reward == F(24644, 100000)
    assert (
        sum(row.event.reward for row in result.steps if row.event is not None)
        == result.reward
    )


@pytest.mark.parametrize("all_isolated", [False, True])
def test_partition_terminal_retains_scope_default_without_bailout(all_isolated):
    p = _policy(all_isolated=all_isolated)
    events = [
        _market(p, 0, HOUR - 5 * MS),
        _market(p, 1, HOUR - 4 * MS),
        _market(p, 2, HOUR - 3 * MS, btc=F(700), btc_capacity=F(0)),
        _market(p, 3, HOUR - 2 * MS, btc=F(650), btc_capacity=F(2)),
    ]
    s = _settlement_session(p, events)
    s = _session_order(s, "BTC", 2)
    s, _ = s.advance()
    result = s.settle_terminal(price_buffer_rate=F(1), fee_rate_ceiling=F(0))
    assert result.after.at_end and not result.after.cash_settled
    assert result.after.portfolio.realized_debt_quote == 300
    assert result.after.portfolio.equity_quote == 300
    assert result.reward == -F(7, 10)
    assert result.steps[1].submitted_order_ids == ()
    assert (
        result.steps[1].event.results[-1 if not all_isolated else 0].liquidation.status
        == "default"
    )
    assert result.after.portfolio.scope_for_symbol("ETH").account.wallet_quote == (
        300 if all_isolated else 600
    )
    assert result.after.portfolio.unallocated_quote == (300 if all_isolated else 0)


def test_partition_terminal_fee_refusal_retries_and_receipt_is_pinned():
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        verify_collateral_terminal_settlement,
    )

    p = _policy()
    events = [
        _market(p, 0, HOUR - 5 * MS),
        _market(p, 1, HOUR - 4 * MS),
        _market(p, 2, HOUR - 3 * MS, fee=F(1, 100)),
        _market(p, 3, HOUR - 2 * MS, fee=F(1, 1000)),
    ]
    s = _settlement_session(p, events)
    s = _session_order(s, "BTC", 1)
    s, _ = s.advance()
    r = s.settle_terminal(price_buffer_rate=F(0), fee_rate_ceiling=F(1, 1000))
    first = r.steps[0].event.results[1].fills[0]
    assert (
        first.outcome == "reservation_ceiling"
        and first.quantity == first.fee_quote == 0
    )
    assert r.after.cash_settled and r.reward == -F(1, 1000)
    assert (
        verify_collateral_terminal_settlement(s, r.payload(), expected_digest=r.digest)
        == r
    )
    forged = r.payload() | {"reward": "0"}
    with pytest.raises(ValueError):
        verify_collateral_terminal_settlement(
            s, forged, expected_digest=content_digest(forged)
        )
    # Changing only the future event changes the overall tape pin, never an
    # earlier decision, earlier realized fill or earlier scope state.
    other_events = [*events[:-1], _market(p, 3, HOUR - 2 * MS, btc_capacity=F(0))]
    other = _settlement_session(p, other_events)
    other = _session_order(other, "BTC", 1)
    other, _ = other.advance()
    rr = other.settle_terminal(price_buffer_rate=F(0), fee_rate_ceiling=F(1, 1000))
    assert r.steps[0].payload() == rr.steps[0].payload()
    assert rr.after.at_end and not rr.after.cash_settled
    assert rr.after.portfolio.scope_for_symbol("BTC").account.positions[0].quantity == 1


def test_partition_terminal_at_end_cancels_without_fabricated_fill():
    p = _policy()
    s = _settlement_session(
        p,
        [
            _market(p, 0, HOUR - 3 * MS),
            _market(p, 1, HOUR - 2 * MS),
            _market(p, 2, HOUR - MS, btc_capacity=F(0)),
        ],
    )
    s = _session_order(s, "BTC", 1)
    s, _ = s.advance()
    s = _session_order(s, "BTC", -1, reduce_only=True)
    s, _ = s.advance()
    assert s.at_end and not s.cash_settled
    r = s.settle_terminal(price_buffer_rate=F(0), fee_rate_ceiling=F(0))
    assert len(r.steps) == 1 and r.steps[0].event is None
    assert len(r.steps[0].cancelled_order_ids) == 1
    assert not r.steps[0].submitted_order_ids
    assert r.after.at_end and not r.after.cash_settled and r.reward == 0
    assert r.after.portfolio.scope_for_symbol("BTC").account.positions[0].quantity == 1
    assert not r.after.portfolio.scope_for_symbol("BTC").order_book.active_orders


@pytest.mark.parametrize(
    "buffer, fee", [(F(-1), F(0)), (F(2), F(0)), (F(0), F(-1)), (F(0), F(2)), (0, F(0))]
)
def test_partition_terminal_rejects_invalid_policy(buffer, fee):
    p = _policy()
    s = _settlement_session(p, [_market(p, i, HOUR - (3 - i) * MS) for i in range(3)])
    with pytest.raises(ValueError):
        s.settle_terminal(price_buffer_rate=buffer, fee_rate_ceiling=fee)
