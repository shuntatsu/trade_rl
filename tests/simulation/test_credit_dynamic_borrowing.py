"""Exact observed lending bounds, direction gates and causal credit events."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_event import DAY, _event, _row, _state
from tests.simulation.test_credit_reservation import _fill, _open, _reserve
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.credit_event import (
    CreditMarketEvent,
    advance_credit_event,
    verify_credit_event,
)
from trade_rl.simulation.product_accounts.credit_margin import (
    CreditAdmissionError,
    CreditLimitPolicy,
    CreditMarginAccount,
)
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def _terms(index=0, *, caps=(1000, 10, 20), buy=(True, True), sell=(True, True)):
    from trade_rl.simulation.product_accounts.credit_borrowing import (
        CreditBorrowingObservation,
    )

    return CreditBorrowingObservation(
        index, "e" * 64, ("USDT", "AAA", "BBB"), tuple(F(q) for q in caps), buy, sell
    )


def _dynamic(terms=None):
    old = _open()
    policy = replace(old.credit.policy, dynamic_borrowing=True)
    credit = CreditMarginAccount.open(
        old.credit.account, policy=policy, borrowing=terms or _terms()
    )
    return CreditOrderAccount.open(credit, dataset_id=old.dataset_id)


def _observed(s, index, **kw):
    return s.mark(
        (F(100), F(50)), processing_index=index, borrowing=_terms(index, **kw)
    )


def _tape(*, next_caps=(1000, 10, 20), next_buy=(True, True), next_sell=(True, True)):
    state = _state(_dynamic())
    events = tuple(
        _event(
            state,
            index=i,
            timestamp_ns=(i + 1) * DAY,
            available_at_ns=(i + 1) * DAY,
            rows=(_row("AAA", 100, capacity=F(20)), _row("BBB", 50, capacity=F(20))),
            borrowing=_terms(
                i,
                caps=next_caps if i == 1 else (1000, 10, 20),
                buy=next_buy if i == 1 else (True, True),
                sell=next_sell if i == 1 else (True, True),
            ),
        )
        for i in range(5)
    )
    return CreditEventTape(events), state.policy, state.account.credit.policy


def test_dynamic_admission_checks_shared_quote_and_blocked_direction():
    s = _dynamic(_terms(caps=(200, 10, 20), buy=(True, False), sell=(False, True)))
    with pytest.raises(CreditAdmissionError):
        _reserve(s, -1, auto_borrow=True)
    # Buy with existing cash remains allowed even when its financing is blocked.
    a = _reserve(s, 5, symbol_index=1, price=F(50), auto_borrow=True)
    assert a.snapshot.cash_only_units == (250, 0, 0)
    a = _reserve(a, 9, auto_borrow=True)
    assert a.snapshot.prospective_borrow_units == (150, 0, 0)
    assert a.credit.account == s.credit.account
    with pytest.raises(CreditAdmissionError):
        _reserve(s, 13, auto_borrow=True)
    with pytest.raises(CreditAdmissionError):
        _reserve(s, 21, symbol_index=1, price=F(50), auto_borrow=True)
    with pytest.raises(CreditAdmissionError):
        s.borrow("USDT", F(1))
    with pytest.raises(CreditAdmissionError):
        s.credit.trade("AAA", F(-1), F(100), F(0), auto_borrow=True)


def test_new_observation_shrinks_ioc_and_charges_only_admitted_fill():
    s = _reserve(_dynamic(), -8, auto_borrow=True, tif=TimeInForce.IOC)
    before = s.digest
    state = _state(s)
    event = _event(state, borrowing=_terms(1, caps=(1000, 3, 20)))
    result = advance_credit_event(state, event, expected_event_digest=event.digest)
    (fill,) = result.fills
    assert fill.filled_quantity == -3
    assert result.after.account.credit.account.balance("AAA").principal == 3
    assert result.remaining_capacity == (7, 10)
    assert result.interest_units == (0, 0, 0)
    assert not result.after.account.order_book.active_orders
    assert s.digest == before
    assert (
        verify_credit_event(
            state,
            event,
            result.payload(),
            expected_event_digest=event.digest,
            expected_digest=result.digest,
        ).digest
        == result.digest
    )


def test_cap_reduction_preserves_existing_debt_and_allows_repayment():
    s = _reserve(_dynamic(), -5, auto_borrow=True)
    s = _fill(_observed(s, 1), F(-5))
    state = _state(s)
    event = _event(
        state,
        borrowing=_terms(2, caps=(0, 0, 0), buy=(False, False), sell=(False, False)),
    )
    r = advance_credit_event(state, event, expected_event_digest=event.digest)
    a = r.after.account
    assert a.credit.account.balance("AAA").principal == 5
    assert a.credit.within_limits and r.liquidation is None
    assert a.credit.borrow_headroom_units == (0, 0, 0)
    with pytest.raises(CreditAdmissionError):
        _reserve(a, -1, auto_borrow=True)
    a = _reserve(a, 5, auto_borrow=True, auto_repay=True)
    a = _fill(
        _observed(a, 3, caps=(0, 0, 0), buy=(False, False), sell=(False, False)), F(5)
    )
    assert (
        a.credit.account.balance("AAA").debt == 0
        and a.credit.account.equity_quote == 1000
    )


def test_dynamic_mark_and_restore_require_native_pinned_observation():
    s = _dynamic()
    with pytest.raises(ValueError):
        s.mark((F(100), F(50)), processing_index=1)
    with pytest.raises(ValueError):
        s.mark((F(100), F(50)), processing_index=1, borrowing=_terms(2))
    with pytest.raises(ValueError):
        _open().mark((F(100), F(50)), processing_index=1, borrowing=_terms(1))
    restored = CreditOrderAccount.from_payload(
        s.payload(), expected_digest=s.digest, expected_policy_digest=s.policy_digest
    )
    assert restored == s and restored.credit.borrowing == _terms()
    assert (
        CreditLimitPolicy.from_payload(
            s.credit.policy.payload(), expected_digest=s.credit.policy.digest
        )
        == s.credit.policy
    )
    assert (
        CreditMarketEvent.from_payload(
            _tape()[0].events[1].payload(), expected_digest=_tape()[0].events[1].digest
        )
        == _tape()[0].events[1]
    )
    tape, policy, limits = _tape()
    assert (
        CreditEventTape.from_payload(tape.payload(), expected_digest=tape.digest)
        == tape
    )
    with pytest.raises(ValueError):
        CreditEventTape(
            (tape.events[0], replace(tape.events[1], borrowing=None), *tape.events[2:])
        )
    with pytest.raises(ValueError):
        tape.open_flat(
            policy=policy,
            limits=replace(limits, dynamic_borrowing=False),
            initial_quote=F(1000),
            expected_tape_digest=tape.digest,
            expected_policy_digest=policy.digest,
        )


def test_direction_changes_are_causal_and_gym_observes_current_headroom_only():
    from tests.strategies.rl.test_credit_gym import _env
    from trade_rl.strategies.rl.credit_env import (
        ACCOUNT_FIELDS,
        ASSET_FIELDS,
        DYNAMIC_ACCOUNT_FIELDS,
        DYNAMIC_ASSET_FIELDS,
    )

    t, p, limits = _tape(next_sell=(False, True))
    other, p2, l2 = _tape()
    env = _env(t, p, limits)
    twin = _env(other, p2, l2)
    obs, _ = env.reset()
    obs2, _ = twin.reset()
    import numpy as np

    np.testing.assert_array_equal(obs, obs2)
    assert env.environment_digest != twin.environment_digest
    assert env.observation_space.contains(obs)
    start = len(ASSET_FIELDS) * 2 + len(ACCOUNT_FIELDS)
    assert tuple(obs[start : start + len(DYNAMIC_ASSET_FIELDS)]) == (10, 10, 1, 1)
    assert tuple(obs[-len(DYNAMIC_ACCOUNT_FIELDS) :]) == (1, 1)
    obs, _, _, _, info = env.step([1, 0])
    assert env.state.account.credit.account.balance("AAA").debt == 0
    assert obs[start + 3] == 0
    assert (
        info["step_receipt"]["transitions"][0]["event"]["fills"][0]["outcome"]
        == "unaffordable"
    )
    twin.step([1, 0])
    assert twin.state.account.credit.account.balance("AAA").debt == 5


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("cap", [0, 1, 2, 3, 4, 5, 8, 20, 100, 300, 500, 1000])
@pytest.mark.parametrize("allowed", [True, False])
def test_affordable_ioc_lots_match_independent_fraction_oracle(side, cap, allowed):
    # At submission, both directions are financeable. At execution, exact
    # gross debt ceilings and the side's observed permission may change.
    # Use adverse fees and a common static debt/equity ceiling in the oracle.
    q = 12 if side > 0 else -8
    fee_rate = F(1, 100)
    s = _reserve(
        _dynamic(),
        q,
        fee=fee_rate,
        auto_borrow=True,
        auto_repay=True,
        tif=TimeInForce.IOC,
    )
    s = _observed(
        s,
        1,
        caps=(cap, 10, 20) if side > 0 else (1000, cap, 20),
        buy=(allowed, True) if side > 0 else (True, True),
        sell=(allowed, True) if side < 0 else (True, True),
    )
    before = s.digest
    valid = []
    for lots in range(1, abs(q) + 1):
        fee = lots * 100 * fee_rate
        quote_loan = max(F(0), lots * 100 + fee - 1000) if side > 0 else F(0)
        base_loan = F(lots) if side < 0 else F(0)
        liability = quote_loan + base_loan * 100
        equity = 1000 - fee
        if (
            (allowed or not liability)
            and quote_loan <= min(1000, cap if side > 0 else 1000)
            and base_loan <= min(10, cap if side < 0 else 10)
            and liability <= equity
        ):
            valid.append((lots, fee, quote_loan, base_loan))
    expected = max(valid, default=(0, F(0), F(0), F(0)))
    r = s.fill_available(
        s.order_book.active_orders[0].order_id,
        price=F(100),
        fee_rate=fee_rate,
        lot_size=F(1),
        max_executable_quantity=F(20),
        processing_index=1,
    )
    assert r.filled_quantity == side * expected[0]
    assert r.fee_quote == expected[1]
    assert r.after.credit.account.balance("USDT").debt == expected[2]
    assert r.after.credit.account.balance("AAA").debt == expected[3]
    assert r.after.credit.account.equity_quote == 1000 - expected[1]
    assert not r.after.order_book.active_orders and s.digest == before


def test_gtc_stale_reservation_waits_without_inventing_funds():
    s = _reserve(_dynamic(), -8, auto_borrow=True)
    s = _observed(s, 1, caps=(1000, 3, 20))
    assert not s.snapshot.can_admit
    order = s.order_book.active_orders[0]
    r = s.fill_available(
        order.order_id,
        price=F(100),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(3),
        processing_index=1,
    )
    assert r.outcome == "unaffordable" and r.after == s
    restored = _observed(s, 2)
    r = restored.fill_available(
        order.order_id,
        price=F(100),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(3),
        processing_index=2,
    )
    assert r.filled_quantity == -3
    assert r.after.snapshot.prospective_borrow_units == (0, 5, 0)
    assert r.after.credit.account.balance("AAA").principal == 3
    assert r.after.cancel(
        order.order_id, processing_index=2
    ).snapshot.prospective_borrow_units == (0, 0, 0)


def test_interest_uses_previous_rate_and_consumes_current_headroom():
    s = _reserve(_dynamic(), -5, auto_borrow=True)
    s = _fill(_observed(s, 1), F(-5))
    before = _state(s, rates=(F(0), F(365, 10), F(0)))
    e = _event(
        before,
        borrowing=_terms(2, caps=(1000, F(11, 2), 20)),
        rates=(F(0), F(99), F(0)),
    )
    r = advance_credit_event(before, e, expected_event_digest=e.digest)
    assert r.interest_units == (0, F(1, 2), 0)
    assert r.after.account.credit.account.balance("AAA").debt == F(11, 2)
    assert r.after.account.credit.borrow_headroom_units[1] == 0
    assert r.liquidation is None
    with pytest.raises(CreditAdmissionError):
        _reserve(r.after.account, -1, auto_borrow=True)


def test_observation_decoder_rejects_malformed_and_stale_resealed_terms():
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.simulation.product_accounts.credit_borrowing import (
        CreditBorrowingObservation,
    )

    o = _terms()
    for changed in (
        {"buy_borrow_allowed": [1, True]},
        {"max_debt_units": ["1", "-1", "2"]},
        {"assets": ["USDT", "AAA", "AAA"]},
        {"source_digest": "0" * 64},
        {"index": True},
    ):
        raw = o.payload() | changed
        with pytest.raises(ValueError):
            CreditBorrowingObservation.from_payload(
                raw, expected_digest=content_digest(raw)
            )
    s = _dynamic()
    raw = s.payload()
    credit = raw["credit"]
    credit["borrowing"] = _terms(1).payload()
    credit["borrowing_digest"] = _terms(1).digest
    raw["credit_digest"] = content_digest(credit)
    with pytest.raises(ValueError, match="current mark"):
        CreditOrderAccount.from_payload(
            raw,
            expected_digest=content_digest(raw),
            expected_policy_digest=s.policy_digest,
        )


def test_dynamic_observation_cannot_override_static_cap_or_maintenance():
    s = _dynamic(_terms(caps=(10000, 1000, 1000)))
    assert s.credit.borrow_headroom_units == (1000, 10, 20)
    with pytest.raises(CreditAdmissionError):
        _reserve(s, -11, auto_borrow=True)
    s = _reserve(s, -5, auto_borrow=True)
    s = _fill(_observed(s, 1), F(-5))
    state = _state(s)
    e = _event(
        state,
        rows=(_row("AAA", 250, capacity=F(2)), _row("BBB", 50)),
        borrowing=_terms(2, caps=(0, 0, 0), buy=(False, False), sell=(False, False)),
    )
    r = advance_credit_event(state, e, expected_event_digest=e.digest)
    assert r.liquidation is not None and r.liquidation.filled_quantity == 2
    assert r.after.account.credit.account.balance("AAA").debt == 3
    assert r.after.account.credit.borrowing == e.borrowing


def test_dynamic_seed_event_samples_use_same_credit_ledger():
    from tests.strategies.rl.test_credit_gym import _env, _risk_config
    from trade_rl.evaluation.experiments.credit_study_samples import (
        credit_event_rewards,
    )
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    tape, policy, limits = _tape(next_caps=(1000, 3, 20))
    config = _risk_config()
    env = _env(tape, policy, limits, config)
    actions = iter(([1, 0], [0, 0], [0, 0]))
    r = replay_credit_actor(env, lambda _: next(actions), require_settled=True)
    assert (
        credit_event_rewards(r, tape=tape, policy=policy, limits=limits, config=config)
        == (F(0),) * 4
    )
    assert r.final_equity_quote == config.initial_quote
