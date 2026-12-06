"""Exact parent risk admission over independently collateralized native scopes."""

from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_event import MS
from tests.simulation.test_hyperliquid_isolated import (
    _advance,
    _market,
    _open,
    _policy,
    _reserve,
)
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.risk.pretrade import PreTradeRiskConfig
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.event import HyperliquidFillLimits
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.isolated_event import (
    advance_partitioned_hyperliquid_event,
    verify_partitioned_hyperliquid_event,
)
from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
    HyperliquidCollateralSession,
)


def _ioc(portfolio, name, quantity, *, fee=F(0), reduce=False):
    scope = portfolio.scope_for_symbol(name)
    i = scope.account._index(name)
    order = _intent(
        scope,
        quantity,
        symbol=i,
        seq=scope.mark_index,
        reduce_only=reduce,
        tif=TimeInForce.IOC,
    )
    return portfolio.reserve(
        name,
        order,
        price_ceiling=scope.account.positions[i].mark_price,
        fee_rate_ceiling=fee,
    )


def _risk_advance(s, *, limits=None, **kw):
    e = _market(s.policy, s.mark_index + 1, s.mark_time_ns + MS, **kw)
    limits = HyperliquidFillLimits(F(1), F(1)) if limits is None else limits
    return advance_partitioned_hyperliquid_event(
        s, e, expected_event_digest=e.digest, fill_limits=limits
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_parent_gross_counts_both_sides_and_prior_actual_fills(side):
    s = _ioc(_open(), "ETH", side * 6)
    s = _ioc(s, "BTC", -side * F(3, 5))
    r = _risk_advance(s)
    assert r.results[0].fills[0].outcome == "filled"
    assert r.results[1].fills[0].outcome == "hard_risk"
    assert r.after.scope_for_symbol("ETH").account.positions[0].quantity == side * 6
    assert r.after.scope_for_symbol("BTC").account.positions[0].quantity == 0
    assert r.results[1].remaining_capacity == (F(10),)
    assert r.after.equity_quote == 1000
    assert r.after.scope_for_symbol("BTC").account.wallet_quote == 400
    assert r.after.scope_for_symbol("ETH").account.wallet_quote == 600
    assert not any(x.order_book.active_orders for x in r.after.scopes)


def test_later_scope_current_mark_loss_is_known_before_first_scope_fill():
    s = _advance(_reserve(_open(), "BTC", -F(1, 2))).after
    s = _ioc(s, "ETH", 4)
    r = _risk_advance(s, btc=F(1200))
    # Current equity 900, short notional 600. An additional ETH 400 would
    # breach 1x. Stale BTC mark/equity would incorrectly admit it.
    assert r.results[0].fills[0].outcome == "hard_risk"
    assert r.after.equity_quote == 900
    assert r.after.scope_for_symbol("BTC").account.positions[0].quantity == -F(1, 2)
    assert r.after.scope_for_symbol("ETH").account.positions[0].quantity == 0
    assert r.reward == -F(1, 10)


def test_fee_reduces_actual_parent_headroom_and_symbol_limit():
    s = _ioc(_open(), "ETH", 10, fee=F(1, 1000))
    r = _risk_advance(s, fee=F(1, 1000))
    assert r.results[0].fills[0].outcome == "hard_risk"
    assert r.after.equity_quote == 1000
    assert r.results[0].remaining_capacity == (F(10),)
    s = _ioc(_open(), "ETH", 6)
    r = _risk_advance(s, limits=HyperliquidFillLimits(F(2), F(1, 2)))
    assert r.results[0].fills[0].outcome == "hard_risk"


def test_risk_bound_ioc_exact_pin_and_legacy_unchanged():
    s = _ioc(_open(), "ETH", 3)
    e = _market(s.policy, 1, HOUR - 2 * MS)
    limits = HyperliquidFillLimits(F(1), F(1))
    r = advance_partitioned_hyperliquid_event(
        s, e, expected_event_digest=e.digest, fill_limits=limits
    )
    assert r.payload()["fill_limits"] == limits.payload()
    assert (
        verify_partitioned_hyperliquid_event(
            s,
            e,
            r.payload(),
            expected_event_digest=e.digest,
            expected_digest=r.digest,
            fill_limits=limits,
        )
        == r
    )
    with pytest.raises(ValueError):
        verify_partitioned_hyperliquid_event(
            s, e, r.payload(), expected_event_digest=e.digest, expected_digest=r.digest
        )
    with pytest.raises(ValueError):
        advance_partitioned_hyperliquid_event(
            s, e, expected_event_digest=e.digest, fill_limits=True
        )
    with pytest.raises(ValueError, match="IOC"):
        _risk_advance(_reserve(_open(), "ETH", 1))
    legacy = advance_partitioned_hyperliquid_event(s, e, expected_event_digest=e.digest)
    assert (
        legacy.payload()["schema"] == "hyperliquid_local_partitioned_event_receipt_v1"
    )
    assert "fill_limits" not in legacy.payload()
    assert legacy.after == r.after


def test_genuine_reduce_only_allowed_during_parent_breach_and_unallocated_counts():
    s = _advance(_reserve(_open(), "BTC", 1)).after
    s = _ioc(s, "BTC", -F(1, 2), reduce=True)
    r = _risk_advance(s, limits=HyperliquidFillLimits(F(0), F(0)))
    assert r.results[1].fills[0].quantity == -F(1, 2)
    s = _ioc(_open(all_isolated=True), "BTC", F(4, 5))
    r = _risk_advance(s)
    assert r.results[0].fills[0].quantity == F(4, 5)
    assert r.after.unallocated_quote == 300 and r.after.equity_quote == 1000


def _session(*, all_isolated=False, changes=None):
    p = _policy(all_isolated=all_isolated)
    es = [_market(p, i, HOUR - (3 - i) * MS) for i in range(4)]
    if changes:
        for i, kw in changes.items():
            es[i] = _market(p, i, HOUR - (3 - i) * MS, **kw)
    tape = HyperliquidEventTape(tuple(es))
    return HyperliquidCollateralSession.open(
        tape, p, expected_tape_digest=tape.digest, expected_policy_digest=p.digest
    )


def _config(*, gross=1.0, cap=1.0, fee=F(0)):
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidPartitionWeightConfig,
    )

    return HyperliquidPartitionWeightConfig(
        PreTradeRiskConfig(max_gross=gross, max_abs_weight=cap, max_turnover=None),
        F(1, 10),
        fee,
    )


def test_global_weight_targets_use_parent_equity_not_scope_equity():
    s = _session()
    c = _config()
    r = s.step_weights((0.5, -0.5), config=c, drawdown=F(0))
    assert r.target_quantities == (F(1, 2), F(-5))
    assert r.approved_weights == (0.5, -0.5)
    assert tuple(
        r.after.portfolio.scope_for_symbol(name).account.positions[0].quantity
        for name in ("BTC", "ETH")
    ) == (F(1, 2), F(-5))
    assert r.after.portfolio.equity_quote == 1000
    hold = r.after.step_weights((None, None), config=c, drawdown=F(0))
    assert hold.effective_holds == (0, 1) and not hold.submitted_order_ids
    assert hold.after.portfolio.equity_quote == 1000
    stop = r.after.step_weights((None, None), config=c, drawdown=F(1, 5))
    assert stop.target_quantities == (F(0), F(0))
    assert stop.effective_holds == ()
    assert all(
        not p.quantity
        for child in stop.after.portfolio.scopes
        for p in child.account.positions
    )


def test_weight_projection_never_uses_other_scope_as_margin():
    s = _session(all_isolated=True)
    r = s.step_weights((3.0, 0.0), config=_config(gross=3.0, cap=3.0), drawdown=F(0))
    assert r.target_quantities == (F(3), F(0))
    assert r.refused_orders == ((0, "initial_margin"),)
    assert r.after.portfolio.unallocated_quote == 300
    assert r.after.portfolio.scope_for_symbol("BTC").account.wallet_quote == 400


def test_weight_receipt_replay_and_future_prefix_invariance():
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        verify_partition_weight_step,
    )

    s = _session()
    c = _config()
    a = s.step_weights((0.5, -0.5), config=c, drawdown=F(0))
    b = _session(changes={3: {"btc": F(500)}}).step_weights(
        (0.5, -0.5), config=c, drawdown=F(0)
    )
    assert a.target_quantities == b.target_quantities
    assert a.submitted_order_ids == b.submitted_order_ids
    assert a.event == b.event
    assert (
        verify_partition_weight_step(s, a.payload(), config=c, expected_digest=a.digest)
        == a
    )
    bad = a.payload() | {"reward": "1"}
    with pytest.raises(ValueError):
        verify_partition_weight_step(
            s, bad, config=c, expected_digest=content_digest(bad)
        )
    with pytest.raises(ValueError):
        s.step_weights((True, None), config=c, drawdown=F(0))
    with pytest.raises(ValueError):
        s.step_weights((None, None), config=c, drawdown=F(2))


def test_prior_scope_funding_is_included_in_later_fill_limit():
    s = _advance(_reserve(_open(), "ETH", 5)).after
    s = _advance(s).after
    s = _ioc(s, "BTC", F(1, 2))
    r = _risk_advance(s, rate=F(1, 1000))
    assert r.results[0].after.account.funding_pnl_quote == -F(1, 2)
    assert r.results[1].fills[0].outcome == "hard_risk"
    assert r.results[1].partition_fill_context.outside_equity_quote == F(1199, 2)
    assert r.after.equity_quote == F(1999, 2)
    assert r.after.scope_for_symbol("BTC").account.wallet_quote == 400


def test_actual_execution_spread_reduces_parent_equity():
    from dataclasses import replace

    s = _open()
    scope = s.scope_for_symbol("ETH")
    s = s.reserve(
        "ETH",
        _intent(scope, 10, tif=TimeInForce.IOC),
        price_ceiling=F(110),
        fee_rate_ceiling=F(0),
    )
    e = _market(s.policy, 1, HOUR - 2 * MS)
    e = replace(e, rows=(e.rows[0], replace(e.rows[1], buy_price=F(101))))
    r = advance_partitioned_hyperliquid_event(
        s,
        e,
        expected_event_digest=e.digest,
        fill_limits=HyperliquidFillLimits(F(1), F(1)),
    )
    assert r.results[0].fills[0].outcome == "hard_risk"
    assert r.results[0].fills[0].quantity == 0
    assert r.after.equity_quote == 1000
    assert r.results[0].remaining_capacity == (F(10),)


def test_nonpositive_parent_can_reduce_solvent_scope_without_forging_equity():
    from dataclasses import replace

    s = _session(
        changes={
            2: {"btc": F(500), "btc_capacity": F(0)},
            3: {"btc": F(500), "btc_capacity": F(0)},
        }
    )
    s = replace(s, portfolio=_reserve(_reserve(s.portfolio, "BTC", 2), "ETH", -5))
    s, _ = s.advance()
    s, _ = s.advance()
    assert s.portfolio.equity_quote == 0
    assert s.portfolio.scope_for_symbol("BTC").account.equity_quote == -600
    r = s.step_weights((None, None), config=_config(), drawdown=F(1))
    assert r.target_quantities == (F(0), F(0))
    assert r.refused_orders == ((0, "nonpositive_scope_equity"),)
    assert r.event.results[0].fills[0].quantity == 5
    assert r.after.portfolio.scope_for_symbol("ETH").account.wallet_quote == 600
    assert r.after.portfolio.scope_for_symbol("BTC").account.positions[0].quantity == 2
    assert r.after.portfolio.equity_quote == 0
    assert not r.after.cash_settled


def test_flat_scope_debt_reduces_parent_risk_headroom_without_netting_wallets():
    s = _advance(_reserve(_open(), "BTC", 2)).after
    s = _advance(s, btc=F(700)).after
    assert s.realized_debt_quote == 200
    s = _ioc(s, "ETH", 5)
    r = _risk_advance(s, btc=F(700))
    assert r.results[0].fills[0].outcome == "hard_risk"
    assert r.after.realized_debt_quote == 200
    assert r.after.equity_quote == 400
    assert r.after.scope_for_symbol("ETH").account.wallet_quote == 600


def test_same_scope_second_symbol_checks_first_fill_and_other_scope():
    # Global rule order differs from the scope processing order.
    from tests.simulation.test_hyperliquid_event import _row
    from tests.simulation.test_hyperliquid_local_account import DATASET
    from tests.simulation.test_hyperliquid_rules import _meta, _rules
    from trade_rl.simulation.product_accounts.event import HyperliquidMarketEvent
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
        HyperliquidCollateralPortfolio,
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

    def event(index):
        stamp = HOUR - (3 - index) * MS
        return HyperliquidMarketEvent(
            DATASET,
            rules.digest,
            "a" * 64,
            index,
            stamp,
            stamp,
            (
                _row(symbol="ETH", mark=F(100), fee=F(0)),
                _row(symbol="BTC", fee=F(0)),
                _row(symbol="SOL", mark=F(100), fee=F(0)),
            ),
            (),
        )

    e = event(0)
    s = HyperliquidCollateralPortfolio.open(
        p, e, expected_policy_digest=p.digest, expected_event_digest=e.digest
    )
    s = _ioc(_ioc(_ioc(s, "ETH", 6), "SOL", -6), "BTC", F(2, 5))
    e = event(1)
    r = advance_partitioned_hyperliquid_event(
        s,
        e,
        expected_event_digest=e.digest,
        fill_limits=HyperliquidFillLimits(F(1), F(1)),
    )
    assert [x.outcome for x in r.results[0].fills] == ["filled", "hard_risk"]
    assert r.results[1].fills[0].quantity == F(2, 5)
    assert r.after.equity_quote == 1000
    assert (
        sum(abs(q.mark_notional) for s in r.after.scopes for q in s.account.positions)
        == 1000
    )
