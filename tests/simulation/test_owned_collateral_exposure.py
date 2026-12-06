"""Exact owned-collateral exposure, conversion admission and allocation oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_multi_collateral_tape import _case, _session
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.product_accounts.reservation import FuturesAdmissionError


def _limits(owned=F(4, 5), asset=F(1, 2), combined=F(1)):
    from trade_rl.simulation.product_accounts.collateral_exposure import (
        OwnedCollateralRiskLimits,
    )

    return OwnedCollateralRiskLimits(owned, asset, combined)


def _bind(p, t, limits):
    p = replace(p, owned_collateral_risk=limits)
    return p, MultiCollateralEventTape(
        tuple(replace(e, policy_digest=p.digest) for e in t.events)
    )


def _cursor(limits=None, **kw):
    p, t = _case(**kw)
    return _session(*_bind(p, t, limits or _limits()))


def _allocation(lots=(F(1, 10), F(1)), max_lots=1024):
    from trade_rl.simulation.stateful.multi_collateral_allocation import (
        CollateralAllocationConfig,
    )

    return CollateralAllocationConfig(lots, max_lots)


def test_full_owned_marks_not_haircuts_and_no_netting():
    s = _cursor()
    e = s.policy.owned_collateral_risk.exposure(s.state)
    assert e.equity_quote == 500 and e.owned_asset_notionals == (F(200), F(200))
    assert (
        e.owned_gross_quote == 400
        and e.derivative_gross_quote == 0
        and e.combined_gross_quote == 400
    )
    assert not e.breaches
    assert s.state.margin.equity_quote == 330
    assert e.payload()["owned_gross_quote"] == "400"
    assert s.policy.payload()["schema"] == "local_multi_collateral_event_policy_v4"
    with pytest.raises(ValueError):
        _limits(owned=F(1, 2), asset=F(3, 4))
    with pytest.raises(ValueError):
        _limits(asset=0.5)


def test_actual_derivative_fill_combines_owned_and_signed_derivative_gross():
    for q in (2, -2):
        s = _cursor()
        s = s.reserve(
            _intent(s.state, q, tif=TimeInForce.IOC),
            price_ceiling=F(100),
            fee_rate_ceiling=F(0),
        )
        end, r = s.advance()
        assert (
            r.fills[0].outcome == "hard_risk"
            and r.fills[0].quantity == 0
            and r.fills[0].fee_quote == 0
        )
        assert (
            r.remaining_capacity == (F(16),)
            and end.state.account.positions[0].quantity == 0
        )
        assert not end.state.order_book.active_orders
    s = _cursor()
    s = s.reserve(
        _intent(s.state, 1, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    end, r = s.advance()
    assert r.fills[0].quantity == 1
    # Funding at the same event can move an admitted position past its cap.
    assert (
        end.policy.owned_collateral_risk.exposure(end.state).combined_gross_quote == 500
    )
    assert (
        "combined_gross"
        in end.policy.owned_collateral_risk.exposure(end.state).breaches
    )
    s = end.reserve(
        _intent(end.state, -1, seq=1, reduce_only=True, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    _, r = s.advance()
    assert r.fills[0].quantity == -1


def test_actual_purchase_fee_cap_and_sale_even_when_breached():
    s = _cursor(_limits(owned=F(9, 10), asset=F(1, 2), combined=F(2)))
    # 0.5 BTC adds 50 marked value, but fee lowers equity to 499.5.
    with pytest.raises(FuturesAdmissionError) as error:
        s.convert("BTC", F(1, 2))
    assert error.value.code == "hard_risk"
    a, r = s.convert("BTC", F(2, 5))
    assert r.fee_quote == F(2, 5)
    assert a.state.account.collateral.quantities == (F(12, 5), F(200))
    assert a.state.account.equity_quote == F(2498, 5)
    s = _cursor(_limits(owned=F(1, 2), asset=F(1, 4), combined=F(1)))
    assert s.policy.owned_collateral_risk.exposure(s.state).breaches
    a, _ = s.convert("BTC", F(-1))
    assert a.state.account.collateral.quantities == (F(1), F(200))
    with pytest.raises(FuturesAdmissionError):
        a.convert("EUR", F(1))


def test_explicit_allocation_sells_first_then_buys_maximum_feasible_lots():
    from trade_rl.simulation.stateful.multi_collateral_allocation import (
        allocate_collateral,
        verify_collateral_allocation,
    )

    s = _cursor(_limits(owned=F(9, 10), asset=F(1, 2), combined=F(2)))
    cfg = _allocation()
    before = s.digest
    r = allocate_collateral(s, (F(1, 2), F(1, 5)), config=cfg)
    # Targets use opening equity 500. Sell 100 EUR then try +0.5 BTC;
    # fee causes 250 > 0.5*498.5, so largest admitted lot is +0.4 BTC.
    assert tuple((c.asset, c.quantity_units) for c in r.conversions) == (
        ("EUR", F(-100)),
        ("BTC", F(2, 5)),
    )
    assert r.target_units == (F(5, 2), F(100)) and r.remaining_units == (F(1, 10), F(0))
    assert r.after.state.account.equity_quote == F(
        2493, 5
    ) and r.after.state.account.wallet_quote == F(793, 5)
    assert r.after.state.account.collateral.quantities == (F(12, 5), F(100))
    assert r.after.state.account.collateral.used_capacity_units == (F(2, 5), F(100))
    assert (
        r.reward == -F(7, 2500) and not r.after_exposure.breaches and s.digest == before
    )
    assert (
        verify_collateral_allocation(
            s, r.payload(), config=cfg, expected_digest=r.digest
        )
        == r
    )
    bad = r.payload() | {"reward": "0"}
    with pytest.raises(ValueError):
        verify_collateral_allocation(
            s, bad, config=cfg, expected_digest=content_digest(bad)
        )
    assert allocate_collateral(r.after, (None, None), config=cfg).after == r.after


def test_capacity_limit_lot_bound_no_future_or_pending_side_effects():
    from trade_rl.simulation.stateful.multi_collateral_allocation import (
        allocate_collateral,
    )

    s = _cursor(_limits(owned=F(9, 10), asset=F(1, 2), combined=F(2)))
    cfg = _allocation()
    a, _ = s.convert("EUR", F(-150))
    r = allocate_collateral(a, (None, F(0)), config=cfg)
    assert r.after.state.account.collateral.quantities == (F(2), F(0))
    assert r.after.state.account.collateral.used_capacity_units == (F(0), F(200))
    r = allocate_collateral(r.after, (None, F(1, 10)), config=cfg)
    assert r.conversions == () and r.remaining_units[1] > 0
    with pytest.raises(ValueError, match="bound"):
        allocate_collateral(s, (None, F(0)), config=_allocation(max_lots=1))
    pending = s.reserve(
        _intent(s.state, 1, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    with pytest.raises(ValueError, match="pending"):
        allocate_collateral(pending, (None, F(0)), config=cfg)
    other = _cursor(s.policy.owned_collateral_risk, third_btc=F(500))
    x = allocate_collateral(s, (F(1, 2), F(1, 5)), config=cfg)
    y = allocate_collateral(other, (F(1, 2), F(1, 5)), config=cfg)
    assert x.after.state == y.after.state and x.conversions == y.conversions


def test_published_policy_identity_and_allocation_replay(tmp_path):
    from tests.evaluation.test_multi_collateral_dataset import _inputs, _open, _rebind
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.multi_collateral_dataset import (
        multi_collateral_tape_provenance,
    )
    from trade_rl.simulation.stateful.multi_collateral_allocation import (
        allocate_collateral,
        verify_collateral_allocation,
    )

    d, p, t = _inputs(affordable_ioc=True)
    new, nt = _bind(p, t, _limits(owned=F(9, 10), asset=F(1, 2), combined=F(2)))
    changed = d.with_content_identity(multi_collateral_tape_provenance(nt, new))
    assert changed.dataset_id != d.dataset_id
    new, nt = _rebind(new, nt, changed.dataset_id)
    a = publish_market_dataset_artifact(tmp_path / "dataset", changed)
    s = _open(a, new, nt)
    r = allocate_collateral(s, (None, F(1, 5)), config=_allocation())
    assert r.after.published_dataset_artifact_digest == a.artifact_digest
    assert (
        verify_collateral_allocation(
            s, r.payload(), config=_allocation(), expected_digest=r.digest
        )
        == r
    )
    legacy, lt = _bind(new, nt, None)
    with pytest.raises(ValueError, match="provenance"):
        _open(a, legacy, lt)


def test_next_observed_mark_and_fee_rechecked_before_fill():
    from trade_rl.simulation.product_accounts.collateral_event import (
        verify_multi_collateral_event,
    )

    p, t = _case(fee=F(1, 1000))
    # Initial gross 400, one 100-contract notional at mark fits exactly;
    # actual fee .1 makes combined cap fail, without committing cash/capacity.
    p, t = _bind(p, t, _limits(owned=F(9, 10), asset=F(1, 2), combined=F(1)))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 1, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(1, 1000),
    )
    end, r = s.advance()
    assert r.fills[0].outcome == "hard_risk" and r.fills[0].fee_quote == 0
    assert r.remaining_capacity == (F(16),) and end.state.account.equity_quote == 500
    assert r.owned_collateral_exposure == p.owned_collateral_risk.exposure(end.state)
    assert r.payload()["schema"] == "local_multi_collateral_owned_risk_event_receipt_v1"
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
    bad = r.payload()
    bad["owned_collateral_exposure"]["owned_gross_quote"] = "0"
    with pytest.raises(ValueError):
        verify_multi_collateral_event(
            s.state,
            p,
            t.events[1],
            bad,
            expected_policy_digest=p.digest,
            expected_event_digest=t.event_digests[1],
            expected_digest=content_digest(bad),
        )
    # Same decision row, changed next collateral mark: per-asset cap blocks a
    # derivative entry even though the full native margin account admits it.
    p, t = _case()
    p, t = _bind(p, t, _limits(owned=F(1), asset=F(1, 2), combined=F(2)))
    es = list(t.events)
    o = es[1].collateral
    es[1] = replace(
        es[1],
        collateral=replace(
            o,
            prices=(
                replace(
                    o.prices[0], mark_quote=F(200), buy_quote=F(200), sell_quote=F(200)
                ),
                o.prices[1],
            ),
        ),
    )
    t = MultiCollateralEventTape(tuple(es))
    s = _session(p, t)
    s = s.reserve(
        _intent(s.state, 1, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    end, r = s.advance()
    assert r.fills[0].outcome == "hard_risk" and r.remaining_capacity == (F(16),)
    assert r.owned_collateral_exposure.breaches == ("owned_asset:BTC",)
    assert end.state.account.equity_quote == 700


def test_cash_limited_buy_search_and_explicit_end_sale():
    from trade_rl.simulation.stateful.multi_collateral_allocation import (
        allocate_collateral,
    )

    s = _cursor(_limits(owned=F(2), asset=F(1), combined=F(3)))
    r = allocate_collateral(s, (F(1), None), config=_allocation())
    # Capacity 2 BTC and target 5 BTC; cash 100 can buy at most 0.9 at 101/unit.
    assert tuple(c.quantity_units for c in r.conversions) == (F(9, 10),)
    assert r.after.state.account.wallet_quote == F(91, 10)
    assert r.refusals == (("BTC", "initial_margin"),)
    assert r.remaining_units == (F(21, 10), F(0))
    end = s
    while not end.at_end:
        end, _ = end.advance()
    with pytest.raises(ValueError, match="end"):
        allocate_collateral(end, (F(1), None), config=_allocation())
    flat = allocate_collateral(end, (F(0), F(0)), config=_allocation())
    assert flat.after.cash_settled and flat.after.state.account.equity_quote == 496


def test_negative_equity_can_sell_without_new_purchases():
    from trade_rl.simulation.stateful.multi_collateral_allocation import (
        allocate_collateral,
    )

    s = _cursor(
        _limits(owned=F(2), asset=F(1), combined=F(10)),
        third_mark=F(1),
        last_capacity=F(0),
    )
    s = s.reserve(
        _intent(s.state, 16, tif=TimeInForce.IOC),
        price_ceiling=F(100),
        fee_rate_ceiling=F(0),
    )
    s, _ = s.advance()
    s, _ = s.advance()
    assert s.state.account.equity_quote < 0 and s.policy.owned_collateral_risk.exposure(
        s.state
    ).breaches == ("nonpositive_equity",)
    with pytest.raises(ValueError, match="positive economic equity"):
        allocate_collateral(s, (F(1, 2), None), config=_allocation())
    result = allocate_collateral(s, (F(0), F(0)), config=_allocation())
    assert result.after.state.account.collateral.quantities == (F(0), F(0))
    assert result.after.state.account.positions == s.state.account.positions
    assert result.after.state.account.equity_quote == s.state.account.equity_quote - 4
    assert result.after_exposure.breaches == ("nonpositive_equity",)
