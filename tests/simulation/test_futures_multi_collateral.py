"""Synthetic exact multi-collateral valuations and single settlement ledger."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.liquidation import (
    LiquidationRule,
    liquidate_futures,
)
from trade_rl.simulation.product_accounts.reservation import (
    FuturesAdmissionError,
    FuturesMarginAccount,
)

DATASET = "d" * 64


def _policy():
    from trade_rl.simulation.product_accounts.collateral import (
        CollateralAssetRule,
        CollateralPolicy,
    )

    return CollateralPolicy(
        DATASET,
        "USDC",
        "a" * 64,
        (
            CollateralAssetRule("BTC", F(2), F(1, 2), F(3, 4), F(1)),
            CollateralAssetRule("EUR", F(200), F(9, 10), F(1), F(200)),
        ),
    )


def _observation(p, index=0, *, btc=F(100), eur=F(1), cap=F(2), fee=F(1, 100)):
    from trade_rl.simulation.product_accounts.collateral import (
        CollateralMarketObservation,
        CollateralPrice,
    )

    return CollateralMarketObservation(
        p.digest,
        DATASET,
        index,
        "b" * 64,
        (
            CollateralPrice("BTC", btc, btc, btc, cap, fee),
            CollateralPrice("EUR", eur, eur, eur, F(200), fee),
        ),
    )


def _open(*, cash=F(100)):
    from trade_rl.simulation.product_accounts.collateral import CollateralInventory

    p = _policy()
    o = _observation(p)
    c = CollateralInventory.open(
        p, o, expected_policy_digest=p.digest, expected_observation_digest=o.digest
    )
    a = FuturesAccount.open(
        "USDC",
        cash,
        (LinearContract("X", F(1), F(5), F(5), F(1, 10)),),
        (F(100),),
        collateral=c,
    )
    return FuturesMarginAccount.open(a, dataset_id=DATASET)


def _mark(s, index, *, mark=F(100), **kwargs):
    o = _observation(s.account.collateral.policy, index, **kwargs)
    return s.mark(
        (mark,),
        processing_index=index,
        collateral_observation=o,
        expected_collateral_digest=o.digest,
    )


def _reserve(s, q, *, fee=F(0), reduce=False):
    order = _intent(s, q, seq=s.mark_index, reduce_only=reduce)
    return s.reserve(
        order, price_ceiling=s.account.positions[0].mark_price, fee_rate_ceiling=fee
    )


def _fill(s, q, price=F(100), fee=F(0)):
    return s.fill(
        s.order_book.active_orders[0].order_id,
        quantity=float(q),
        price=price,
        fee_quote=fee,
        processing_index=s.mark_index,
    )


def test_marked_equity_and_two_margin_valuations_are_not_cash():
    s = _open()
    a = s.account
    assert (
        a.wallet_quote == 100
        and a.equity_quote == 500
        and a.initial_capital_quote == 500
    )
    assert a.collateral.market_value_quote == 400
    assert s.margin.equity_quote == 330
    assert s.margin.maintenance_equity == 375
    assert a.realized_pnl_quote == a.unrealized_pnl_quote == 0
    s = _reserve(s, 16)
    assert s.margin.reserved_initial_quote == 320
    with pytest.raises(FuturesAdmissionError):
        _reserve(_open(), 17)
    marked = _mark(s, 1, btc=F(60), eur=F(9, 10))
    assert marked.account.wallet_quote == 100
    assert marked.account.equity_quote == 400
    assert marked.margin.equity_quote == 292
    assert marked.margin.initial_deficit_quote == 28
    with pytest.raises(FuturesAdmissionError):
        _fill(marked, 16)


def test_conversion_preserves_exact_value_and_enforces_capacity():
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
        verify_collateral_conversion,
    )

    s = _open()
    r = convert_collateral(s, "BTC", F(-1), processing_index=0)
    assert r.quantity_units == -1 and r.fee_quote == 1
    assert r.after.account.wallet_quote == 199
    assert r.after.account.collateral.quantities == (F(1), F(200))
    assert r.after.account.equity_quote == 499
    assert r.after.margin.equity_quote == 429
    assert r.after.account.initial_capital_quote == 500
    assert verify_collateral_conversion(s, r.payload(), expected_digest=r.digest) == r
    r2 = convert_collateral(r.after, "BTC", F(-1), processing_index=0)
    assert r2.after.account.wallet_quote == 298
    assert r2.after.account.equity_quote == 498
    with pytest.raises(ValueError):
        convert_collateral(r2.after, "BTC", F(1), processing_index=0)
    with pytest.raises(ValueError):
        convert_collateral(s, "BTC", F(-3), processing_index=0)
    with pytest.raises(FuturesAdmissionError):
        convert_collateral(s, "BTC", F(1), processing_index=0)
    r3 = convert_collateral(_mark(r2.after, 1), "BTC", F(1), processing_index=1)
    assert r3.after.account.wallet_quote == 197 and r3.after.account.equity_quote == 497
    assert r3.after.account.collateral.quantities == (F(1), F(200))
    assert s.account.wallet_quote == 100


def test_quote_debt_not_erased_by_collateral_and_explicit_sale():
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )

    s = _reserve(_open(), 16)
    s = _fill(_mark(s, 1), 16)
    s = _mark(s, 2, mark=F(70), btc=F(50))
    assert s.account.equity_quote == -80
    assert s.margin.maintenance_breached
    rule = LiquidationRule("X", "USDC", F(1), F(0), F(0), "c" * 64, DATASET, 0, 0, 10)
    r = liquidate_futures(
        s,
        rule,
        processing_index=2,
        execution_price=F(70),
        max_executable_quantity=F(16),
    )
    assert r.status == "default" and r.residual_debt_quote == 380
    assert r.after.account.collateral.quantities == (F(2), F(200))
    assert r.after.account.wallet_quote == -380
    converted = convert_collateral(r.after, "BTC", F(-2), processing_index=2)
    assert converted.after.account.wallet_quote == -281
    assert converted.after.account.equity_quote == -81
    assert r.after.account.equity_quote == -80


def test_mark_pin_and_restore_rejects_mixed_observation():
    s = _open()
    p = s.account.collateral.policy
    with pytest.raises(ValueError):
        s.mark((F(100),), processing_index=1)
    o = _observation(p, 2)
    with pytest.raises(ValueError):
        s.mark(
            (F(100),),
            processing_index=1,
            collateral_observation=o,
            expected_collateral_digest=o.digest,
        )
    with pytest.raises(ValueError):
        s.mark(
            (F(100),),
            processing_index=2,
            collateral_observation=o,
            expected_collateral_digest="f" * 64,
        )
    state = _mark(s, 1, eur=F(2))
    assert (
        FuturesMarginAccount.from_payload(state.payload(), expected_digest=state.digest)
        == state
    )
    bad = state.payload()
    a = bad["account"]
    a["collateral"]["observation"] = a["collateral"]["initial_observation"]
    a["collateral"]["observation_digest"] = content_digest(
        a["collateral"]["observation"]
    )
    a["collateral_digest"] = content_digest(a["collateral"])
    with pytest.raises(ValueError, match="index"):
        FuturesMarginAccount.from_payload(bad, expected_digest=content_digest(bad))


def test_legacy_and_standard_hyperliquid_are_not_multi_collateral_modes():
    from tests.simulation.test_hyperliquid_local_account import _state

    legacy = _state()
    assert legacy.account.collateral is None
    assert legacy.account.equity_quote == legacy.margin.equity_quote
    a = replace(legacy.account, collateral=_open().account.collateral)
    with pytest.raises(ValueError, match="Hyperliquid"):
        replace(legacy, account=a)


def test_liquidation_uses_maintenance_collateral_not_initial_or_market_equity():
    s = _fill(_mark(_reserve(_open(), 16), 1), 16)
    # Initial deficit alone is not liquidation; at 87 the higher maintenance
    # credit still covers the maintenance requirement of 139.2.
    healthy = _mark(s, 2, mark=F(87))
    assert healthy.margin.initial_deficit_quote > 0
    assert healthy.margin.maintenance_equity == 167
    assert not healthy.margin.maintenance_breached
    rule = LiquidationRule("X", "USDC", F(1), F(0), F(0), "c" * 64, DATASET, 0, 0, 10)
    with pytest.raises(ValueError, match="maintenance breach"):
        liquidate_futures(
            healthy,
            rule,
            processing_index=2,
            execution_price=F(87),
            max_executable_quantity=F(16),
        )
    breached = _mark(s, 2, mark=F(84))
    assert breached.margin.maintenance_equity == 119
    assert breached.margin.maintenance_breached
    result = liquidate_futures(
        breached,
        rule,
        processing_index=2,
        execution_price=F(84),
        max_executable_quantity=F(16),
    )
    assert result.closed_quantity == -2 and result.status == "restored"
    assert result.after.margin.maintenance_equity == 119
    assert result.after.margin.maintenance_quote == F(588, 5)
    assert result.after.account.collateral == breached.account.collateral


@pytest.mark.parametrize(
    "asset,initial,mark,cap,ratio,maint",
    [
        ("BTC", F(2), F(100), F(1), F(1, 2), F(3, 4)),
        ("EUR", F(200), F(1), F(200), F(9, 10), F(1)),
    ],
)
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("fee", [F(0), F(1, 100), F(1, 10)])
@pytest.mark.parametrize("slippage", [F(0), F(1, 20)])
def test_conversion_matches_independent_exact_cash_and_credit_oracle(
    asset, initial, mark, cap, ratio, maint, side, fee, slippage
):
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )

    s = _open(cash=F(1000))
    p = s.account.collateral.policy
    o = _observation(p, 1, fee=fee)
    o = replace(
        o,
        prices=tuple(
            replace(
                row,
                buy_quote=row.mark_quote * (1 + slippage),
                sell_quote=row.mark_quote * (1 - slippage),
            )
            for row in o.prices
        ),
    )
    s = s.mark(
        (F(100),),
        processing_index=1,
        collateral_observation=o,
        expected_collateral_digest=o.digest,
    )
    q = F(side) * (F(1, 2) if asset == "BTC" else F(50))
    result = convert_collateral(s, asset, q, processing_index=1)
    px = mark * (1 + side * slippage)
    cost = abs(q * px) * fee
    assert result.fee_quote == cost
    assert result.execution_price_quote == px
    assert result.after.account.wallet_quote == 1000 - q * px - cost
    assert (
        result.after.account.equity_quote
        == s.account.equity_quote + q * (mark - px) - cost
    )
    change = min(initial + q, cap) - min(initial, cap)
    assert (
        result.after.margin.equity_quote
        == s.margin.equity_quote - q * px - cost + change * mark * ratio
    )
    assert (
        result.after.margin.maintenance_equity
        == s.margin.maintenance_equity - q * px - cost + change * mark * maint
    )
    assert result.after.account.initial_capital_quote == 1400
    assert s.account.wallet_quote == 1000


def test_pristine_open_and_resealed_initial_conversion_cash_refused():
    from trade_rl.simulation.product_accounts.collateral import CollateralInventory
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )

    s = _open()
    converted = convert_collateral(s, "BTC", F(-1), processing_index=0).after
    a = converted.account
    with pytest.raises(ValueError, match="pristine"):
        FuturesAccount.open(
            "USDC",
            F(100),
            tuple(p.contract for p in a.positions),
            tuple(p.mark_price for p in a.positions),
            collateral=a.collateral,
        )
    payload = a.collateral.payload() | {"gross_conversion_cash_quote": "10000"}
    with pytest.raises(ValueError, match="reconcile"):
        CollateralInventory.from_payload(
            payload, expected_digest=content_digest(payload)
        )


def test_zero_quote_open_and_future_conversion_cannot_invent_cash():
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )

    s = _open(cash=F(0))
    assert s.account.wallet_quote == 0 and s.account.initial_capital_quote == 400
    with pytest.raises(FuturesAdmissionError):
        convert_collateral(s, "BTC", F(1), processing_index=0)
    a = convert_collateral(s, "BTC", F(-1), processing_index=0).after
    assert a.account.wallet_quote == 99
    assert a.account.equity_quote == 399
    assert a.account.initial_capital_quote == 400


def test_tampered_conversion_and_native_policy_refuse():
    from trade_rl.simulation.product_accounts.collateral import CollateralPolicy
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
        verify_collateral_conversion,
    )

    s = _open()
    r = convert_collateral(s, "EUR", F(-10), processing_index=0)
    payload = r.payload() | {"fee_quote": "0"}
    with pytest.raises(ValueError):
        verify_collateral_conversion(
            s, payload, expected_digest=content_digest(payload)
        )
    with pytest.raises(ValueError):
        verify_collateral_conversion(r.after, r.payload(), expected_digest=r.digest)
    p = s.account.collateral.policy
    assert CollateralPolicy.from_payload(p.payload(), expected_digest=p.digest) == p
    for invalid in (
        {"initial_ratio": F(1), "maintenance_ratio": F(1, 2)},
        {"initial_units": F(-1)},
        {"max_eligible_units": F(-1)},
        {"initial_ratio": 0.5},
        {"asset": "USDC"},
    ):
        with pytest.raises(ValueError):
            replace(p, assets=(replace(p.assets[0], **invalid), p.assets[1]))
    old = replace(s, account=replace(s.account, collateral=None))
    assert old.policy_digest != s.policy_digest
    with pytest.raises(ValueError, match="policy"):
        s.reserve(_intent(old, 1), price_ceiling=F(100), fee_rate_ceiling=F(0))


def test_positive_economic_equity_does_not_hide_quote_debt_or_residual_inventory():
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )

    s = _fill(_mark(_reserve(_open(), 16), 1), 16)
    s = _mark(s, 2, mark=F(80))
    rule = LiquidationRule("X", "USDC", F(1), F(0), F(0), "c" * 64, DATASET, 0, 0, 10)
    r = liquidate_futures(
        s,
        rule,
        processing_index=2,
        execution_price=F(70),
        max_executable_quantity=F(16),
    )
    assert r.status == "default" and r.residual_debt_quote == 380
    assert r.after.account.equity_quote == 20 and not r.after.cash_settled
    a = convert_collateral(r.after, "BTC", F(-2), processing_index=2).after
    assert a.account.wallet_quote == -182 and not a.cash_settled
    b = convert_collateral(a, "EUR", F(-200), processing_index=2).after
    assert b.account.wallet_quote == b.account.equity_quote == 16
    assert b.cash_settled
    assert b.account.collateral.conversion_fees_quote == 4
    assert r.after.account.collateral.quantities == (F(2), F(200))


def test_scoped_and_multi_collateral_modes_cannot_be_combined():
    a = _open().account
    for scope in ("cross", "isolated"):
        with pytest.raises(ValueError, match="mutually exclusive"):
            replace(a, collateral_scope=scope)
    with pytest.raises(ValueError, match="currency"):
        replace(a, quote_currency="USDT")


def test_collateral_purchase_cannot_consume_reserved_margin():
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )

    s = _reserve(_open(cash=F(1000)), 58, fee=F(1, 100))
    # The 1160 initial and 58 fee reserve leave 12 of initial credit.
    assert s.margin.available_quote == 12
    before = s.digest
    with pytest.raises(FuturesAdmissionError):
        convert_collateral(s, "BTC", F(1), processing_index=0)
    assert s.digest == before
