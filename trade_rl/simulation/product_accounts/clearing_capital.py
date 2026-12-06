"""Finite in-kind/cash clearing capital transfers between native accounts.

A caller supplies two actual registered accounts. No borrowing, external
deposit, valuation-only subsidy, trade, or new monetary ledger is created.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import ZERO, amount, symbol
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.credit_clearing import CreditClearingPair
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount
from trade_rl.simulation.product_accounts.liquidation_clearing import (
    FuturesClearingPair,
)
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

CapitalAccount = FuturesMarginAccount | CreditOrderAccount


def require_idle_capital(state: CapitalAccount, *, empty: bool = False) -> None:
    """A reserve is debt-free and unencumbered; a retired member is empty."""
    if type(state) not in (FuturesMarginAccount, CreditOrderAccount):
        raise ValueError("reserve capital requires native account")
    if state.order_book.active_orders or state.reservations:
        raise ValueError("reserve capital requires no pending orders")
    if type(state) is FuturesMarginAccount:
        a = state.account
        if (
            a.wallet_quote < ZERO
            or any(p.quantity for p in a.positions)
            or (a.collateral is not None and any(a.collateral.quantities))
        ):
            raise ValueError("reserve capital requires flat debt-free cash inventory")
        if empty and a.wallet_quote != ZERO:
            raise ValueError("retirement requires empty reserve/account")
    elif type(state) is CreditOrderAccount:
        a_credit = state.credit.account
        if any(b.debt for b in a_credit.balances):
            raise ValueError("reserve capital requires debt-free credit inventory")
        if empty and any(b.free for b in a_credit.balances):
            raise ValueError("retirement requires empty reserve/account")
    else:
        raise ValueError("reserve capital requires native account")


@dataclass(frozen=True, slots=True)
class ClearingCapitalTransfer:
    before_pair_digest: str
    source_id: str
    recipient_id: str
    asset: str
    units: Fraction
    marked_value_quote: Fraction
    source_after: CapitalAccount
    recipient_after: CapitalAccount

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_capital_transfer_v1",
            "before_pair_digest": self.before_pair_digest,
            "source_id": self.source_id,
            "recipient_id": self.recipient_id,
            "asset": self.asset,
            "units": str(self.units),
            "marked_value_quote": str(self.marked_value_quote),
            "source_after_digest": self.source_after.digest,
            "recipient_after_digest": self.recipient_after.digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def transfer_clearing_capital(
    pair: FuturesClearingPair | CreditClearingPair,
    asset: str,
    units: Fraction,
    *,
    expected_pair_digest: str,
) -> ClearingCapitalTransfer:
    """Move exact existing capital, not a debt payment, at one observed clock."""
    symbol(asset)
    amount(units, "clearing capital units", positive=True)
    _pin(expected_pair_digest, "capital pair")
    if (
        type(pair) not in (FuturesClearingPair, CreditClearingPair)
        or pair.digest != expected_pair_digest
    ):
        raise ValueError("clearing capital pair differs")
    source_after: CapitalAccount
    recipient_after: CapitalAccount
    if isinstance(pair, FuturesClearingPair):
        source, recipient = pair.counterparty, pair.user
        require_idle_capital(source)
        a, b = source.account, recipient.account
        if asset != a.quote_currency:
            raise ValueError("futures capital requires the settlement currency")
        if units > a.wallet_quote:
            raise ValueError("capital transfer exceeds available reserve cash")
        if b.wallet_quote < ZERO or recipient.margin.maintenance_breached:
            raise ValueError(
                "capital recipient must be debt-free and not maintenance breached"
            )
        source_after = replace(source, account=a._apply_external_clearing_cash(-units))
        recipient_after = replace(
            recipient, account=b._apply_external_clearing_cash(units)
        )
        if not recipient_after.margin.can_increase:
            raise ValueError("capital recipient remains inadmissible")
        aa, bb = source_after.account, recipient_after.account
        if (
            aa.wallet_quote != a.wallet_quote - units
            or bb.wallet_quote != b.wallet_quote + units
            or aa.equity_quote != a.equity_quote - units
            or bb.equity_quote != b.equity_quote + units
            or aa.net_external_clearing_quote != a.net_external_clearing_quote - units
            or bb.net_external_clearing_quote != b.net_external_clearing_quote + units
            or aa.external_clearing_operations != a.external_clearing_operations + 1
            or bb.external_clearing_operations != b.external_clearing_operations + 1
            or aa.positions != a.positions
            or bb.positions != b.positions
            or aa.initial_capital_quote != a.initial_capital_quote
            or bb.initial_capital_quote != b.initial_capital_quote
            or aa.fees_quote != a.fees_quote
            or bb.fees_quote != b.fees_quote
            or aa.funding_pnl_quote != a.funding_pnl_quote
            or bb.funding_pnl_quote != b.funding_pnl_quote
        ):
            raise ValueError("futures capital transfer does not reconcile")
        value = units
        source_id, recipient_id = pair.counterparty_id, pair.user_id
    else:
        source_credit, recipient_credit = pair.fund, pair.debtor
        require_idle_capital(source_credit)
        require_idle_capital(recipient_credit)
        a_credit, b_credit = (
            source_credit.credit.account,
            recipient_credit.credit.account,
        )
        from_balance, to_balance = a_credit.balance(asset), b_credit.balance(asset)
        if units > from_balance.free:
            raise ValueError("capital transfer exceeds available reserve units")
        donor = a_credit._replace(
            a_credit._index(asset),
            replace(from_balance, free=from_balance.free - units),
        )
        receiver = b_credit._replace(
            b_credit._index(asset), replace(to_balance, free=to_balance.free + units)
        )
        source_after = replace(
            source_credit, credit=replace(source_credit.credit, account=donor)
        )
        recipient_after = replace(
            recipient_credit, credit=replace(recipient_credit.credit, account=receiver)
        )
        value = amount(
            units * from_balance.mark_price_quote,
            "marked capital transfer",
            positive=True,
        )
        if (
            donor.equity_quote != a_credit.equity_quote - value
            or receiver.equity_quote != b_credit.equity_quote + value
            or donor.liability_value_quote != ZERO
            or receiver.liability_value_quote != ZERO
            or donor.fees_quote != a_credit.fees_quote
            or receiver.fees_quote != b_credit.fees_quote
        ):
            raise ValueError("credit capital transfer does not reconcile")
        source_id, recipient_id = pair.fund_id, pair.debtor_id
    require_idle_capital(source_after)
    return ClearingCapitalTransfer(
        expected_pair_digest,
        source_id,
        recipient_id,
        asset,
        units,
        value,
        source_after,
        recipient_after,
    )
