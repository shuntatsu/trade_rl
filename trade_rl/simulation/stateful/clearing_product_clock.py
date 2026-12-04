"""Pinned native credit and owned-collateral clocks for clearing batches.

No new accounting, orders, automatic sales, or borrowing. Each clock binds
one registered account to its existing policy and consecutive market tape.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import ZERO, amount, symbol
from trade_rl.simulation.product_accounts.binance_interest import (
    HOUR_NS,
    INTEREST_QUANTUM,
)
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralEventPolicy,
    MultiCollateralEventResult,
    MultiCollateralMarketEvent,
    advance_multi_collateral_event,
)
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventPolicy,
    CreditEventResult,
    CreditEventState,
    CreditMarketEvent,
    advance_credit_event,
)
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount


@dataclass(frozen=True, slots=True)
class CreditClearingClock:
    account_id: str
    policy: CreditEventPolicy
    tape: CreditEventTape

    def __post_init__(self) -> None:
        symbol(self.account_id)
        if (
            type(self.policy) is not CreditEventPolicy
            or type(self.tape) is not CreditEventTape
        ):
            raise ValueError("credit clearing requires native policy and tape")
        self.tape.require_policy(self.policy)

    def payload(self) -> dict[str, object]:
        return {
            "kind": "credit",
            "account_id": self.account_id,
            "policy_digest": self.policy.digest,
            "tape_digest": self.tape.digest,
        }

    def at(self, index: int) -> CreditMarketEvent:
        offset = index - self.tape.events[0].index
        if not 0 <= offset < len(self.tape.events):
            raise ValueError("clearing clock reached end of pinned credit tape")
        return self.tape.events[offset]

    def require_current(self, state: CreditOrderAccount) -> CreditMarketEvent:
        self.policy.validate_account(state)
        event = self.at(state.mark_index)
        if (
            event.dataset_id != state.dataset_id
            or tuple((r.asset, r.mark_price) for r in event.rows)
            != tuple(
                (b.asset, b.mark_price_quote) for b in state.credit.account.balances[1:]
            )
            or state.credit.borrowing != event.borrowing
        ):
            raise ValueError("credit clearing current observation differs")
        if self.policy.binance_hourly_interest:
            CreditEventState(
                state,
                self.policy,
                event.timestamp_ns,
                event.next_annual_rates,
                event.hourly_interest_rates,
            )
        return event


@dataclass(frozen=True, slots=True)
class MultiCollateralClearingClock:
    account_id: str
    policy: MultiCollateralEventPolicy
    tape: MultiCollateralEventTape

    def __post_init__(self) -> None:
        symbol(self.account_id)
        if (
            type(self.policy) is not MultiCollateralEventPolicy
            or type(self.tape) is not MultiCollateralEventTape
        ):
            raise ValueError(
                "multi-collateral clearing requires native policy and tape"
            )
        self.tape.require_policy(
            self.policy,
            expected_policy_digest=self.policy.digest,
            expected_tape_digest=self.tape.digest,
        )

    def payload(self) -> dict[str, object]:
        return {
            "kind": "multi_collateral",
            "account_id": self.account_id,
            "policy_digest": self.policy.digest,
            "tape_digest": self.tape.digest,
        }

    def at(self, index: int) -> MultiCollateralMarketEvent:
        offset = index - self.tape.events[0].index
        if not 0 <= offset < len(self.tape.events):
            raise ValueError("clearing clock reached end of pinned collateral tape")
        return self.tape.events[offset]

    def require_current(
        self, state: FuturesMarginAccount
    ) -> MultiCollateralMarketEvent:
        self.policy.require_state(state)
        event = self.at(state.mark_index)
        inv = state.account.collateral
        assert inv is not None
        if (
            inv.observation != event.collateral
            or tuple((r.symbol, r.mark_price) for r in event.rows)
            != tuple((p.contract.symbol, p.mark_price) for p in state.account.positions)
            or state.funded_symbols != event.funded_symbols
        ):
            raise ValueError("multi-collateral clearing current observation differs")
        if (
            self.tape.events[0].index
            <= inv.initial_observation.index
            <= state.mark_index
            and inv.initial_observation
            != self.at(inv.initial_observation.index).collateral
        ):
            raise ValueError("multi-collateral clearing initial observation differs")
        return event


ProductClock = CreditClearingClock | MultiCollateralClearingClock
ProductEvent = CreditMarketEvent | MultiCollateralMarketEvent
ProductEventResult = CreditEventResult | MultiCollateralEventResult


def common_market(events: tuple[ProductEvent, ...]) -> dict[str, Fraction]:
    """One observed execution capacity per asset/contract, never a sum."""
    first = events[0]
    market: dict[str, object] = {}
    collateral: dict[str, object] = {}
    capacity: dict[str, Fraction] = {}
    rates: dict[str, Fraction] = {}
    hourly_mode = (
        isinstance(first, CreditMarketEvent) and first.hourly_interest_rates is not None
    )
    for event in events:
        if type(event) is not type(first) or (
            event.dataset_id,
            event.index,
            event.timestamp_ns,
        ) != (first.dataset_id, first.index, first.timestamp_ns):
            raise ValueError("product clearing tape alignment differs")
        if isinstance(event, CreditMarketEvent):
            if hourly_mode != (event.hourly_interest_rates is not None):
                raise ValueError("shared credit hourly interest mode differs")
            observed_rates = (
                event.next_annual_rates
                if event.hourly_interest_rates is None
                else event.hourly_interest_rates
            )
            for row, rate in zip(event.rows, observed_rates[1:], strict=True):
                if (
                    market.setdefault(row.asset, row) != row
                    or rates.setdefault(row.asset, rate) != rate
                ):
                    raise ValueError("shared credit market observation differs")
                capacity[row.asset] = row.executable_quantity
            if rates.setdefault("$QUOTE", observed_rates[0]) != observed_rates[0]:
                raise ValueError("shared credit quote rate differs")
        else:
            for price in event.collateral.prices:
                if collateral.setdefault(price.asset, price) != price:
                    raise ValueError("shared collateral conversion observation differs")
            for r in event.rows:
                if market.setdefault(r.symbol, r) != r:
                    raise ValueError("shared futures market observation differs")
                capacity[r.symbol] = r.executable_contracts
    return capacity


@dataclass(frozen=True, slots=True)
class ProductClockReceipt:
    next_index: int
    timestamp_ns: int
    member_events: tuple[tuple[str, str, ProductEventResult], ...]
    remaining_capacity: tuple[tuple[str, Fraction], ...]
    mark_delta_quote: Fraction
    interest_delta_quote: Fraction
    funding_delta_quote: Fraction
    execution_delta_quote: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_clearing_product_clock_receipt_v1",
            "next_index": self.next_index,
            "timestamp_ns": self.timestamp_ns,
            "members": [
                {
                    "account_id": key,
                    "observed_event_digest": observed,
                    "event_receipt": r.payload(),
                }
                for key, observed, r in self.member_events
            ],
            "remaining_capacity": [[key, str(q)] for key, q in self.remaining_capacity],
            "mark_delta_quote": str(self.mark_delta_quote),
            "interest_delta_quote": str(self.interest_delta_quote),
            "funding_delta_quote": str(self.funding_delta_quote),
            "execution_delta_quote": str(self.execution_delta_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def advance_credit_clock(
    clock: CreditClearingClock,
    state: CreditOrderAccount,
    event: CreditMarketEvent,
    capacity: dict[str, Fraction],
) -> tuple[CreditEventResult, Fraction, Fraction, Fraction]:
    current = clock.require_current(state)
    if (
        event != clock.at(state.mark_index + 1)
        or state.order_book.active_orders
        or state.reservations
    ):
        raise ValueError(
            "credit clearing requires pinned next row without pending orders"
        )
    for row in event.rows:
        if (
            row.asset not in capacity
            or amount(capacity[row.asset], "shared credit capacity", nonnegative=True)
            > row.executable_quantity
        ):
            raise ValueError("shared credit capacity exceeds observed event")
    clipped = replace(
        event,
        rows=tuple(
            replace(r, executable_quantity=capacity[r.asset]) for r in event.rows
        ),
    )
    before = CreditEventState(
        state,
        clock.policy,
        current.timestamp_ns,
        current.next_annual_rates,
        current.hourly_interest_rates,
    )
    r = advance_credit_event(before, clipped, expected_event_digest=clipped.digest)
    balances = state.credit.account.balances
    marks = (balances[0].mark_price_quote, *(row.mark_price for row in event.rows))
    mark = sum(
        (
            (b.free - b.debt) * (m - b.mark_price_quote)
            for b, m in zip(balances, marks, strict=True)
        ),
        ZERO,
    )
    if event.hourly_interest_rates is None:
        charges = tuple(
            b.principal * rate * r.elapsed_years
            for b, rate in zip(balances, current.next_annual_rates, strict=True)
        )
    else:
        charges = tuple(
            -(-b.principal * rate // INTEREST_QUANTUM) * INTEREST_QUANTUM
            if event.timestamp_ns % HOUR_NS == 0
            else ZERO
            for b, rate in zip(balances, event.hourly_interest_rates, strict=True)
        )
    if r.interest_units != charges or r.fills or r.expired_order_ids:
        raise ValueError("credit clearing unexpected interest or ordinary order")
    interest = -sum((q * m for q, m in zip(charges, marks, strict=True)), ZERO)
    leg = r.liquidation
    execution = ZERO
    asset = None
    if leg is not None:
        rule = next(
            rule for rule in clock.policy.rules if rule.digest == leg.rule_digest
        )
        asset = rule.asset
        row = next(row for row in event.rows if row.asset == asset)
        execution = (
            leg.filled_quantity * (row.mark_price - leg.price)
            - leg.execution_fee_quote
            - leg.liquidation_fee_quote
        )
    remaining_by_asset = {}
    for row, remaining in zip(clipped.rows, r.remaining_capacity, strict=True):
        consumed = (
            abs(leg.filled_quantity) if leg is not None and row.asset == asset else ZERO
        )
        if remaining != capacity[row.asset] - consumed or remaining < ZERO:
            raise ValueError("credit clearing shared capacity differs")
        remaining_by_asset[row.asset] = remaining
    if (
        r.net_equity_delta_quote != mark + interest + execution
        or r.after.account.credit.account.equity_quote
        - state.credit.account.equity_quote
        != mark + interest + execution
    ):
        raise ValueError("credit clearing financial components do not reconcile")
    clock.require_current(r.after.account)
    capacity.update(remaining_by_asset)
    return r, mark, interest, execution


def advance_multi_clock(
    clock: MultiCollateralClearingClock,
    state: FuturesMarginAccount,
    event: MultiCollateralMarketEvent,
    capacity: dict[str, Fraction],
) -> tuple[MultiCollateralEventResult, Fraction, Fraction, Fraction]:
    clock.require_current(state)
    if (
        event != clock.at(state.mark_index + 1)
        or state.order_book.active_orders
        or state.reservations
    ):
        raise ValueError(
            "multi-collateral clearing requires pinned next row without pending orders"
        )
    for row in event.rows:
        if (
            row.symbol not in capacity
            or amount(capacity[row.symbol], "shared futures capacity", nonnegative=True)
            > row.executable_contracts
        ):
            raise ValueError("shared futures capacity exceeds observed event")
    clipped = replace(
        event,
        rows=tuple(
            replace(row, executable_contracts=capacity[row.symbol])
            for row in event.rows
        ),
    )
    r = advance_multi_collateral_event(
        state,
        clock.policy,
        clipped,
        expected_policy_digest=clock.policy.digest,
        expected_event_digest=clipped.digest,
    )
    a, b = state.account, r.after.account
    inv = a.collateral
    out = b.collateral
    assert inv is not None and out is not None
    mark = sum(
        (
            p.quantity * p.contract.multiplier * (row.mark_price - p.mark_price)
            for p, row in zip(a.positions, event.rows, strict=True)
        ),
        ZERO,
    )
    mark += sum(
        (
            q * (new.mark_quote - old.mark_quote)
            for q, old, new in zip(
                inv.quantities,
                inv.observation.prices,
                event.collateral.prices,
                strict=True,
            )
        ),
        ZERO,
    )
    funding = -sum(
        (
            p.quantity
            * p.contract.multiplier
            * row.funding_price_quote
            * row.funding_rate
            for p, row in zip(a.positions, event.rows, strict=True)
            if row.funding_price_quote is not None
        ),
        ZERO,
    )
    execution = ZERO
    leg = r.liquidation
    name = None
    if leg is not None:
        rule = next(
            rule
            for rule in clock.policy.liquidation_rules
            if rule.digest == leg.policy_digest
        )
        name = rule.symbol
        pos = a.positions[a._index(name)]
        row = next(row for row in event.rows if row.symbol == name)
        execution = (
            leg.closed_quantity
            * pos.contract.multiplier
            * (row.mark_price - leg.execution_price)
            - leg.execution_fee_quote
            - leg.liquidation_fee_quote
        )
    remaining_by_symbol = {}
    for row, remaining in zip(clipped.rows, r.remaining_capacity, strict=True):
        consumed = (
            abs(leg.closed_quantity) if leg is not None and row.symbol == name else ZERO
        )
        if remaining != capacity[row.symbol] - consumed or remaining < ZERO:
            raise ValueError("multi-collateral clearing shared capacity differs")
        remaining_by_symbol[row.symbol] = remaining
    if (
        r.fills
        or r.expired_order_ids
        or r.net_equity_delta_quote != mark + funding + execution
        or b.equity_quote - a.equity_quote != mark + funding + execution
        or b.funding_pnl_quote - a.funding_pnl_quote != funding
        or b.net_external_clearing_quote != a.net_external_clearing_quote
        or b.external_clearing_operations != a.external_clearing_operations
        or out.quantities != inv.quantities
        or out.gross_conversion_cash_quote != inv.gross_conversion_cash_quote
        or out.conversion_fees_quote != inv.conversion_fees_quote
        or any(out.used_capacity_units)
    ):
        raise ValueError(
            "multi-collateral clearing financial components do not reconcile"
        )
    clock.require_current(r.after)
    capacity.update(remaining_by_symbol)
    return r, mark, funding, execution
