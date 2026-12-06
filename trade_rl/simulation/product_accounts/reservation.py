"""Persistent native-order reservations for a single-quote futures account.

Market data, trigger/capacity and execution-price selection remain caller
responsibilities. This is an immutable accounting/admission transition, not
an exchange order router. One active MARKET order per symbol is supported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal, cast

from trade_rl._validation import require_sha256
from trade_rl.artifacts.canonical import to_json_value
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.margin import (
    FixedMarginSchedule,
    _position_margin_requirements,
)
from trade_rl.simulation.orders.model import (
    OrderBookState,
    OrderIntent,
    OrderStatus,
    OrderType,
    PendingOrder,
    TimeInForce,
)
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    roster,
    rows,
)
from trade_rl.simulation.product_accounts.collateral import CollateralMarketObservation
from trade_rl.simulation.product_accounts.futures import FuturesAccount, FuturesPosition
from trade_rl.simulation.product_accounts.hyperliquid import (
    HOUR_NS,
    HyperliquidFundingEvent,
    HyperliquidLiquidationTarget,
    HyperliquidRules,
)
from trade_rl.simulation.quantities import (
    accepted_fill_quantity,
    exact_quantity,
    parse_quantity,
)

_SCHEMA = "linear_futures_margin_account_v1"
_TIERED_SCHEMA = "linear_futures_margin_account_tiered_v1"
_HYPERLIQUID_SCHEMA = "hyperliquid_local_margin_account_v1"
_MAX_HISTORY = 100_000


AdmissionCode = Literal[
    "maintenance", "tier_leverage", "reservation_ceiling", "initial_margin", "hard_risk"
]


class FuturesAdmissionError(ValueError):
    """Economic refusal, distinct from malformed input or broken invariants."""

    def __init__(self, code: AdmissionCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class MarginReservation:
    order_id: str
    price_ceiling: Fraction
    fee_rate_ceiling: Fraction

    def __post_init__(self) -> None:
        if type(self.order_id) is not str:
            raise ValueError("reservation order identity must be native")
        require_sha256(self.order_id, field="reservation order ID")
        amount(self.price_ceiling, "reservation price ceiling", positive=True)
        amount(self.fee_rate_ceiling, "reservation fee rate", nonnegative=True)
        if self.fee_rate_ceiling > 1:
            raise ValueError("reservation fee rate exceeds one")

    def payload(self) -> dict[str, object]:
        return {
            "order_id": self.order_id,
            "price_ceiling": str(self.price_ceiling),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
        }

    @classmethod
    def from_payload(cls, value: object) -> MarginReservation:
        p = record(
            value,
            {"order_id", "price_ceiling", "fee_rate_ceiling"},
            field="margin reservation",
        )
        if type(p["order_id"]) is not str:
            raise ValueError("invalid reservation order ID")
        return cls(
            p["order_id"],
            fraction(p["price_ceiling"], "price ceiling"),
            fraction(p["fee_rate_ceiling"], "fee rate ceiling"),
        )


@dataclass(frozen=True, slots=True)
class FuturesMarginSnapshot:
    equity_quote: Fraction
    gross_notional_quote: Fraction
    position_initial_quote: Fraction
    maintenance_quote: Fraction
    reserved_initial_quote: Fraction
    reserved_fee_quote: Fraction
    strict_below_maintenance: bool = False
    maintenance_equity_quote: Fraction | None = None

    def __post_init__(self) -> None:
        if type(self.strict_below_maintenance) is not bool:
            raise ValueError("maintenance boundary flag must be boolean")
        amount(self.equity_quote, "margin equity")
        if self.maintenance_equity_quote is not None:
            amount(self.maintenance_equity_quote, "maintenance equity")
            if self.maintenance_equity_quote < self.equity_quote:
                raise ValueError("maintenance equity below initial margin equity")
        for name in (
            "gross_notional_quote",
            "position_initial_quote",
            "maintenance_quote",
            "reserved_initial_quote",
            "reserved_fee_quote",
        ):
            amount(getattr(self, name), name, nonnegative=True)
        _ = self.available_quote
        _ = self.initial_deficit_quote

    @property
    def available_quote(self) -> Fraction:
        return amount(
            max(
                self.equity_quote
                - self.position_initial_quote
                - self.reserved_initial_quote
                - self.reserved_fee_quote,
                ZERO,
            ),
            "available margin",
            nonnegative=True,
        )

    @property
    def initial_deficit_quote(self) -> Fraction:
        return amount(
            max(
                self.position_initial_quote
                + self.reserved_initial_quote
                + self.reserved_fee_quote
                - self.equity_quote,
                ZERO,
            ),
            "initial deficit",
            nonnegative=True,
        )

    @property
    def maintenance_equity(self) -> Fraction:
        return (
            self.equity_quote
            if self.maintenance_equity_quote is None
            else self.maintenance_equity_quote
        )

    @property
    def maintenance_breached(self) -> bool:
        return self.gross_notional_quote > 0 and (
            self.maintenance_equity < self.maintenance_quote
            if self.strict_below_maintenance
            else self.maintenance_equity <= self.maintenance_quote
        )

    @property
    def can_increase(self) -> bool:
        return (
            self.equity_quote > 0
            and not self.initial_deficit_quote
            and not self.maintenance_breached
        )


def _remaining(order: PendingOrder) -> Fraction:
    assert order.exact_cumulative_filled_quantity is not None
    return amount(
        exact_quantity(order.intent.requested_quantity)
        - parse_quantity(order.exact_cumulative_filled_quantity),
        "exact reserved remaining quantity",
    )


def _requirements(
    position: FuturesPosition, signed_notional: Fraction
) -> tuple[Fraction, Fraction]:
    c = position.contract
    return _position_margin_requirements(
        signed_notional, c.long_leverage, c.short_leverage, c.maintenance_rate
    )


def _is_reduction(position: Fraction, delta: Fraction) -> bool:
    return position * delta < 0 and abs(delta) <= abs(position)


@dataclass(frozen=True, slots=True)
class FuturesMarginAccount:
    account: FuturesAccount
    dataset_id: str
    mark_index: int
    order_book: OrderBookState
    reservations: tuple[MarginReservation, ...]
    funded_symbols: tuple[str, ...] = ()
    margin_schedule: FixedMarginSchedule | None = None
    mark_time_ns: int | None = None
    hyperliquid_rules: HyperliquidRules | None = None
    funding_event_digests: tuple[str, ...] = ()
    hyperliquid_last_attempt_ms: int | None = None
    hyperliquid_last_partial_ms: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.account) is not FuturesAccount
            or type(self.order_book) is not OrderBookState
        ):
            raise ValueError("futures margin requires native account and order book")
        if type(self.dataset_id) is not str:
            raise ValueError("dataset ID must be native")
        require_sha256(self.dataset_id, field="dataset ID")
        revision(self.mark_index)
        self._require_schedule()
        if self.account.collateral is not None:
            if self.hyperliquid_rules is not None:
                raise ValueError(
                    "standard Hyperliquid rejects generic multi-collateral mode"
                )
            if (
                self.account.collateral.policy.dataset_id != self.dataset_id
                or self.account.collateral.observation.index != self.mark_index
            ):
                raise ValueError(
                    "collateral Dataset or mark index differs from margin state"
                )
        if self.account.collateral_scope is not None and self.hyperliquid_rules is None:
            raise ValueError(
                "scoped futures reservations require native Hyperliquid rules"
            )
        if (
            type(self.funded_symbols) is not tuple
            or any(type(name) is not str for name in self.funded_symbols)
            or len(set(self.funded_symbols)) != len(self.funded_symbols)
            or not set(self.funded_symbols)
            <= {p.contract.symbol for p in self.account.positions}
        ):
            raise ValueError("invalid funding event roster")
        self._require_hyperliquid()
        roster(self.reservations, MarginReservation, field="reservations", empty=True)
        active = self.order_book.active_orders
        if (
            type(active) is not tuple
            or len(active) != len(self.reservations)
            or any(type(o) is not PendingOrder for o in active)
        ):
            raise ValueError("active order/reservation roster differs")
        if len(self.order_book.terminal_orders) > _MAX_HISTORY:
            raise ValueError("terminal order history exceeds bounded checkpoint")
        if len({o.intent.symbol_index for o in active}) != len(active):
            raise ValueError("one active order per futures symbol")
        if tuple(o.order_id for o in active) != tuple(
            r.order_id for r in self.reservations
        ):
            raise ValueError("reservation identities must match active order roster")
        for o, r in zip(active, self.reservations, strict=True):
            self._validate_intent(o.intent)
            if type(o) is not PendingOrder or o.status not in (
                OrderStatus.SUBMITTED,
                OrderStatus.LATENCY_WAIT,
                OrderStatus.ELIGIBLE,
                OrderStatus.PARTIALLY_FILLED,
            ):
                raise ValueError("unsupported active order state")
            position = self.account.positions[o.intent.symbol_index]
            remaining = _remaining(o)
            cumulative = exact_quantity(o.intent.requested_quantity) - remaining
            partial = o.status is OrderStatus.PARTIALLY_FILLED
            if (
                bool(cumulative) != partial
                or bool(o.cumulative_filled_notional) != partial
                or o.trigger_index is not None
                or (
                    o.status is OrderStatus.SUBMITTED
                    and o.last_processed_index is not None
                )
                or (
                    o.status is not OrderStatus.SUBMITTED
                    and o.last_processed_index is None
                )
                or (
                    o.last_processed_index is not None
                    and (
                        type(o.last_processed_index) is not int
                        or o.last_processed_index < o.intent.submit_index
                        or (
                            o.status
                            in (OrderStatus.ELIGIBLE, OrderStatus.PARTIALLY_FILLED)
                            and o.last_processed_index < o.intent.eligible_index
                        )
                    )
                )
            ):
                raise ValueError("inconsistent active order state")
            if (
                not remaining
                or remaining * exact_quantity(o.intent.requested_quantity) <= 0
                or abs(remaining) > abs(exact_quantity(o.intent.requested_quantity))
            ):
                raise ValueError("invalid active order remaining quantity")
            if o.intent.submit_index > self.mark_index or (
                o.last_processed_index is not None
                and o.last_processed_index > self.mark_index
            ):
                raise ValueError("future order state at current mark")
            if (
                o.intent.expiry_index is not None
                and o.intent.expiry_index < self.mark_index
            ):
                raise ValueError("expired order cannot retain reservation")
            if (
                o.intent.time_in_force is TimeInForce.IOC
                and self.mark_index > o.intent.eligible_index
            ):
                raise ValueError(
                    "IOC cannot retain reservation after eligible interval"
                )
            if o.intent.reduce_only and not _is_reduction(position.quantity, remaining):
                raise ValueError("reduce-only reservation exceeds exact inventory")
            if r.price_ceiling < exact_quantity(o.intent.submission_reference_price):
                raise ValueError("reservation ceiling below submission reference")
        _ = self.margin

    def _require_schedule(self) -> None:
        schedule = self.margin_schedule
        if schedule is None:
            if self.mark_time_ns is not None and self.hyperliquid_rules is None:
                raise ValueError("legacy product margin has no schedule timestamp")
            return
        if self.hyperliquid_rules is not None:
            raise ValueError(
                "generic and Hyperliquid margin rules are mutually exclusive"
            )
        if type(schedule) is not FixedMarginSchedule:
            raise ValueError("product margin requires a native fixed schedule")
        stamp = self.mark_time_ns
        if type(stamp) is not int or not -(2**63) < stamp < 2**63:
            raise ValueError("product margin schedule requires exact UTC nanoseconds")
        schedule.require_dataset(
            dataset_id=self.dataset_id,
            symbols=tuple(p.contract.symbol for p in self.account.positions),
            first_ns=stamp,
            last_ns=stamp,
        )
        if schedule.quote_currency != self.account.quote_currency:
            raise ValueError(
                "product margin schedule quote currency differs from account"
            )
        for p, row in zip(self.account.positions, schedule.symbols, strict=True):
            c = p.contract
            for brackets, leverage in (
                (row.long, c.long_leverage),
                (row.short, c.short_leverage),
            ):
                if len(brackets) > 1024:
                    raise ValueError(
                        "product margin bracket roster exceeds persisted bound"
                    )
                for bracket in brackets:
                    if Fraction.from_float(bracket.initial_margin_rate) * leverage < 1:
                        raise ValueError(
                            "product margin schedule exceeds contract leverage"
                        )
                    if (
                        Fraction.from_float(bracket.maintenance_margin_rate)
                        < c.maintenance_rate
                    ):
                        raise ValueError(
                            "product margin schedule below contract maintenance floor"
                        )

    def _require_hyperliquid(self) -> None:
        rules = self.hyperliquid_rules
        if type(self.funding_event_digests) is not tuple:
            raise ValueError("funding event digests must be a native tuple")
        if rules is None:
            if (
                self.funding_event_digests
                or self.hyperliquid_last_attempt_ms is not None
                or self.hyperliquid_last_partial_ms is not None
            ):
                raise ValueError("Hyperliquid event receipts require Hyperliquid rules")
            return
        if type(rules) is not HyperliquidRules:
            raise ValueError("Hyperliquid rules must be native")
        stamp = self.mark_time_ns
        if type(stamp) is not int:
            raise ValueError("Hyperliquid mark timestamp must be native UTC ns")
        rules._require_time(stamp)
        attempt = self.hyperliquid_last_attempt_ms
        partial = self.hyperliquid_last_partial_ms
        if attempt is not None:
            revision(attempt)
            if (
                attempt * 1_000_000 > stamp
                or attempt * 1_000_000 < rules.observed_at_ns
            ):
                raise ValueError(
                    "Hyperliquid liquidation attempt outside observed state time"
                )
        if partial is not None:
            revision(partial)
            if (
                attempt is None
                or partial > attempt
                or partial * 1_000_000 < rules.observed_at_ns
            ):
                raise ValueError(
                    "Hyperliquid partial liquidation history is inconsistent"
                )
        if self.account.quote_currency != "USDC":
            raise ValueError("Hyperliquid local account requires USDC")
        names = tuple(p.contract.symbol for p in self.account.positions)
        if names != tuple(asset.name for asset in rules.assets):
            raise ValueError("Hyperliquid account and rule rosters differ")
        for p, asset in zip(self.account.positions, rules.assets, strict=True):
            c = p.contract
            if (
                c.multiplier != 1
                or c.long_leverage != c.short_leverage
                or c.long_leverage.denominator != 1
                or not 1 <= c.long_leverage <= asset.tiers[0].max_leverage
                or c.maintenance_rate != Fraction(1, 2 * asset.tiers[0].max_leverage)
            ):
                raise ValueError(
                    "Hyperliquid contract multiplier, selected leverage or base maintenance differs from rules"
                )
            if (p.quantity / asset.lot_size).denominator != 1:
                raise ValueError("Hyperliquid position must be lot aligned")
        if self.funded_symbols or self.funding_event_digests:
            for digest in self.funding_event_digests:
                if type(digest) is not str or digest == "0" * 64:
                    raise ValueError("invalid hourly funding receipt digest")
                require_sha256(digest, field="hourly funding receipt")
            if (
                stamp % HOUR_NS
                or self.funded_symbols != names
                or len(self.funding_event_digests) != len(names)
                or len(set(self.funding_event_digests)) != len(names)
            ):
                raise ValueError(
                    "Hyperliquid funding requires a complete hourly receipt roster"
                )

    def _require_hyperliquid_opening(
        self, index: int, delta: Fraction, price: Fraction
    ) -> None:
        rules = self.hyperliquid_rules
        if rules is None:
            return
        p = self.account.positions[index]
        if _is_reduction(p.quantity, delta):
            return
        assert self.mark_time_ns is not None
        projected = (p.quantity + delta) * max(p.mark_price, price)
        snapshot = rules.margin(
            p.contract.symbol,
            signed_notional=projected,
            selected_leverage=int(p.contract.long_leverage),
            at_ns=self.mark_time_ns,
        )
        if not snapshot.leverage_permitted:
            raise FuturesAdmissionError(
                "tier_leverage",
                "Hyperliquid tier leverage cap refuses exposure increase",
            )

    @classmethod
    def open(
        cls,
        account: FuturesAccount,
        *,
        dataset_id: str,
        mark_index: int = 0,
        margin_schedule: FixedMarginSchedule | None = None,
        mark_time_ns: int | None = None,
        hyperliquid_rules: HyperliquidRules | None = None,
    ) -> FuturesMarginAccount:
        return cls(
            account,
            dataset_id,
            mark_index,
            OrderBookState.empty(),
            (),
            margin_schedule=margin_schedule,
            mark_time_ns=mark_time_ns,
            hyperliquid_rules=hyperliquid_rules,
        )

    @property
    def policy_digest(self) -> str:
        payload: dict[str, object] = {
            "schema": "linear_futures_reservation_policy_v1",
            "quote_currency": self.account.quote_currency,
            "contracts": [p.contract.payload() for p in self.account.positions],
            "order_semantics": "one_market_order_per_symbol_exact_remaining",
            "reservation_semantics": "full_opening_notional_plus_fee_no_unfilled_close_credit",
            "fill_mark_semantics": "current_explicit_mark_and_actual_price",
        }
        if self.account.collateral_scope is not None:
            payload["schema"] = "linear_futures_collateral_scope_reservation_policy_v1"
            payload["collateral_scope"] = self.account.collateral_scope
        if self.hyperliquid_rules is not None:
            return content_digest(
                {
                    "schema": "hyperliquid_local_reservation_policy_v1",
                    "base_policy_digest": content_digest(payload),
                    "hyperliquid_rules_digest": self.hyperliquid_rules.digest,
                    "clock": "mark_prior_order_fills_hourly_funding_then_decision",
                    "margin": "selected_leverage_initial_strict_below_maintenance",
                    "liquidation": "one_local_book_attempt_per_mark_cancel_all_round_down_capacity_ordinary_fee",
                }
            )
        if self.margin_schedule is not None:
            payload.update(
                schema="linear_futures_reservation_policy_tiered_v1",
                margin_schedule_digest=self.margin_schedule.digest,
                reservation_semantics="progressive_marginal_opening_notional_plus_fee_no_unfilled_close_credit",
                fill_mark_semantics="current_explicit_mark_time_and_actual_price",
            )
        if self.account.collateral is not None:
            payload["collateral_policy_digest"] = self.account.collateral.policy.digest
            payload["collateral_margin_semantics"] = (
                "local_owned_collateral_dual_margin_v1"
            )
        return content_digest(payload)

    def _position_requirements(
        self, index: int, signed_notional: Fraction
    ) -> tuple[Fraction, Fraction]:
        if self.hyperliquid_rules is not None:
            assert self.mark_time_ns is not None
            p = self.account.positions[index]
            snapshot = self.hyperliquid_rules.margin(
                p.contract.symbol,
                signed_notional=signed_notional,
                selected_leverage=int(p.contract.long_leverage),
                at_ns=self.mark_time_ns,
            )
            return snapshot.initial_usdc, snapshot.maintenance_usdc
        if self.margin_schedule is None:
            return _requirements(self.account.positions[index], signed_notional)
        return self.margin_schedule._position_requirements(index, signed_notional)

    def _reserved_requirement(
        self, index: int, signed_notional: Fraction, effective_price: Fraction
    ) -> Fraction:
        p = self.account.positions[index]
        if self.margin_schedule is None or p.quantity * signed_notional <= 0:
            return self._position_requirements(index, signed_notional)[0]
        # Use the same marginal schedule above the same-side held inventory,
        # valued at the reservation ceiling. A fresh first-band calculation
        # would underreserve an add-on to an already higher-tier position.
        base = p.quantity * p.contract.multiplier * effective_price
        return (
            self._position_requirements(index, base + signed_notional)[0]
            - self._position_requirements(index, base)[0]
        )

    def _validate_intent(self, intent: OrderIntent) -> None:
        if type(intent) is not OrderIntent or intent != OrderIntent.from_mapping(
            intent.canonical_payload()
        ):
            raise ValueError("invalid native order identity")
        if (
            intent.dataset_id != self.dataset_id
            or intent.execution_policy_digest != self.policy_digest
        ):
            raise ValueError("order does not bind the futures account policy")
        if (
            not 0 <= intent.symbol_index < len(self.account.positions)
            or intent.order_type is not OrderType.MARKET
        ):
            raise ValueError("unsupported futures order or symbol")
        if self.hyperliquid_rules is not None:
            lot = self.hyperliquid_rules.assets[intent.symbol_index].lot_size
            if (exact_quantity(intent.requested_quantity) / lot).denominator != 1:
                raise ValueError("Hyperliquid order quantity must be lot aligned")
        if intent.time_in_force not in (TimeInForce.GTC, TimeInForce.IOC):
            raise ValueError("futures reservations support GTC and IOC only")
        if intent.eligible_index <= intent.submit_index:
            raise ValueError("futures order must become eligible after submission")
        if intent.replaced_order_id is not None:
            raise ValueError(
                "cancel and reserve explicitly; replacement is unsupported"
            )

    @property
    def margin(self) -> FuturesMarginSnapshot:
        initial = maintenance = gross = reserved = fees = ZERO
        for index, p in enumerate(self.account.positions):
            notional = p.mark_notional
            gross += abs(notional)
            i, m = self._position_requirements(index, notional)
            initial += i
            maintenance += m
        for order, reservation in zip(
            self.order_book.active_orders, self.reservations, strict=True
        ):
            index = order.intent.symbol_index
            p = self.account.positions[index]
            effective_price = max(p.mark_price, reservation.price_ceiling)
            signed_notional = (
                _remaining(order) * p.contract.multiplier * effective_price
            )
            if not order.intent.reduce_only:
                reserved += self._reserved_requirement(
                    index, signed_notional, effective_price
                )
            fees += abs(signed_notional) * reservation.fee_rate_ceiling
        return FuturesMarginSnapshot(
            self.account.initial_margin_equity_quote,
            gross,
            initial,
            maintenance,
            reserved,
            fees,
            strict_below_maintenance=self.hyperliquid_rules is not None,
            maintenance_equity_quote=None
            if self.account.collateral is None
            else self.account.maintenance_margin_equity_quote,
        )

    @property
    def cash_settled(self) -> bool:
        """Financial state only; no proof that a replay reached its endpoint."""
        inventory = self.account.collateral
        return (
            self.account.wallet_quote >= ZERO
            and not any(p.quantity for p in self.account.positions)
            and not self.order_book.active_orders
            and (inventory is None or not any(inventory.quantities))
        )

    def reserve(
        self,
        intent: OrderIntent,
        *,
        price_ceiling: Fraction,
        fee_rate_ceiling: Fraction,
    ) -> FuturesMarginAccount:
        self._validate_intent(intent)
        if intent.submit_index != self.mark_index:
            raise ValueError("reservation must use current observed mark index")
        if self.hyperliquid_rules is not None:
            assert self.mark_time_ns is not None
            if self.mark_time_ns % HOUR_NS == 0 and not self.funded_symbols:
                raise ValueError("hourly funding must finish before the next decision")
        if intent.submission_reference_price != float(
            self.account.positions[intent.symbol_index].mark_price
        ) or intent.decision_equity != float(self.account.equity_quote):
            raise ValueError(
                "reservation decision receipt differs from current account"
            )
        if self.order_book.active_for_symbol(intent.symbol_index):
            raise ValueError("symbol already has a pending order")
        reservation = MarginReservation(
            intent.order_id, price_ceiling, fee_rate_ceiling
        )
        if price_ceiling < self.account.positions[intent.symbol_index].mark_price:
            raise ValueError("reservation price ceiling below current mark")
        if not intent.reduce_only:
            self._require_hyperliquid_opening(
                intent.symbol_index,
                exact_quantity(intent.requested_quantity),
                price_ceiling,
            )
        result = replace(
            self,
            order_book=self.order_book.add(PendingOrder.from_intent(intent)),
            reservations=(*self.reservations, reservation),
        )
        if not intent.reduce_only and not result.margin.can_increase:
            raise FuturesAdmissionError(
                "initial_margin",
                "insufficient initial margin including pending reservations",
            )
        return result

    def _active(self, order_id: str) -> tuple[PendingOrder, MarginReservation]:
        if type(order_id) is not str:
            raise ValueError("order ID must be native")
        for order, reservation in zip(
            self.order_book.active_orders, self.reservations, strict=True
        ):
            if order.order_id == order_id:
                return order, reservation
        raise ValueError("no active reservation for order")

    def _replace_order(
        self, order: PendingOrder, *, account: FuturesAccount | None = None
    ) -> FuturesMarginAccount:
        return replace(
            self,
            account=self.account if account is None else account,
            order_book=self.order_book.replace(order),
            reservations=tuple(
                r
                for r in self.reservations
                if not order.terminal or r.order_id != order.order_id
            ),
        )

    def cancel(self, order_id: str, *, processing_index: int) -> FuturesMarginAccount:
        if revision(processing_index) != self.mark_index:
            raise ValueError("cancel must use current observed mark index")
        order, _ = self._active(order_id)
        return self._replace_order(
            order.cancel(processing_index=processing_index, reason="cancelled")
        )

    def mark(
        self,
        marks: tuple[Fraction, ...],
        *,
        processing_index: int,
        mark_time_ns: int | None = None,
        collateral_observation: CollateralMarketObservation | None = None,
        expected_collateral_digest: str | None = None,
    ) -> FuturesMarginAccount:
        if revision(processing_index) <= self.mark_index:
            raise ValueError("new mark index must advance")
        if self.margin_schedule is not None and (
            type(mark_time_ns) is not int
            or self.mark_time_ns is None
            or mark_time_ns <= self.mark_time_ns
        ):
            raise ValueError("tiered margin mark timestamp must strictly advance")
        if self.hyperliquid_rules is not None:
            if processing_index != self.mark_index + 1:
                raise ValueError("Hyperliquid requires the next observed event index")
            current = self.mark_time_ns
            if (
                type(mark_time_ns) is not int
                or current is None
                or mark_time_ns <= current
            ):
                raise ValueError("Hyperliquid mark timestamp must strictly advance")
            if current % HOUR_NS == 0 and not self.funded_symbols:
                raise ValueError("missing hourly funding before mark advance")
            if mark_time_ns > (current // HOUR_NS + 1) * HOUR_NS:
                raise ValueError("cannot skip an hourly funding boundary")
        if collateral_observation is not None and (
            type(collateral_observation) is not CollateralMarketObservation
            or collateral_observation.index != processing_index
        ):
            raise ValueError(
                "collateral observation index differs from processing mark"
            )
        account = self.account.mark(
            marks,
            collateral_observation=collateral_observation,
            expected_collateral_digest=expected_collateral_digest,
        )
        book = self.order_book
        expired = set()
        for order in book.active_orders:
            if (
                order.intent.expiry_index is not None
                and processing_index > order.intent.expiry_index
            ) or (
                order.intent.time_in_force is TimeInForce.IOC
                and processing_index > order.intent.eligible_index
            ):
                updated = order.expire(
                    processing_index=processing_index, reason="time_in_force_expired"
                )
                book = book.replace(updated)
                expired.add(order.order_id)
        return replace(
            self,
            account=account,
            mark_index=processing_index,
            mark_time_ns=mark_time_ns,
            funded_symbols=(),
            funding_event_digests=(),
            order_book=book,
            reservations=tuple(
                r for r in self.reservations if r.order_id not in expired
            ),
        )

    def fund(
        self, name: str, event_price: Fraction, rate: Fraction, *, processing_index: int
    ) -> FuturesMarginAccount:
        if self.hyperliquid_rules is not None:
            raise ValueError(
                "Hyperliquid requires the complete hourly funding event roster"
            )
        if revision(processing_index) != self.mark_index:
            raise ValueError("funding must use current observed mark index")
        if name in self.funded_symbols:
            raise ValueError("funding event already applied at current mark")
        return replace(
            self,
            account=self.account.fund(name, event_price, rate),
            funded_symbols=(*self.funded_symbols, name),
        )

    def fund_hyperliquid_hour(
        self, events: tuple[HyperliquidFundingEvent, ...]
    ) -> FuturesMarginAccount:
        """Book observed hourly oracle-price funding, once per full roster."""
        if (
            self.hyperliquid_rules is None
            or self.mark_time_ns is None
            or self.mark_time_ns % HOUR_NS
        ):
            raise ValueError("Hyperliquid funding requires a current hourly mark")
        if self.funded_symbols:
            raise ValueError("hourly funding already applied")
        names = tuple(p.contract.symbol for p in self.account.positions)
        if (
            type(events) is not tuple
            or any(type(e) is not HyperliquidFundingEvent for e in events)
            or tuple(e.symbol for e in events) != names
        ):
            raise ValueError("hourly funding must match the complete ordered roster")
        if any(
            e.dataset_id != self.dataset_id or e.timestamp_ns != self.mark_time_ns
            for e in events
        ):
            raise ValueError("hourly funding dataset or timestamp mismatch")
        account = self.account
        for event in events:
            account = account.fund(event.symbol, event.oracle_price, event.hourly_rate)
        return replace(
            self,
            account=account,
            funded_symbols=names,
            funding_event_digests=tuple(event.digest for event in events),
        )

    def hyperliquid_liquidation_target(
        self, name: str, *, owner_prior_partial_block_ms: int | None = None
    ) -> HyperliquidLiquidationTarget:
        """Use local marked equity/maintenance, never caller-substituted totals."""
        if self.hyperliquid_rules is None or self.mark_time_ns is None:
            raise ValueError("liquidation target requires Hyperliquid rules")
        if self.mark_time_ns % HOUR_NS == 0 and not self.funded_symbols:
            raise ValueError("hourly funding must finish before liquidation decision")
        if self.mark_time_ns % 1_000_000:
            raise ValueError(
                "Hyperliquid liquidation requires an explicit ms-aligned event time"
            )
        if self.hyperliquid_last_attempt_ms == self.mark_time_ns // 1_000_000:
            raise ValueError(
                "Hyperliquid liquidation attempt already consumed at this event"
            )
        prior = self.hyperliquid_last_partial_ms
        if owner_prior_partial_block_ms is not None:
            stamp = revision(owner_prior_partial_block_ms)
            if (
                stamp * 1_000_000 < self.hyperliquid_rules.observed_at_ns
                or stamp >= self.mark_time_ns // 1_000_000
            ):
                raise ValueError(
                    "owner partial liquidation must be an observed prior block"
                )
            if prior is not None and stamp <= prior:
                raise ValueError(
                    "owner partial context must be newer than local history"
                )
            prior = stamp
        p = self.account.positions[self.account._index(name)]
        margin = self.margin
        return self.hyperliquid_rules.market_liquidation_target(
            name,
            signed_quantity=p.quantity,
            mark_price=p.mark_price,
            cross_equity_usdc=margin.equity_quote,
            cross_maintenance_usdc=margin.maintenance_quote,
            observed_block_ms=self.mark_time_ns // 1_000_000,
            prior_partial_block_ms=prior,
        )

    def fill(
        self,
        order_id: str,
        *,
        quantity: float,
        price: Fraction,
        fee_quote: Fraction,
        processing_index: int,
        lot_size: float = 0.0,
        lot_count: int | None = None,
    ) -> FuturesMarginAccount:
        """Atomically admit and book a simulated fill against its persistent reserve."""
        if revision(processing_index) != self.mark_index:
            raise ValueError("fill must use current observed mark index")
        if (
            type(quantity) not in (int, float)
            or not math.isfinite(quantity)
            or type(lot_size) not in (int, float)
            or not math.isfinite(lot_size)
            or lot_size < 0
        ):
            raise ValueError("invalid fill quantity or lot")
        if lot_count is not None and type(lot_count) is not int:
            raise ValueError("lot count must be native")
        amount(price, "actual fill price", positive=True)
        amount(fee_quote, "actual quote fee", nonnegative=True)
        order, reservation = self._active(order_id)
        if self.funded_symbols:
            raise ValueError(
                "fill cannot follow close-assigned funding at the same mark"
            )
        if not order.intent.reduce_only and (
            self.margin.maintenance_breached or self.account.equity_quote <= 0
        ):
            raise FuturesAdmissionError(
                "maintenance", "maintenance breach refuses exposure increase"
            )
        if (
            order.last_processed_index == processing_index
            and order.status is OrderStatus.PARTIALLY_FILLED
        ):
            raise ValueError("only one realized fill per order and mark index")
        if processing_index < order.intent.eligible_index:
            raise ValueError("fill precedes order eligibility")
        if (
            order.intent.time_in_force is TimeInForce.IOC
            and processing_index != order.intent.eligible_index
        ):
            raise ValueError("IOC fill outside eligible interval")
        accepted = amount(
            accepted_fill_quantity(
                float(quantity), lot_size=float(lot_size), lot_count=lot_count
            ),
            "accepted fill quantity",
        )
        remaining = _remaining(order)
        if not accepted or accepted * remaining <= 0 or abs(accepted) > abs(remaining):
            raise ValueError("actual fill exceeds exact reservation")
        p = self.account.positions[order.intent.symbol_index]
        if order.intent.reduce_only and not _is_reduction(p.quantity, accepted):
            raise ValueError("reduce-only fill exceeds exact position")
        if self.hyperliquid_rules is not None:
            lot = self.hyperliquid_rules.assets[order.intent.symbol_index].lot_size
            if (accepted / lot).denominator != 1:
                raise ValueError("Hyperliquid fill quantity must be lot aligned")
            if not order.intent.reduce_only:
                self._require_hyperliquid_opening(
                    order.intent.symbol_index, accepted, price
                )
        notional = amount(
            abs(accepted) * p.contract.multiplier * price,
            "actual fill notional",
            positive=True,
        )
        if (
            price > max(p.mark_price, reservation.price_ceiling)
            or fee_quote > notional * reservation.fee_rate_ceiling
        ):
            raise FuturesAdmissionError(
                "reservation_ceiling", "actual price or fee exceeds reservation ceiling"
            )
        if order.status in (OrderStatus.SUBMITTED, OrderStatus.LATENCY_WAIT):
            order = order.mark_eligible(processing_index=processing_index)
        updated = order.apply_fill(
            quantity=float(quantity),
            notional=float(notional),
            processing_index=processing_index,
            lot_size=float(lot_size),
            lot_count=lot_count,
        )
        # The legacy pending order can round a tiny remainder to completion.
        # Product accounting must not invent a fill or release unpaid reserve.
        if _remaining(updated) != remaining - accepted:
            raise ValueError(
                "native order completion differs from exact filled quantity"
            )
        if order.intent.time_in_force is TimeInForce.IOC and not updated.terminal:
            updated = updated.expire(
                processing_index=processing_index, reason="ioc_remainder"
            )
        account = self.account.fill(p.contract.symbol, accepted, price, fee_quote)
        result = self._replace_order(updated, account=account)
        if not order.intent.reduce_only and not result.margin.can_increase:
            raise FuturesAdmissionError(
                "initial_margin",
                "insufficient actual initial margin including remaining reservations",
            )
        return result

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": _HYPERLIQUID_SCHEMA
            if self.hyperliquid_rules is not None
            else (_SCHEMA if self.margin_schedule is None else _TIERED_SCHEMA),
            "dataset_id": self.dataset_id,
            "policy_digest": self.policy_digest,
            "mark_index": self.mark_index,
            "funded_symbols": list(self.funded_symbols),
            "account": self.account.payload(),
            "active_orders": [to_json_value(o) for o in self.order_book.active_orders],
            "terminal_orders": [
                to_json_value(o) for o in self.order_book.terminal_orders
            ],
            "reservations": [r.payload() for r in self.reservations],
        }
        if self.margin_schedule is not None:
            payload["margin_schedule"] = self.margin_schedule.payload()
            payload["margin_schedule_digest"] = self.margin_schedule.digest
            payload["mark_time_ns"] = self.mark_time_ns
        if self.hyperliquid_rules is not None:
            payload["hyperliquid_rules_digest"] = self.hyperliquid_rules.digest
            payload["mark_time_ns"] = self.mark_time_ns
            payload["funding_event_digests"] = list(self.funding_event_digests)
            payload["hyperliquid_last_attempt_ms"] = self.hyperliquid_last_attempt_ms
            payload["hyperliquid_last_partial_ms"] = self.hyperliquid_last_partial_ms
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        expected_digest: str,
        hyperliquid_rules: HyperliquidRules | None = None,
    ) -> FuturesMarginAccount:
        if type(value) is not dict or any(type(key) is not str for key in value):
            raise ValueError("invalid native futures margin payload")
        schema = value.get("schema")
        if type(schema) is not str or schema not in (
            _SCHEMA,
            _TIERED_SCHEMA,
            _HYPERLIQUID_SCHEMA,
        ):
            raise ValueError("unsupported futures margin account schema")
        keys = {
            "schema",
            "dataset_id",
            "policy_digest",
            "mark_index",
            "funded_symbols",
            "account",
            "active_orders",
            "terminal_orders",
            "reservations",
        }
        tiered = schema == _TIERED_SCHEMA
        if tiered:
            keys.update({"margin_schedule", "margin_schedule_digest", "mark_time_ns"})
        hyperliquid = schema == _HYPERLIQUID_SCHEMA
        if hyperliquid:
            keys.update(
                {
                    "hyperliquid_rules_digest",
                    "mark_time_ns",
                    "funding_event_digests",
                    "hyperliquid_last_attempt_ms",
                    "hyperliquid_last_partial_ms",
                }
            )
        p = record(value, keys, field="futures margin account")
        if hyperliquid:
            if (
                type(hyperliquid_rules) is not HyperliquidRules
                or type(p["hyperliquid_rules_digest"]) is not str
                or p["hyperliquid_rules_digest"] != hyperliquid_rules.digest
            ):
                raise ValueError("Hyperliquid restore requires exact pinned rules")
        elif hyperliquid_rules is not None:
            raise ValueError("legacy restore cannot attach Hyperliquid rules")
        if type(p["dataset_id"]) is not str:
            raise ValueError("unsupported futures margin account schema")
        margin_schedule = (
            FixedMarginSchedule.from_payload(
                p["margin_schedule"], expected_digest=p["margin_schedule_digest"]
            )
            if tiered
            else None
        )

        def decode_order(row: object) -> PendingOrder:
            if type(row) is not dict:
                raise ValueError("order payload must be an object")
            return PendingOrder.from_mapping(cast(dict[str, object], row))

        terminal = p["terminal_orders"]
        if type(terminal) is not list or len(terminal) > _MAX_HISTORY:
            raise ValueError("terminal order history exceeds bounded checkpoint")
        account = FuturesAccount.from_payload(
            p["account"], expected_digest=content_digest(p["account"])
        )
        session = cls(
            account,
            p["dataset_id"],
            revision(p["mark_index"]),
            OrderBookState(
                tuple(
                    decode_order(row)
                    for row in rows(
                        p["active_orders"], field="active orders", empty=True
                    )
                ),
                tuple(decode_order(row) for row in terminal),
            ),
            tuple(
                MarginReservation.from_payload(row)
                for row in rows(p["reservations"], field="reservations", empty=True)
            ),
            tuple(
                cast(str, name)
                for name in rows(
                    p["funded_symbols"], field="funded symbols", empty=True
                )
            ),
            margin_schedule=margin_schedule,
            mark_time_ns=p["mark_time_ns"] if tiered or hyperliquid else None,
            hyperliquid_rules=hyperliquid_rules,
            hyperliquid_last_attempt_ms=p["hyperliquid_last_attempt_ms"]
            if hyperliquid
            else None,
            hyperliquid_last_partial_ms=p["hyperliquid_last_partial_ms"]
            if hyperliquid
            else None,
            funding_event_digests=tuple(
                cast(str, v)
                for v in rows(
                    p["funding_event_digests"],
                    field="hourly funding receipts",
                    empty=True,
                )
            )
            if hyperliquid
            else (),
        )
        for order in session.order_book.terminal_orders:
            session._validate_intent(order.intent)
            if (
                order.last_processed_index is None
                or order.last_processed_index > session.mark_index
                or order.last_processed_index < order.intent.submit_index
            ):
                raise ValueError("terminal order not bound to current mark index")
        require_payload(session.payload(), value, expected_digest)
        return session
