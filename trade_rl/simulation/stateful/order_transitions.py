"""Admission and non-fill transitions for stateful orders."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from trade_rl.simulation.accounting import BookState, _require_finite_post_update_equity
from trade_rl.simulation.orders.admission import OrderAdmissionPolicy
from trade_rl.simulation.orders.model import OrderStatus, PendingOrder, TimeInForce
from trade_rl.simulation.quantities import project_quantity
from trade_rl.simulation.stateful.bar_lifecycle import StatefulBarContext
from trade_rl.simulation.stateful.runtime import StatefulExecutionRuntime

if TYPE_CHECKING:
    from trade_rl.simulation.execution import MarketExecutor


class _UnrepresentableReservationError(ValueError):
    """The projected reservation cannot preserve a finite account state."""


@dataclass(slots=True)
class _AdmissionBookProjection:
    """Small mutable book view for sequential same-bar admission checks."""

    quantities: np.ndarray
    cash: float
    mark_prices: np.ndarray
    contract_multipliers: np.ndarray
    insolvent: bool

    @classmethod
    def from_book(
        cls,
        book: BookState,
        *,
        mark_prices: np.ndarray,
    ) -> _AdmissionBookProjection:
        multipliers = book.contract_multipliers
        if multipliers is None:
            raise ValueError("projected order book requires contract multipliers")
        quantities = book.quantities.copy()
        resolved_prices = np.asarray(mark_prices, dtype=np.float64).reshape(-1).copy()
        resolved_multipliers = (
            np.asarray(
                multipliers,
                dtype=np.float64,
            )
            .reshape(-1)
            .copy()
        )
        equity = _require_finite_post_update_equity(
            cash=book.cash,
            quantities=quantities,
            marks=resolved_prices,
            multipliers=resolved_multipliers,
        )
        return cls(
            quantities=quantities,
            cash=book.cash,
            mark_prices=resolved_prices,
            contract_multipliers=resolved_multipliers,
            insolvent=book.insolvent or equity <= 0.0,
        )

    @property
    def portfolio_value(self) -> float:
        return _require_finite_post_update_equity(
            cash=self.cash,
            quantities=self.quantities,
            marks=self.mark_prices,
            multipliers=self.contract_multipliers,
        )

    def apply_admitted_order(
        self,
        *,
        symbol_index: int,
        quantity: float,
        price: float,
    ) -> None:
        # Projection is a reservation, not a filled order. Validate the whole
        # candidate book before committing any reserved inventory or cash.
        proposed = self.quantities.copy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            proposed[symbol_index] += quantity
        try:
            # Normalize the reservation arithmetic before validating the book:
            # NumPy scalar inputs may raise FloatingPointError under strict
            # errstate, whereas native float overflow produces a non-finite
            # value. Neither may escape as an eligible order or mutate state.
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                cash_leg = (
                    float(quantity)
                    * float(price)
                    * float(self.contract_multipliers[symbol_index])
                )
                cash_after = self.cash - cash_leg
            if cash_leg == 0.0 and quantity != 0.0 and price != 0.0:
                raise ValueError(
                    "nonzero position value cannot be represented at reservation"
                )
            equity = _require_finite_post_update_equity(
                cash=cash_after,
                quantities=proposed,
                marks=self.mark_prices,
                multipliers=self.contract_multipliers,
            )
        except (ValueError, OverflowError, FloatingPointError) as exc:
            raise _UnrepresentableReservationError(str(exc)) from exc
        self.quantities = proposed
        self.cash = cash_after
        if not self.insolvent and equity <= 0.0:
            self.insolvent = True


class StatefulOrderTransitionProcessor:
    """Prepare active orders for symbol-level trigger and fill processing."""

    def __init__(self, executor: MarketExecutor) -> None:
        self.executor = executor
        dataset = executor.dataset
        self.admission = OrderAdmissionPolicy(
            expected_dataset_id=dataset.dataset_id,
            expected_execution_policy_digest=executor.execution_policy_digest,
            allow_short=executor.cost.allow_short,
            max_leverage=executor.cost.max_leverage,
            margin_policy=executor.initial_margin_policy,
        )

    def prepare_orders(
        self,
        runtime: StatefulExecutionRuntime,
        context: StatefulBarContext,
    ) -> list[PendingOrder]:
        executor = runtime.executor
        dataset = executor.dataset
        processing_index = context.processing_index
        active_orders = runtime.order_book.active_orders
        if not active_orders:
            if runtime.book.insolvent:
                # begin_bar may flatten a margin-called book by replacing its
                # public quantities; reconcile the exact-lot view before returning.
                _ = runtime.book.exact_quantities
            return []

        actual_positions = runtime.book.exact_quantities
        projected_book = _AdmissionBookProjection.from_book(
            runtime.book,
            mark_prices=context.open_prices,
        )
        processing_open_equity = projected_book.portfolio_value
        # The projector has already validated each marked position. Summing
        # gross exposure must not depend on caller NumPy underflow settings,
        # but an unrepresentable gross total cannot grant leverage headroom.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            processing_open_gross = float(
                np.sum(
                    np.abs(
                        projected_book.quantities
                        * projected_book.mark_prices
                        * projected_book.contract_multipliers
                    )
                )
            )
        processing_open_over_cap = (
            not projected_book.insolvent
            and np.isfinite(processing_open_equity)
            and processing_open_equity > 1e-12
            and np.isfinite(processing_open_gross)
            and processing_open_gross
            > processing_open_equity * self.admission.max_leverage + 1e-12
        )
        remaining_positions = list(actual_positions)
        accepted: list[PendingOrder] = []
        for order in tuple(
            sorted(
                active_orders,
                key=lambda item: (item.intent.eligible_index, item.order_id),
            )
        ):
            if (
                order.intent.expiry_index is not None
                and processing_index > order.intent.expiry_index
            ):
                updated = order.expire(
                    processing_index=processing_index,
                    reason="time_in_force_expired",
                )
                runtime.order_book = runtime.order_book.replace(updated)
                runtime.expired_count += 1
                runtime.append_event(
                    previous=order,
                    updated=updated,
                    event_type="expired",
                    processing_index=processing_index,
                    reason=updated.terminal_reason,
                )
                continue
            if processing_index < order.intent.eligible_index:
                updated = order.mark_latency_wait(processing_index=processing_index)
                runtime.order_book = runtime.order_book.replace(updated)
                runtime.append_event(
                    previous=order,
                    updated=updated,
                    event_type="latency_wait",
                    processing_index=processing_index,
                    reason="latency_wait",
                )
                continue

            symbol = order.intent.symbol_index
            rule = executor.market_order_rule(symbol)
            decision = self.admission.evaluate(
                order.intent,
                remaining_quantity=order.remaining_quantity,
                book=projected_book,
                processing_index=processing_index,
                asset_active=bool(
                    dataset.resolved_array("asset_active")[processing_index, symbol]
                ),
                tradable=bool(dataset.tradable[processing_index, symbol]),
                buy_allowed=bool(
                    dataset.resolved_array("buy_allowed")[processing_index, symbol]
                ),
                sell_allowed=bool(
                    dataset.resolved_array("sell_allowed")[processing_index, symbol]
                ),
                borrow_available=bool(
                    dataset.resolved_array("borrow_available")[processing_index, symbol]
                ),
                tick_size=float(context.tick_size[symbol]),
                lot_size=float(context.lot_size[symbol]),
                minimum_notional=executor.order_minimum_notional(
                    order.intent, float(context.minimum_notional[symbol])
                ),
                minimum_quantity=0.0 if rule is None else rule.minimum_quantity,
                maximum_quantity=None if rule is None else rule.maximum_quantity,
                market_only=rule is not None,
                reference_prices=context.open_prices,
                actual_position=(
                    remaining_positions[symbol]
                    if processing_open_over_cap
                    else actual_positions[symbol]
                ),
                allow_over_cap_reduce_only=processing_open_over_cap,
            )
            # Reserve before recording eligibility: an unrepresentable cash or
            # inventory projection must reject without an eligible event.
            reservation_failed = False
            if decision.accepted:
                admitted = decision.admitted_quantity
                projected_position = projected_book.quantities[symbol]
                # Compare directions without multiplying magnitudes: a valid
                # subnormal existing position can underflow under strict NumPy
                # even when its marked value and the order are representable.
                opposite_sign = (projected_position > 0.0 and admitted < 0.0) or (
                    projected_position < 0.0 and admitted > 0.0
                )
                is_closing = opposite_sign and abs(admitted) <= abs(projected_position)
                if not is_closing:
                    try:
                        projected_book.apply_admitted_order(
                            symbol_index=symbol,
                            quantity=admitted,
                            price=float(context.open_prices[symbol]),
                        )
                    except _UnrepresentableReservationError:
                        # The projector validates the proposed book before
                        # mutating it, so a rejected reservation leaves all
                        # earlier accepted reservations intact.
                        reservation_failed = True
            if not decision.accepted or reservation_failed:
                reason = (
                    "unrepresentable_notional"
                    if reservation_failed
                    else decision.reason or "admission_rejected"
                )
                if order.status in {
                    OrderStatus.TRIGGERED,
                    OrderStatus.PARTIALLY_FILLED,
                }:
                    updated = order.expire(
                        processing_index=processing_index,
                        reason=reason,
                    )
                    runtime.expired_count += 1
                    event_type = "expired"
                else:
                    updated = order.reject(
                        processing_index=processing_index,
                        reason=reason,
                    )
                    runtime.rejected_count += 1
                    event_type = "rejected"
                runtime.order_book = runtime.order_book.replace(updated)
                runtime.append_event(
                    previous=order,
                    updated=updated,
                    event_type=event_type,
                    processing_index=processing_index,
                    reason=updated.terminal_reason,
                )
                continue

            current = order
            if order.status in {OrderStatus.SUBMITTED, OrderStatus.LATENCY_WAIT}:
                current = order.mark_eligible(processing_index=processing_index)
                runtime.order_book = runtime.order_book.replace(current)
                runtime.append_event(
                    previous=order,
                    updated=current,
                    event_type="eligible",
                    processing_index=processing_index,
                )
            accepted.append(current)
            # Reserve inventory only for recovery orders admitted while the
            # processing-open book is already over cap. Under-cap passes keep
            # their existing priority projection and fill-time expiry behavior.
            if processing_open_over_cap and order.intent.reduce_only:
                remaining = remaining_positions[symbol]
                if context.lot_size[symbol] == 0.0 and admitted == -project_quantity(
                    remaining
                ):
                    # BookState consumes its exact rational inventory for a
                    # capacity-sufficient no-lot request covering this projection.
                    remaining_positions[symbol] = Fraction(0)
                else:
                    remaining_positions[symbol] = (
                        remaining + decision.admitted_exact_quantity
                    )
        return accepted

    def expire_attempted_remainders(
        self,
        runtime: StatefulExecutionRuntime,
        *,
        processing_index: int,
        attempted_order_ids: set[str],
    ) -> None:
        for order_id in tuple(sorted(attempted_order_ids)):
            order = runtime.active_order(order_id)
            if order is None:
                continue
            reason: str | None = None
            if order.intent.time_in_force is TimeInForce.IOC:
                reason = "ioc_remainder"
            elif (
                not runtime.executor.cost.partial_fill_carry
                and order.status is OrderStatus.PARTIALLY_FILLED
            ):
                reason = "partial_fill_carry_disabled"
            if reason is None:
                continue
            updated = order.expire(
                processing_index=processing_index,
                reason=reason,
            )
            runtime.order_book = runtime.order_book.replace(updated)
            runtime.expired_count += 1
            runtime.append_event(
                previous=order,
                updated=updated,
                event_type="expired",
                processing_index=processing_index,
                reason=reason,
            )
