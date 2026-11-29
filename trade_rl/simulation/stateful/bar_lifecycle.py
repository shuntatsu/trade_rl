"""Corporate-action and end-of-bar lifecycle for stateful execution."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np

from trade_rl.simulation.accounting import (
    _cash_interest_amount,
    _require_finite_post_update_equity,
    _require_representable_position_values,
)
from trade_rl.simulation.stateful.runtime import StatefulExecutionRuntime

if TYPE_CHECKING:
    from trade_rl.simulation.execution import MarketExecutor


_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class StatefulBarContext:
    previous_index: int
    processing_index: int
    period_start_value: float
    open_prices: np.ndarray
    tick_size: np.ndarray
    lot_size: np.ndarray
    minimum_notional: np.ndarray
    processing_year_fraction: float
    gap_cash_carry_delta: float


class StatefulBarLifecycle:
    """Apply the exact pre-fill and post-fill accounting phases for one bar."""

    def __init__(self, executor: MarketExecutor) -> None:
        self.executor = executor

    def begin_bar(
        self,
        runtime: StatefulExecutionRuntime,
        *,
        previous_index: int,
        processing_index: int,
    ) -> StatefulBarContext:
        executor = runtime.executor
        dataset = executor.dataset
        period_start_value = max(runtime.book.portfolio_value, _TOLERANCE)

        elapsed_hours = dataset.elapsed_hours(previous_index, processing_index)
        elapsed_year_fraction = dataset.elapsed_year_fraction(
            previous_index,
            processing_index,
        )
        if dataset.native_variable_session:
            gap_ns, processing_ns = dataset.session_gap_processing_ns(processing_index)
            year_ns = 365 * 86400 * 1_000_000_000
            gap_year_fraction = gap_ns / year_ns
            processing_year_fraction = processing_ns / year_ns
        elif (
            dataset.native_calendar_month
            or elapsed_hours <= dataset.bar_hours + _TOLERANCE
        ):
            processing_year_fraction = elapsed_year_fraction
            gap_year_fraction = 0.0
        else:
            processing_year_fraction = (
                elapsed_year_fraction * dataset.bar_hours / elapsed_hours
            )
            gap_year_fraction = elapsed_year_fraction - processing_year_fraction

        gap_cash_carry_delta = 0.0
        if gap_year_fraction > 0.0:
            cash_before_gap_carry = runtime.book.cash
            runtime.total_cash_interest += runtime.book.apply_cash_interest(
                float(dataset.resolved_array("cash_rate")[processing_index]),
                year_fraction=gap_year_fraction,
            )
            if not (
                executor.insolvency_valuation == "retain_debt"
                and runtime.book.insolvent
            ):
                runtime.total_borrow += executor._charge_borrow(
                    runtime.book,
                    index=processing_index,
                    year_fraction=gap_year_fraction,
                )
            gap_cash_carry_delta = runtime.book.cash - cash_before_gap_carry
            runtime.book.refresh_drawdown()
            if (
                executor.insolvency_valuation == "retain_debt"
                and runtime.book.insolvent
            ):
                tick, lot, minimum = executor._effective_rule_array_views(
                    index=processing_index
                )
                return StatefulBarContext(
                    previous_index=previous_index,
                    processing_index=processing_index,
                    period_start_value=period_start_value,
                    open_prices=runtime.book.mark_prices.copy(),
                    tick_size=tick,
                    lot_size=lot,
                    minimum_notional=minimum,
                    processing_year_fraction=processing_year_fraction,
                    gap_cash_carry_delta=gap_cash_carry_delta,
                )

        split = dataset.resolved_array("split_factor")[processing_index]
        if np.any(split != 1.0):
            split_mask = np.abs(split - 1.0) > _TOLERANCE
            if np.any(split_mask):
                runtime.cancel_active_orders(
                    processing_index=processing_index,
                    reason="split_adjustment_required",
                    symbol_mask=split_mask,
                )
            runtime.book.apply_split(split)

        inactive = ~dataset.resolved_array("asset_active")[processing_index]
        if np.any(inactive):
            runtime.cancel_active_orders(
                processing_index=processing_index,
                reason="inactive_asset",
                symbol_mask=inactive,
            )
            if np.any(inactive & (np.abs(runtime.book.quantities) > _TOLERANCE)):
                runtime.book.settle_positions(
                    mask=inactive,
                    prices=dataset.open[processing_index],
                    recovery=dataset.resolved_array("delisting_recovery")[
                        processing_index
                    ],
                )

        open_prices = dataset.open[processing_index]
        runtime.book.revalue(open_prices)
        runtime.book.refresh_drawdown()
        # Maintenance is checked at every open before any fill: a gap through
        # the requirement force-closes (costed) at the open, not later.
        was_terminated = runtime.book.insolvent
        runtime.record_liquidation_cost(
            executor._update_margin(runtime.book, market_index=processing_index)
        )
        if runtime.book.insolvent and (not was_terminated or gap_year_fraction > 0.0):
            runtime.cancel_active_orders(
                processing_index=processing_index,
                reason="economic_termination",
            )

        tick, lot, minimum = executor._effective_rule_array_views(
            index=processing_index
        )
        return StatefulBarContext(
            previous_index=previous_index,
            processing_index=processing_index,
            period_start_value=period_start_value,
            open_prices=open_prices,
            tick_size=tick,
            lot_size=lot,
            minimum_notional=minimum,
            processing_year_fraction=processing_year_fraction,
            gap_cash_carry_delta=gap_cash_carry_delta,
        )

    def _apply_processing_cash_interest(
        self,
        runtime: StatefulExecutionRuntime,
        context: StatefulBarContext,
    ) -> float:
        dataset = runtime.executor.dataset
        annual_rate = float(
            dataset.resolved_array("cash_rate")[context.processing_index]
        )
        if abs(context.gap_cash_carry_delta) <= _TOLERANCE:
            return runtime.book.apply_cash_interest(
                annual_rate,
                year_fraction=context.processing_year_fraction,
            )

        # The pre-mark book can temporarily exceed its saved peak after dividends.
        # Compute on the processing cash basis without cloning that transient state.
        amount = _cash_interest_amount(
            runtime.book.cash - context.gap_cash_carry_delta,
            annual_rate,
            context.processing_year_fraction,
        )
        runtime.book.cash += amount
        runtime.book.revalue(runtime.book.mark_prices)
        return amount

    def finish_bar(
        self,
        runtime: StatefulExecutionRuntime,
        context: StatefulBarContext,
    ) -> None:
        # Stage book mutations; share only append-only evidence lists, whose
        # newly appended suffixes are reverted on failure. This keeps the
        # cost independent of cumulative return and event history length.
        book = runtime.book
        staged_book = copy(book)
        staged_book.quantities = book.quantities.copy()
        staged_book.mark_prices = book.mark_prices.copy()
        if book.contract_multipliers is not None:
            staged_book.contract_multipliers = book.contract_multipliers.copy()
        staged_book.returns_history = []
        staged = replace(runtime, book=staged_book)
        event_count = len(runtime.events)
        evidence_count = len(runtime.funding_evidence)
        try:
            self._finish_bar_staged(staged, context)
        except BaseException:
            del runtime.events[event_count:]
            del runtime.funding_evidence[evidence_count:]
            raise
        # Commit into the original book, preserving object/history identity.
        for field in fields(book):
            if field.name != "returns_history":
                setattr(book, field.name, getattr(staged_book, field.name))
        book.returns_history.extend(staged_book.returns_history)
        runtime.order_book = staged.order_book
        runtime.liquidation_cost = staged.liquidation_cost
        runtime.cost_by_symbol = staged.cost_by_symbol
        runtime.total_dividend = staged.total_dividend
        runtime.total_cash_interest = staged.total_cash_interest
        runtime.total_borrow = staged.total_borrow
        runtime.total_funding = staged.total_funding

    def _finish_bar_staged(
        self,
        runtime: StatefulExecutionRuntime,
        context: StatefulBarContext,
    ) -> None:
        executor = runtime.executor
        dataset = executor.dataset
        processing_index = context.processing_index

        if self._finish_retained_termination(runtime, context):
            return
        if runtime.book.insolvent:
            runtime.cancel_active_orders(
                processing_index=processing_index,
                reason="economic_termination",
            )
            runtime.record_liquidation_cost(
                executor._flatten_after_termination(
                    runtime.book,
                    context.open_prices,
                    market_index=processing_index,
                )
            )
        # The post-fill book must also survive the bar's adverse extremes. This
        # is a no-op for an already terminated (flattened) book.
        runtime.record_liquidation_cost(
            executor._check_intrabar_margin(runtime.book, market_index=processing_index)
        )
        if runtime.book.insolvent:
            runtime.cancel_active_orders(
                processing_index=processing_index,
                reason="economic_termination",
            )
        if self._finish_retained_termination(runtime, context):
            return

        # Validate the processing marks before any dividend, interest, or borrow
        # writes. A late malformed mark must not leave partial carry in a
        # runtime that ultimately rejects this bar.
        mark_prices = dataset.resolved_array("mark_price")[processing_index]
        multipliers = runtime.book.contract_multipliers
        if multipliers is None:
            raise ValueError("stateful funding requires contract multipliers")
        try:
            _require_representable_position_values(
                quantities=runtime.book.quantities,
                marks=mark_prices,
                multipliers=multipliers,
            )
            if np.any(mark_prices <= 0.0):
                raise ValueError("mark_prices must be strictly positive")
        except ValueError as error:
            raise ValueError(
                "pre-funding account valuation cannot be represented"
            ) from error

        runtime.total_dividend += runtime.book.apply_dividend(
            dataset.resolved_array("dividend")[processing_index]
        )
        if self._finish_retained_termination(runtime, context):
            return
        runtime.total_cash_interest += self._apply_processing_cash_interest(
            runtime,
            context,
        )
        if self._finish_retained_termination(runtime, context):
            return
        funding_amount, borrow_amount = executor._charge_carry(
            runtime.book,
            index=processing_index,
            year_fraction=context.processing_year_fraction,
        )
        runtime.total_borrow += borrow_amount
        if self._finish_retained_termination(runtime, context):
            return
        # Snapshot the same validated account valuation used by BookState.
        # Deriving it after crediting funding would make closure tautological.
        try:
            equity_before_funding = _require_finite_post_update_equity(
                cash=runtime.book.cash,
                quantities=runtime.book.quantities,
                marks=mark_prices,
                multipliers=multipliers,
            )
        except ValueError as error:
            raise ValueError(
                "pre-funding account valuation cannot be represented"
            ) from error
        runtime.book.mark_to_market(
            mark_prices=mark_prices,
            funding_amount=funding_amount,
            period_start_value=context.period_start_value,
            unbounded_loss_metrics=(executor.insolvency_valuation == "retain_debt"),
        )
        # Count funding only after the corresponding book transition succeeds.
        runtime.total_funding += funding_amount
        runtime.record_funding_boundary(
            processing_index=processing_index,
            funding_amount=funding_amount,
            observed_equity_before_funding=equity_before_funding,
        )
        runtime.record_liquidation_cost(
            executor._update_margin(runtime.book, market_index=processing_index)
        )
        if runtime.book.insolvent:
            runtime.cancel_active_orders(
                processing_index=processing_index,
                reason="economic_termination",
            )
            runtime.record_liquidation_cost(
                executor._flatten_after_termination(
                    runtime.book,
                    dataset.resolved_array("mark_price")[processing_index],
                    market_index=processing_index,
                )
            )
            # Tick rounding can change equity even with zero explicit costs.
            # Restate the already appended close return after forced settlement.
            retain_debt = executor.insolvency_valuation == "retain_debt"
            net_return = runtime.book.portfolio_value / context.period_start_value - 1.0
            if not np.isfinite(net_return):
                raise ValueError("base-bar net return became non-finite")
            if not retain_debt:
                net_return = max(net_return, -1.0 + 1e-12)
            runtime.book.returns_history[-1] = float(net_return)

    def _finish_retained_termination(
        self,
        runtime: StatefulExecutionRuntime,
        context: StatefulBarContext,
    ) -> bool:
        executor = runtime.executor
        if executor.insolvency_valuation != "retain_debt" or not runtime.book.insolvent:
            return False
        runtime.cancel_active_orders(
            processing_index=context.processing_index,
            reason="economic_termination",
        )
        runtime.record_liquidation_cost(
            executor._flatten_after_termination(
                runtime.book,
                runtime.book.mark_prices,
                market_index=context.processing_index,
            )
        )
        runtime.book.mark_to_market(
            mark_prices=runtime.book.mark_prices,
            funding_amount=0.0,
            period_start_value=context.period_start_value,
            unbounded_loss_metrics=True,
        )
        return True
