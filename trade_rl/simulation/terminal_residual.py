"""Conservative exit-cost valuation of inventory left after terminal settlement.

A reserved terminal settlement can fail to flatten a position (participation
capacity, an untradable close, a side restriction, a minimum notional, ...).
The book still marks that residual at the last price with no exit cost. A
learning reward must never credit that free mark, otherwise an agent can build
a position larger than the exit capacity and skip its exit costs.

This module values the hypothetical exit of the residual at the final row with
the executor's own taker cost model, without placing orders or amending the
ledger:

* exit cost = gross mark notional x cost multiplier x (fee + venue taker fee +
  full spread + impact x sqrt(participation) + expected slippage), where the
  participation is the residual notional over the executor's capacity pool for
  that row (the native quantity pool is also honoured) and is *not* capped at
  the participation limit, so an oversized residual pays an extrapolated
  impact;
* when no exit is possible at the final row (inactive, untradable or
  side-restricted symbol, zero or unavailable capacity, or no feasible fill
  under effective lot, minimum-notional and quantity rules), the whole gross
  mark notional is written off. Feasibility uses a hypothetical fresh capacity
  pool at the final row, not actual remaining liquidity or a new order.

It is a modelled, conservative valuation for reward shaping and diagnostics,
not a fill, a venue quote or an evaluation ledger adjustment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from trade_rl.data.market import MarketDataset
from trade_rl.simulation.accounting import BookState
from trade_rl.simulation.capacity_reference import _capacity_reference_for_symbol
from trade_rl.simulation.execution import ExecutionCostConfig, MarketExecutor
from trade_rl.simulation.liquidity import _TOLERANCE as _LIQUIDITY_TOLERANCE
from trade_rl.simulation.liquidity import (
    LiquidityPriority,
    LiquidityRequest,
    allocate_symbol_capacity,
)
from trade_rl.simulation.quantities import exact_quantity, project_quantity

TERMINAL_RESIDUAL_EXIT_COST_SCHEMA = "terminal_residual_exit_cost_v1"

# E|Z| for a standard normal draw; the executor charges |N(0, std)| slippage.
_EXPECTED_ABS_STANDARD_NORMAL = math.sqrt(2.0 / math.pi)


@dataclass(frozen=True, slots=True)
class TerminalResidualSymbolCost:
    """Exit-cost facts for one symbol with residual terminal inventory."""

    symbol_index: int
    exact_quantity: str
    mark_value: float
    notional: float
    participation: float | None
    unit_cost: float | None
    exit_cost: float
    method: str

    def payload(self) -> dict[str, object]:
        return {
            "symbol_index": self.symbol_index,
            "exact_quantity": self.exact_quantity,
            "mark_value": self.mark_value,
            "notional": self.notional,
            "participation": self.participation,
            "unit_cost": self.unit_cost,
            "exit_cost": self.exit_cost,
            "method": self.method,
        }


@dataclass(frozen=True, slots=True)
class TerminalResidualExitCost:
    """Total conservative exit cost of the residual terminal inventory."""

    row_index: int
    symbols: tuple[TerminalResidualSymbolCost, ...]
    total_exit_cost: float

    @property
    def has_residual(self) -> bool:
        return bool(self.symbols)

    def payload(self) -> dict[str, object]:
        return {
            "schema": TERMINAL_RESIDUAL_EXIT_COST_SCHEMA,
            "row_index": self.row_index,
            "total_exit_cost": self.total_exit_cost,
            "symbols": [symbol.payload() for symbol in self.symbols],
        }


def _expected_slippage_rate(cost: ExecutionCostConfig) -> float:
    if cost.slippage_std == 0.0:
        return 0.0
    tail = cost.tail_slippage_probability * (cost.tail_slippage_multiplier - 1.0)
    return cost.slippage_std * _EXPECTED_ABS_STANDARD_NORMAL * (1.0 + max(tail, 0.0))


def _exit_blocked(
    dataset: MarketDataset, *, row: int, symbol: int, quantity: Fraction
) -> bool:
    if not bool(dataset.resolved_array("asset_active")[row, symbol]):
        return True
    if not bool(dataset.tradable[row, symbol]):
        return True
    # Closing a long sells; closing a short buys.
    side = "sell_allowed" if quantity > 0 else "buy_allowed"
    return not bool(dataset.resolved_array(side)[row, symbol])


def _has_admissible_exit(
    executor: MarketExecutor,
    *,
    row_index: int,
    symbol: int,
    quantity: Fraction,
    capacity: tuple[float, float, float, float | None],
    participation_limit: float,
) -> bool:
    """Probe one hypothetical fresh-pool MARKET reduction without placing it."""
    dataset = executor.dataset
    _, lot, minimum = executor._effective_rule_array_views(index=row_index)
    rule = executor.market_order_rule(symbol)
    size = abs(quantity)
    if rule is not None:
        size = min(size, exact_quantity(rule.maximum_quantity))
    requested = project_quantity(-size if quantity > 0 else size)
    if abs(requested) <= _LIQUIDITY_TOLERANCE:
        return False
    directions = np.zeros(dataset.n_symbols, dtype=np.float64)
    directions[symbol] = requested
    price = float(
        executor._round_prices(
            dataset.open[row_index], index=row_index, directions=directions
        )[symbol]
    )
    effective_minimum = executor._order_minimum_notional_for_symbol(
        symbol, reduce_only=True, ordinary_minimum=float(minimum[symbol])
    )
    volume, quote_capacity, reference_price, native_capacity = capacity
    multiplier = float(dataset.resolved_array("contract_multipliers")[symbol])
    (allocation,), _ = allocate_symbol_capacity(
        requests=(
            LiquidityRequest(
                # Local allocation key only; no real order or receipt is created.
                order_id="0" * 64,
                remaining_quantity=requested,
                execution_price=price,
                available_volume_fraction=1.0,
                priority=LiquidityPriority.MARKET,
                eligible_index=row_index,
                reduce_only=True,
                minimum_quantity=0.0 if rule is None else rule.minimum_quantity,
                maximum_quantity=None if rule is None else rule.maximum_quantity,
            ),
        ),
        processing_volume=volume,
        processing_market_notional=quote_capacity,
        processing_quantity_capacity=native_capacity,
        price=reference_price,
        contract_multiplier=multiplier,
        participation_limit=participation_limit,
        lot_size=float(lot[symbol]),
        minimum_notional=effective_minimum,
        initial_position=quantity,
    )
    return allocation.filled_quantity != 0.0


def _checked_modelled_exit_cost(
    cost: ExecutionCostConfig,
    *,
    notional: float,
    participation: float,
    fee: float,
    taker_fee: float,
    spread: float,
    expected_slippage: float,
) -> tuple[float, float]:
    """Keep the ordinary fill cost representability boundary without RNG."""
    if not math.isfinite(participation):
        raise ValueError("terminal residual participation is non-finite")
    if cost.multiplier == 0.0:
        return 0.0, 0.0
    impact = cost.impact_rate * math.sqrt(participation)
    if cost.impact_rate != 0.0 and impact == 0.0:
        raise ValueError("terminal residual impact cost cannot be represented")
    base_rate = (
        cost.fee_rate
        + fee
        + cost.taker_fee_rate
        + taker_fee
        + cost.spread_rate
        + spread
        + impact
        + expected_slippage
    )
    unit_cost = cost.multiplier * base_rate
    amount = notional * unit_cost
    if (
        not math.isfinite(base_rate)
        or not math.isfinite(unit_cost)
        or not math.isfinite(amount)
    ):
        raise ValueError("terminal residual modelled cost became non-finite")
    if (base_rate != 0.0 and unit_cost == 0.0) or (unit_cost != 0.0 and amount == 0.0):
        raise ValueError("terminal residual nonzero cost cannot be represented")
    return unit_cost, amount


def terminal_residual_exit_cost(
    executor: MarketExecutor,
    book: BookState,
    *,
    row_index: int,
) -> TerminalResidualExitCost:
    """Value the exit of every nonzero terminal quantity of ``book``.

    ``row_index`` is the final processed row (the book's mark row). A flat book
    returns a zero cost only after checking the account's symbol dimension and
    contract multipliers against the executor's dataset. Symbol ordering and
    the mark row remain the caller's responsibility. Unrepresentable nonzero
    modelled costs fail closed with ``ValueError``, rather than becoming a free
    mark or an overflow write-off.
    """

    if not isinstance(executor, MarketExecutor):
        raise TypeError("executor must be a MarketExecutor")
    dataset = executor.dataset
    execution_cost = executor.cost
    if not isinstance(book, BookState):
        raise TypeError("book must be a BookState")
    if (
        isinstance(row_index, bool)
        or not isinstance(row_index, int)
        or not 0 <= row_index < dataset.n_bars
    ):
        raise ValueError("row_index must be a Dataset row")
    position_values = np.asarray(book.position_values, dtype=np.float64)
    multipliers = dataset.resolved_array("contract_multipliers")
    # Mark notionals and exit capacity must describe the same account universe.
    if position_values.shape != (dataset.n_symbols,):
        raise ValueError("book quantities do not match market symbols")
    book_multipliers = book.contract_multipliers
    if book_multipliers is None or not np.array_equal(book_multipliers, multipliers):
        raise ValueError(
            "book contract_multipliers do not match market contract_multipliers"
        )
    opens = dataset.open[row_index]
    fee_rates = dataset.resolved_array("fee_rate")[row_index]
    taker_fee_rates = dataset.resolved_array("taker_fee_rate")[row_index]
    spread_rates = dataset.resolved_array("spread_rate")[row_index]
    symbol_limits = dataset.resolved_array("max_participation_rate")[row_index]
    slippage = _expected_slippage_rate(execution_cost)
    symbols: list[TerminalResidualSymbolCost] = []
    total = 0.0
    for index, value in enumerate(book.exact_quantities):
        quantity = Fraction(value)
        if quantity == 0:
            continue
        mark_value = float(position_values[index])
        notional = abs(mark_value)
        open_notional = (
            abs(float(quantity)) * float(opens[index]) * float(multipliers[index])
        )
        if not math.isfinite(notional) or not math.isfinite(open_notional):
            raise ValueError("terminal residual notional is non-finite")
        participation: float | None = None
        unit_cost: float | None = None
        method = "write_off"
        exit_cost = notional
        if not _exit_blocked(dataset, row=row_index, symbol=index, quantity=quantity):
            capacity = _capacity_reference_for_symbol(
                dataset,
                processing_index=row_index,
                processing_open_prices=opens,
                symbol=index,
                processing_bar_volume_capacity=(
                    execution_cost.processing_bar_volume_capacity
                ),
            )
            _, capacity_notional, _, native_capacity = capacity
            symbol_limit = float(symbol_limits[index])
            limit = min(execution_cost.max_participation_rate, symbol_limit)
            capacity_ok = (
                math.isfinite(capacity_notional)
                and capacity_notional > 0.0
                and math.isfinite(limit)
                and limit > 0.0
                and (
                    native_capacity is None
                    or (math.isfinite(native_capacity) and native_capacity > 0.0)
                )
            )
            if capacity_ok and _has_admissible_exit(
                executor,
                row_index=row_index,
                symbol=index,
                quantity=quantity,
                capacity=capacity,
                participation_limit=limit,
            ):
                ratio = max(notional, open_notional) / capacity_notional
                if native_capacity is not None:
                    ratio = max(ratio, abs(float(quantity)) / native_capacity)
                unit_cost, exit_cost = _checked_modelled_exit_cost(
                    execution_cost,
                    notional=notional,
                    participation=ratio,
                    fee=float(fee_rates[index]),
                    taker_fee=float(taker_fee_rates[index]),
                    spread=float(spread_rates[index]),
                    expected_slippage=slippage,
                )
                participation = ratio
                method = "modelled_taker_exit"
        if not math.isfinite(exit_cost) or exit_cost < 0.0:
            raise ValueError("terminal residual exit cost is invalid")
        total += exit_cost
        symbols.append(
            TerminalResidualSymbolCost(
                symbol_index=index,
                exact_quantity=str(quantity),
                mark_value=mark_value,
                notional=notional,
                participation=participation,
                unit_cost=unit_cost,
                exit_cost=exit_cost,
                method=method,
            )
        )
    if not math.isfinite(total):
        raise ValueError("terminal residual exit cost is non-finite")
    return TerminalResidualExitCost(
        row_index=row_index, symbols=tuple(symbols), total_exit_cost=total
    )


__all__ = [
    "TERMINAL_RESIDUAL_EXIT_COST_SCHEMA",
    "TerminalResidualExitCost",
    "TerminalResidualSymbolCost",
    "terminal_residual_exit_cost",
]
