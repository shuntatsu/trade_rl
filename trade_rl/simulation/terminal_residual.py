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
  side-restricted symbol, zero or unavailable capacity), the whole gross mark
  notional is written off.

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
from trade_rl.simulation.execution import ExecutionCostConfig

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


def terminal_residual_exit_cost(
    dataset: MarketDataset,
    execution_cost: ExecutionCostConfig,
    book: BookState,
    *,
    row_index: int,
) -> TerminalResidualExitCost:
    """Value the exit of every nonzero terminal quantity of ``book``.

    ``row_index`` is the final processed row (the book's mark row). A flat book
    returns a zero cost. Non-finite inputs fail closed with ``ValueError``.
    """

    if not isinstance(dataset, MarketDataset):
        raise TypeError("dataset must be a MarketDataset")
    if not isinstance(execution_cost, ExecutionCostConfig):
        raise TypeError("execution_cost must be an ExecutionCostConfig")
    if not isinstance(book, BookState):
        raise TypeError("book must be a BookState")
    if (
        isinstance(row_index, bool)
        or not isinstance(row_index, int)
        or not 0 <= row_index < dataset.n_bars
    ):
        raise ValueError("row_index must be a Dataset row")
    position_values = np.asarray(book.position_values, dtype=np.float64)
    opens = dataset.open[row_index]
    multipliers = dataset.resolved_array("contract_multipliers")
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
            _, capacity_notional, _, native_capacity = _capacity_reference_for_symbol(
                dataset,
                processing_index=row_index,
                processing_open_prices=opens,
                symbol=index,
                processing_bar_volume_capacity=(
                    execution_cost.processing_bar_volume_capacity
                ),
            )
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
            if capacity_ok:
                ratio = max(notional, open_notional) / capacity_notional
                if native_capacity is not None:
                    ratio = max(ratio, abs(float(quantity)) / native_capacity)
                rate = execution_cost.multiplier * (
                    execution_cost.fee_rate
                    + float(fee_rates[index])
                    + execution_cost.taker_fee_rate
                    + float(taker_fee_rates[index])
                    + execution_cost.spread_rate
                    + float(spread_rates[index])
                    + execution_cost.impact_rate * math.sqrt(ratio)
                    + slippage
                )
                modelled = notional * rate
                if math.isfinite(ratio) and math.isfinite(modelled):
                    participation = ratio
                    unit_cost = rate
                    exit_cost = modelled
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
