"""Nonzero exact book inventory must not disappear from valuation."""

import math
from fractions import Fraction

import numpy as np
import pytest

from trade_rl.simulation.accounting import BookState

_TINY = math.ulp(0.0)


def _book(n_symbols: int, sign: int, factor: float) -> BookState:
    quantities = np.zeros(n_symbols)
    quantities[0] = sign * _TINY
    marks = np.ones(n_symbols)
    marks[0] = 1e307
    book = BookState(quantities, 1e-16, marks, 2e-16)
    factors = np.ones(n_symbols)
    factors[0] = factor
    book.apply_split(factors)
    return book


def _fill(
    book: BookState, sign: int, *, cost: float = 0.0, turnover: float = 0.0
) -> None:
    book.execute_fill(
        symbol_index=0,
        quantity=-sign * _TINY,
        lot_size=_TINY,
        lot_count=-sign,
        fill_prices=book.mark_prices,
        cost_amount=cost,
        turnover=turnover,
    )


@pytest.mark.parametrize("n_symbols", [1, 9])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_fill_rejects_hidden_exact_residual_atomically(
    n_symbols: int, sign: int, mode: str
) -> None:
    book = _book(n_symbols, sign, 1.5)
    before = book.clone()
    # Literal decimal oracle: 7.5e-324 minus 5e-324 is nonzero,
    # below the smallest conservatively reportable positive quantity.
    assert before.exact_quantities[0] == sign * Fraction("7.5e-324")
    assert before.position_values[0] != 0.0
    with (
        np.errstate(all=mode),
        pytest.raises(ValueError, match="nonzero.*quantity.*represented"),
    ):
        _fill(book, sign, cost=1e-18, turnover=0.2)
    assert book.exact_quantities == before.exact_quantities
    np.testing.assert_array_equal(book.quantities, before.quantities)
    np.testing.assert_array_equal(book.mark_prices, before.mark_prices)
    assert book.cash == before.cash
    assert book.portfolio_value == before.portfolio_value
    assert book.total_cost == before.total_cost
    assert book.turnover_total == before.turnover_total
    assert book.fill_count == before.fill_count
    assert book.rebalance_events == before.rebalance_events
    assert book.peak_value == before.peak_value
    assert book.max_drawdown == before.max_drawdown
    assert book.termination_reason == before.termination_reason


@pytest.mark.parametrize("sign", [1, -1])
def test_existing_exact_dust_is_preserved_by_unrelated_fill(sign: int) -> None:
    dust = sign * Fraction("2.5e-324")
    book = BookState(
        np.array([0.0, 0.0]),
        1000.0,
        np.array([1e307, 100.0]),
        1000.0,
        _exact_quantities=(str(dust), "0"),
    ).clone()
    book.execute_fill(
        symbol_index=1,
        quantity=1.0,
        fill_prices=book.mark_prices,
        cost_amount=0.0,
        turnover=0.1,
    )
    assert book.exact_quantities == (dust, Fraction(1))
    np.testing.assert_array_equal(book.quantities, [0.0, 1.0])
    assert book.cash == 900.0
    assert book.portfolio_value == 1000.0


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("factor", [1.0, 2.0])
@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_fill_keeps_exact_zero_and_representable_residual(
    sign: int, factor: float, mode: str
) -> None:
    book = _book(1, sign, factor)
    with np.errstate(all=mode):
        _fill(book, sign)
    assert book.exact_quantities == (sign * Fraction("5e-324") * (int(factor) - 1),)
    assert book.quantities[0] == sign * _TINY * (factor - 1.0)
    assert (book.position_values[0] == 0.0) == (factor == 1.0)
    assert book.clone().exact_quantities == book.exact_quantities
