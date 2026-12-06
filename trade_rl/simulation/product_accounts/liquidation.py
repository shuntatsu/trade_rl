"""Explicit, deterministic forced reduction of a linear futures account.

One caller-observed mark and one contract per event. The caller supplies an
adverse executable price and capacity; this module does not discover fills,
choose a venue liquidation priority or reconstruct an intrabar event path.
All wallet changes go through FuturesAccount.fill and maintenance uses the
existing product-margin owner. Uniform or progressive nondecreasing rates
make the maintenance surplus concave in the count of closed lots.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    symbol,
)
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

_MAX_LOTS = 2**63 - 1
_SCHEMA = "linear_futures_liquidation_receipt_v1"
LiquidationStatus = Literal["restored", "still_breached", "flat", "default"]


@dataclass(frozen=True, slots=True)
class LiquidationRule:
    """Exact quote-fee and contract-lot policy, pinned to observed indices."""

    symbol: str
    quote_currency: str
    lot_size: Fraction
    execution_fee_rate: Fraction
    liquidation_fee_rate: Fraction
    source_sha256: str
    dataset_id: str
    known_at_index: int
    effective_from_index: int
    valid_until_index: int

    def __post_init__(self) -> None:
        symbol(self.symbol)
        symbol(self.quote_currency)
        amount(self.lot_size, "liquidation lot size", positive=True)
        amount(self.execution_fee_rate, "execution fee rate", nonnegative=True)
        amount(self.liquidation_fee_rate, "liquidation fee rate", nonnegative=True)
        if self.execution_fee_rate + self.liquidation_fee_rate > 1:
            raise ValueError("combined liquidation fee rate exceeds one")
        for name in ("dataset_id", "source_sha256"):
            value = getattr(self, name)
            if type(value) is not str or value == "0" * 64:
                raise ValueError(f"liquidation rule {name} must be a non-null digest")
            require_sha256(value, field=f"liquidation rule {name}")
        for index in (
            self.known_at_index,
            self.effective_from_index,
            self.valid_until_index,
        ):
            revision(index)
        if (
            max(self.known_at_index, self.effective_from_index)
            >= self.valid_until_index
        ):
            raise ValueError("liquidation rule validity interval is empty")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "linear_futures_liquidation_rule_v1",
            "symbol": self.symbol,
            "quote_currency": self.quote_currency,
            "lot_size": str(self.lot_size),
            "execution_fee_rate": str(self.execution_fee_rate),
            "liquidation_fee_rate": str(self.liquidation_fee_rate),
            "source_sha256": self.source_sha256,
            "dataset_id": self.dataset_id,
            "known_at_index": self.known_at_index,
            "effective_from_index": self.effective_from_index,
            "valid_until_index": self.valid_until_index,
            "selection": "smallest_whole_lot_to_strict_maintenance_or_capacity",
            "order_semantics": "cancel_all_before_forced_reduction",
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class LiquidationResult:
    """Transition result; verification replays the receipt from the prior state."""

    before_digest: str
    policy_digest: str
    processing_index: int
    execution_price: Fraction
    max_executable_quantity: Fraction
    after: FuturesMarginAccount
    closed_quantity: Fraction  # signed fill, not absolute inventory removed
    execution_fee_quote: Fraction
    liquidation_fee_quote: Fraction
    cancelled_order_ids: tuple[str, ...]
    status: LiquidationStatus
    residual_debt_quote: Fraction  # realized debt only once all positions are flat

    def payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "before_digest": self.before_digest,
            "after_digest": self.after.digest,
            "policy_digest": self.policy_digest,
            "processing_index": self.processing_index,
            "execution_price": str(self.execution_price),
            "max_executable_quantity": str(self.max_executable_quantity),
            "closed_quantity": str(self.closed_quantity),
            "execution_fee_quote": str(self.execution_fee_quote),
            "liquidation_fee_quote": str(self.liquidation_fee_quote),
            "cancelled_order_ids": list(self.cancelled_order_ids),
            "status": self.status,
            "residual_debt_quote": str(self.residual_debt_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _surplus(state: FuturesMarginAccount) -> Fraction:
    margin = state.margin
    return margin.maintenance_equity - margin.maintenance_quote


def _healthy(state: FuturesMarginAccount) -> bool:
    return _surplus(state) > 0


def liquidate_futures(
    state: FuturesMarginAccount,
    rule: LiquidationRule,
    *,
    processing_index: int,
    execution_price: Fraction,
    max_executable_quantity: Fraction,
) -> LiquidationResult:
    """Apply the minimum restoring whole-lot reduction or the available cap.

    Never use unexecuted order proceeds. Cancel all pending reservations before
    a forced fill; preserve the old snapshot and the existing funding barrier.
    If restoration is impossible at this price/capacity, reduce by the cap and
    expose the remaining breach or realized debt. No price/capacity inference.
    """
    if type(state) is not FuturesMarginAccount or type(rule) is not LiquidationRule:
        raise ValueError("liquidation requires native account and rule")
    if state.hyperliquid_rules is not None:
        raise ValueError(
            "Hyperliquid requires its venue-specific liquidation target, not generic minimum-lot liquidation"
        )
    if revision(processing_index) != state.mark_index:
        raise ValueError("liquidation must use current observed mark index")
    if (
        rule.dataset_id != state.dataset_id
        or rule.quote_currency != state.account.quote_currency
        or not max(rule.known_at_index, rule.effective_from_index)
        <= processing_index
        < rule.valid_until_index
    ):
        raise ValueError("liquidation rule is not valid for this account and mark")
    amount(execution_price, "liquidation execution price", positive=True)
    amount(max_executable_quantity, "liquidation capacity", nonnegative=True)
    if not state.margin.maintenance_breached:
        raise ValueError("liquidation requires a maintenance breach")
    index = state.account._index(rule.symbol)
    position = state.account.positions[index]
    if not position.quantity:
        raise ValueError("liquidation symbol must have a nonflat position")
    if (position.quantity > 0 and execution_price > position.mark_price) or (
        position.quantity < 0 and execution_price < position.mark_price
    ):
        raise ValueError("liquidation execution price must be adverse or at mark")
    lots = min(abs(position.quantity), max_executable_quantity) // rule.lot_size
    if lots > _MAX_LOTS:
        raise ValueError("liquidation lot count exceeds bounded search")
    direction = -1 if position.quantity > 0 else 1

    book = state.order_book
    cancelled = tuple(order.order_id for order in book.active_orders)
    for order in book.active_orders:
        book = book.replace(
            order.cancel(
                processing_index=processing_index, reason="liquidation_cancelled"
            )
        )
    cleared = replace(state, order_book=book, reservations=())

    def candidate(
        count: int,
    ) -> tuple[FuturesMarginAccount, Fraction, Fraction, Fraction]:
        if not count:
            return cleared, ZERO, ZERO, ZERO
        quantity = amount(
            direction * count * rule.lot_size, "liquidation fill quantity"
        )
        notional = amount(
            abs(quantity) * position.contract.multiplier * execution_price,
            "liquidation fill notional",
            positive=True,
        )
        execution_fee = amount(
            notional * rule.execution_fee_rate,
            "liquidation execution fee",
            nonnegative=True,
        )
        liquidation_fee = amount(
            notional * rule.liquidation_fee_rate,
            "liquidation surcharge",
            nonnegative=True,
        )
        account = cleared.account.fill(
            rule.symbol, quantity, execution_price, execution_fee + liquidation_fee
        )
        return (
            replace(cleared, account=account),
            quantity,
            execution_fee,
            liquidation_fee,
        )

    maximum = candidate(lots)
    chosen = maximum
    upper = lots
    if lots and state.margin_schedule is not None and not _healthy(maximum[0]):
        # Progressive nondecreasing marginal maintenance slopes make the
        # remaining-notional requirement convex in the closed lot count.
        # Equity at the fixed execution price and fee rate is affine, so
        # surplus is concave. The positive region can be interior even
        # when full liquidation would leave debt. Find the first maximum
        # by the sign of the exact discrete slope; at most logarithmic work.
        low, high = 0, lots
        while low < high:
            middle = (low + high) // 2
            if _surplus(candidate(middle)[0]) < _surplus(candidate(middle + 1)[0]):
                low = middle + 1
            else:
                high = middle
        upper = low
    if upper and _healthy(candidate(upper)[0]):
        # Concavity guarantees one contiguous positive region. From the
        # breached start to this positive endpoint find its first lot.
        low, high = 0, upper
        while low + 1 < high:
            middle = (low + high) // 2
            if _healthy(candidate(middle)[0]):
                high = middle
            else:
                low = middle
        chosen = candidate(high)
        if not _healthy(chosen[0]) or _healthy(candidate(high - 1)[0]):
            raise ValueError("liquidation minimum-lot proof failed")

    after, closed, execution_fee, liquidation_fee = chosen
    flat = all(not p.quantity for p in after.account.positions)
    debt = max(-after.account.wallet_quote, ZERO) if flat else ZERO
    status: LiquidationStatus
    if flat:
        status = "default" if debt else "flat"
    else:
        status = "restored" if _healthy(after) else "still_breached"
    return LiquidationResult(
        state.digest,
        rule.digest,
        processing_index,
        execution_price,
        max_executable_quantity,
        after,
        closed,
        execution_fee,
        liquidation_fee,
        cancelled,
        status,
        debt,
    )


def verify_liquidation_receipt(
    before: FuturesMarginAccount,
    rule: LiquidationRule,
    payload: object,
    *,
    expected_digest: str,
) -> LiquidationResult:
    """Recompute a receipt from authoritative prior state and pinned policy."""
    p = record(
        payload,
        {
            "schema",
            "before_digest",
            "after_digest",
            "policy_digest",
            "processing_index",
            "execution_price",
            "max_executable_quantity",
            "closed_quantity",
            "execution_fee_quote",
            "liquidation_fee_quote",
            "cancelled_order_ids",
            "status",
            "residual_debt_quote",
        },
        field="liquidation receipt",
    )
    # Do not invoke foreign JSON conversion/equality hooks on caller fields.
    text_fields = set(p) - {"processing_index", "cancelled_order_ids"}
    if (
        any(type(p[name]) is not str for name in text_fields)
        or type(p["cancelled_order_ids"]) is not list
        or any(type(value) is not str for value in p["cancelled_order_ids"])
        or type(expected_digest) is not str
        or p["schema"] != _SCHEMA
    ):
        raise ValueError("liquidation receipt has invalid native fields")
    if (
        type(before) is not FuturesMarginAccount
        or type(rule) is not LiquidationRule
        or p["before_digest"] != before.digest
        or p["policy_digest"] != rule.digest
    ):
        raise ValueError("liquidation receipt identity mismatch")
    try:
        result = liquidate_futures(
            before,
            rule,
            processing_index=revision(p["processing_index"]),
            execution_price=fraction(
                p["execution_price"], "liquidation execution price"
            ),
            max_executable_quantity=fraction(
                p["max_executable_quantity"], "liquidation capacity"
            ),
        )
        require_payload(result.payload(), payload, expected_digest)
    except ValueError as error:
        raise ValueError("liquidation receipt verification failed") from error
    return result


@dataclass(frozen=True, slots=True)
class HyperliquidBookLiquidationResult:
    """One local book-capacity model receipt; never a real order or vault transfer."""

    before_digest: str
    symbol: str
    execution_price: Fraction
    max_executable_quantity: Fraction
    taker_fee_rate: Fraction
    requested_quantity: Fraction
    filled_quantity: Fraction
    ordinary_fee_quote: Fraction
    cancelled_order_ids: tuple[str, ...]
    after: FuturesMarginAccount
    status: LiquidationStatus
    residual_debt_quote: Fraction
    backstop_threshold_crossed: bool
    clearance_fee_quote: Fraction = ZERO
    owner_prior_partial_block_ms: int | None = None

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "hyperliquid_local_book_liquidation_v1",
            "before_digest": self.before_digest,
            "after_digest": self.after.digest,
            "policy_digest": self.after.policy_digest,
            "symbol": self.symbol,
            "execution_price": str(self.execution_price),
            "max_executable_quantity": str(self.max_executable_quantity),
            "taker_fee_rate": str(self.taker_fee_rate),
            "requested_quantity": str(self.requested_quantity),
            "filled_quantity": str(self.filled_quantity),
            "ordinary_fee_quote": str(self.ordinary_fee_quote),
            "clearance_fee_quote": str(self.clearance_fee_quote),
            "cancelled_order_ids": list(self.cancelled_order_ids),
            "status": self.status,
            "residual_debt_quote": str(self.residual_debt_quote),
            "backstop_threshold_crossed": self.backstop_threshold_crossed,
        }
        if self.owner_prior_partial_block_ms is not None:
            payload.update(
                schema="hyperliquid_local_owner_cooldown_book_liquidation_v1",
                owner_prior_partial_block_ms=self.owner_prior_partial_block_ms,
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def simulate_hyperliquid_book_liquidation(
    state: FuturesMarginAccount,
    name: str,
    *,
    execution_price: Fraction,
    max_executable_quantity: Fraction,
    taker_fee_rate: Fraction,
    owner_prior_partial_block_ms: int | None = None,
) -> HyperliquidBookLiquidationResult:
    """Apply one conservative local capacity model at the observed event.

    Caller supplies causal simulated price, executable capacity and normal
    fee rate; no order-book or venue fill is inferred. Cancel all pending
    orders, round capacity down to lots, and record one attempt even if no
    fill occurs. Only an actual reduction leaving inventory starts cooldown.
    Vault transfer and exact venue multi-symbol/block ordering are excluded.
    """
    if type(state) is not FuturesMarginAccount or state.hyperliquid_rules is None:
        raise ValueError("local book liquidation requires Hyperliquid rules")
    amount(execution_price, "local liquidation execution price", positive=True)
    amount(max_executable_quantity, "local liquidation capacity", nonnegative=True)
    amount(taker_fee_rate, "local liquidation ordinary fee rate", nonnegative=True)
    if taker_fee_rate > 1:
        raise ValueError("local liquidation ordinary fee rate exceeds one")
    target = state.hyperliquid_liquidation_target(
        name, owner_prior_partial_block_ms=owner_prior_partial_block_ms
    )
    if not target.requested_quantity:
        raise ValueError("local liquidation requires a maintenance breach")
    position = state.account.positions[state.account._index(name)]
    lot = state.hyperliquid_rules.asset(name).lot_size
    units = min(abs(target.requested_quantity), max_executable_quantity) // lot
    if units > _MAX_LOTS:
        raise ValueError("local liquidation lot count exceeds bound")
    quantity = amount(
        (-1 if position.quantity > 0 else 1) * units * lot, "local liquidation fill"
    )
    fee = amount(
        abs(quantity) * execution_price * taker_fee_rate,
        "local liquidation ordinary fee",
        nonnegative=True,
    )
    book = state.order_book
    cancelled = tuple(order.order_id for order in book.active_orders)
    for order in book.active_orders:
        book = book.replace(
            order.cancel(
                processing_index=state.mark_index, reason="liquidation_cancelled"
            )
        )
    account = state.account
    if quantity:
        account = account.fill(name, quantity, execution_price, fee)
    assert state.mark_time_ns is not None
    block_ms = state.mark_time_ns // 1_000_000
    partial_ms = state.hyperliquid_last_partial_ms
    if quantity and position.quantity + quantity:
        partial_ms = block_ms
    after = replace(
        state,
        account=account,
        order_book=book,
        reservations=(),
        hyperliquid_last_attempt_ms=block_ms,
        hyperliquid_last_partial_ms=partial_ms,
    )
    margin = after.margin
    flat = not margin.gross_notional_quote
    debt = max(-account.wallet_quote, ZERO) if flat else ZERO
    status: LiquidationStatus
    if flat:
        status = "default" if debt else "flat"
    else:
        status = "still_breached" if margin.maintenance_breached else "restored"
    return HyperliquidBookLiquidationResult(
        before_digest=state.digest,
        symbol=name,
        execution_price=execution_price,
        max_executable_quantity=max_executable_quantity,
        taker_fee_rate=taker_fee_rate,
        requested_quantity=target.requested_quantity,
        filled_quantity=quantity,
        ordinary_fee_quote=fee,
        cancelled_order_ids=cancelled,
        after=after,
        status=status,
        residual_debt_quote=debt,
        backstop_threshold_crossed=not flat
        and 3 * margin.equity_quote < 2 * margin.maintenance_quote,
        owner_prior_partial_block_ms=owner_prior_partial_block_ms,
    )


def verify_hyperliquid_book_liquidation_receipt(
    before: FuturesMarginAccount, payload: object, *, expected_digest: str
) -> HyperliquidBookLiquidationResult:
    """Recompute the local capacity-model event from its pinned prior snapshot."""
    owner = (
        type(payload) is dict
        and type(payload.get("schema")) is str
        and payload["schema"] == "hyperliquid_local_owner_cooldown_book_liquidation_v1"
    )
    p = record(
        payload,
        {
            "schema",
            "before_digest",
            "after_digest",
            "policy_digest",
            "symbol",
            "execution_price",
            "max_executable_quantity",
            "taker_fee_rate",
            "requested_quantity",
            "filled_quantity",
            "ordinary_fee_quote",
            "clearance_fee_quote",
            "cancelled_order_ids",
            "status",
            "residual_debt_quote",
            "backstop_threshold_crossed",
        }
        | ({"owner_prior_partial_block_ms"} if owner else set()),
        field="Hyperliquid liquidation receipt",
    )
    text_fields = set(p) - {
        "cancelled_order_ids",
        "backstop_threshold_crossed",
        "owner_prior_partial_block_ms",
    }
    if (
        any(type(p[name]) is not str for name in text_fields)
        or type(p["backstop_threshold_crossed"]) is not bool
        or type(p["cancelled_order_ids"]) is not list
        or any(type(v) is not str for v in p["cancelled_order_ids"])
        or type(expected_digest) is not str
        or p["schema"]
        not in (
            "hyperliquid_local_book_liquidation_v1",
            "hyperliquid_local_owner_cooldown_book_liquidation_v1",
        )
        or type(before) is not FuturesMarginAccount
        or p["before_digest"] != before.digest
        or p["policy_digest"] != before.policy_digest
    ):
        raise ValueError(
            "Hyperliquid liquidation receipt identity or native fields differ"
        )
    try:
        result = simulate_hyperliquid_book_liquidation(
            before,
            p["symbol"],
            execution_price=fraction(
                p["execution_price"], "liquidation execution price"
            ),
            max_executable_quantity=fraction(
                p["max_executable_quantity"], "liquidation capacity"
            ),
            taker_fee_rate=fraction(
                p["taker_fee_rate"], "liquidation ordinary fee rate"
            ),
            owner_prior_partial_block_ms=revision(p["owner_prior_partial_block_ms"])
            if owner
            else None,
        )
        require_payload(result.payload(), payload, expected_digest)
    except ValueError as error:
        raise ValueError(
            "Hyperliquid liquidation receipt verification failed"
        ) from error
    return result
