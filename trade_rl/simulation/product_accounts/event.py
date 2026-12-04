"""Pinned offline Hyperliquid event transition shared by local simulation consumers.

Only the current observed event is passed in. Prices and shared per-symbol
capacity are explicit synthetic execution inputs, not an order-book reconstruction.
The immutable product account remains the only monetary state owner.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import TimeInForce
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
from trade_rl.simulation.product_accounts.hyperliquid import (
    HOUR_NS,
    HyperliquidFundingEvent,
    _coin,
)
from trade_rl.simulation.product_accounts.liquidation import (
    HyperliquidBookLiquidationResult,
    simulate_hyperliquid_book_liquidation,
)
from trade_rl.simulation.product_accounts.reservation import (
    AdmissionCode,
    FuturesAdmissionError,
    FuturesMarginAccount,
    _remaining,
)
from trade_rl.simulation.quantities import project_quantity

_MS_NS = 1_000_000
_MAX_LOTS = 2**63 - 1


def _digest(value: str, field: str) -> None:
    if type(value) is not str or value == "0" * 64:
        raise ValueError(f"{field} requires a non-null digest")
    require_sha256(value, field=field)


@dataclass(frozen=True, slots=True)
class HyperliquidMarketRow:
    symbol: str
    mark_price: Fraction
    buy_price: Fraction
    sell_price: Fraction
    executable_quantity: Fraction
    taker_fee_rate: Fraction

    def __post_init__(self) -> None:
        _coin(self.symbol)
        for price in (self.mark_price, self.buy_price, self.sell_price):
            amount(price, "observed market price", positive=True)
        if self.sell_price > self.buy_price:
            raise ValueError("local executable sell price exceeds buy price")
        amount(self.executable_quantity, "shared executable quantity", nonnegative=True)
        amount(self.taker_fee_rate, "ordinary fee rate", nonnegative=True)
        if self.taker_fee_rate > 1:
            raise ValueError("ordinary fee rate exceeds one")

    def payload(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "mark_price": str(self.mark_price),
            "buy_price": str(self.buy_price),
            "sell_price": str(self.sell_price),
            "executable_quantity": str(self.executable_quantity),
            "taker_fee_rate": str(self.taker_fee_rate),
        }

    @classmethod
    def from_payload(cls, value: object) -> HyperliquidMarketRow:
        p = record(
            value,
            {
                "symbol",
                "mark_price",
                "buy_price",
                "sell_price",
                "executable_quantity",
                "taker_fee_rate",
            },
            field="observed market row",
        )
        return cls(
            p["symbol"],
            fraction(p["mark_price"], "mark price"),
            fraction(p["buy_price"], "buy price"),
            fraction(p["sell_price"], "sell price"),
            fraction(p["executable_quantity"], "executable quantity"),
            fraction(p["taker_fee_rate"], "taker fee rate"),
        )


@dataclass(frozen=True, slots=True)
class HyperliquidMarketEvent:
    dataset_id: str
    rules_digest: str
    source_sha256: str
    index: int
    timestamp_ns: int
    available_at_ns: int
    rows: tuple[HyperliquidMarketRow, ...]
    funding: tuple[HyperliquidFundingEvent, ...]

    def __post_init__(self) -> None:
        for name in ("dataset_id", "rules_digest", "source_sha256"):
            _digest(getattr(self, name), name)
        revision(self.index)
        revision(self.timestamp_ns)
        revision(self.available_at_ns)
        if self.timestamp_ns % _MS_NS or self.available_at_ns > self.timestamp_ns:
            raise ValueError("event requires a causal millisecond-aligned timestamp")
        roster(self.rows, HyperliquidMarketRow, field="event market roster")
        roster(
            self.funding,
            HyperliquidFundingEvent,
            field="event funding roster",
            empty=True,
        )
        symbols = tuple(row.symbol for row in self.rows)
        if len(set(symbols)) != len(symbols):
            raise ValueError("duplicate market roster symbol")
        if self.timestamp_ns % HOUR_NS:
            if self.funding:
                raise ValueError("funding outside hourly boundary")
        elif tuple(f.symbol for f in self.funding) != symbols:
            raise ValueError("hourly funding requires complete ordered market roster")
        for f in self.funding:
            if f.timestamp_ns != self.timestamp_ns or f.dataset_id != self.dataset_id:
                raise ValueError("funding event does not bind market dataset and time")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_observed_market_event_v1",
            "dataset_id": self.dataset_id,
            "rules_digest": self.rules_digest,
            "source_sha256": self.source_sha256,
            "index": self.index,
            "timestamp_ns": self.timestamp_ns,
            "available_at_ns": self.available_at_ns,
            "rows": [row.payload() for row in self.rows],
            "funding": [f.payload() for f in self.funding],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> HyperliquidMarketEvent:
        p = record(
            value,
            {
                "schema",
                "dataset_id",
                "rules_digest",
                "source_sha256",
                "index",
                "timestamp_ns",
                "available_at_ns",
                "rows",
                "funding",
            },
            field="market event",
        )
        if p["schema"] != "hyperliquid_observed_market_event_v1":
            raise ValueError("unsupported market event schema")
        funding = []
        for entry in rows(p["funding"], field="event funding", empty=True):
            f = record(
                entry,
                {
                    "schema",
                    "dataset_id",
                    "symbol",
                    "timestamp_ns",
                    "oracle_price",
                    "hourly_rate",
                },
                field="event funding row",
            )
            if f["schema"] != "hyperliquid_observed_hourly_funding_v1":
                raise ValueError("unsupported funding event schema")
            funding.append(
                HyperliquidFundingEvent(
                    f["dataset_id"],
                    f["symbol"],
                    revision(f["timestamp_ns"]),
                    fraction(f["oracle_price"], "oracle price"),
                    fraction(f["hourly_rate"], "hourly funding rate"),
                )
            )
        event = cls(
            p["dataset_id"],
            p["rules_digest"],
            p["source_sha256"],
            revision(p["index"]),
            revision(p["timestamp_ns"]),
            revision(p["available_at_ns"]),
            tuple(
                HyperliquidMarketRow.from_payload(r)
                for r in rows(p["rows"], field="market rows")
            ),
            tuple(funding),
        )
        require_payload(event.payload(), value, expected_digest)
        return event


@dataclass(frozen=True, slots=True)
class HyperliquidFillLimits:
    """Exact decision-bound risk ceilings, rechecked against actual post-fill equity."""

    max_gross: Fraction
    max_abs_weight: Fraction

    def __post_init__(self) -> None:
        amount(self.max_gross, "fill gross ceiling", nonnegative=True)
        amount(self.max_abs_weight, "fill symbol ceiling", nonnegative=True)
        if not self.max_abs_weight <= self.max_gross <= 10:
            raise ValueError("invalid fill risk limits")

    def require(self, state: FuturesMarginAccount) -> None:
        equity = state.account.equity_quote
        notionals = tuple(abs(p.mark_notional) for p in state.account.positions)
        self._require_exposures(equity, notionals)

    def _require_exposures(
        self, equity: Fraction, notionals: tuple[Fraction, ...]
    ) -> None:
        if (
            equity <= 0
            or sum(notionals, ZERO) > equity * self.max_gross
            or any(n > equity * self.max_abs_weight for n in notionals)
        ):
            raise FuturesAdmissionError(
                "hard_risk", "actual fill exceeds hard exposure risk limits"
            )

    def payload(self) -> dict[str, str]:
        return {
            "max_gross": str(self.max_gross),
            "max_abs_weight": str(self.max_abs_weight),
        }


FillOutcome = Literal["filled", "no_capacity"] | AdmissionCode


@dataclass(frozen=True, slots=True)
class HyperliquidOrdinaryFill:
    order_id: str
    symbol: str
    outcome: FillOutcome
    quantity: Fraction
    simulated_price: Fraction
    fee_quote: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "outcome": self.outcome,
            "quantity": str(self.quantity),
            "simulated_price": str(self.simulated_price),
            "fee_quote": str(self.fee_quote),
        }


@dataclass(frozen=True, slots=True)
class _PartitionFillContext:
    """Exact outside-scope marked equity and gross components at scope entry.

    The partition event owner constructs this from all current marked scopes;
    a standalone child receipt cannot authenticate its parent context.
    """

    limits: HyperliquidFillLimits
    outside_equity_quote: Fraction
    outside_abs_notionals_quote: tuple[Fraction, ...]

    def require(self, candidate: FuturesMarginAccount) -> None:
        equity = amount(
            self.outside_equity_quote + candidate.account.equity_quote,
            "actual partition equity",
        )
        notionals = self.outside_abs_notionals_quote + tuple(
            abs(p.mark_notional) for p in candidate.account.positions
        )
        self.limits._require_exposures(equity, notionals)

    def payload(self) -> dict[str, object]:
        return {
            "limits": self.limits.payload(),
            "outside_equity_quote": str(self.outside_equity_quote),
            "outside_abs_notionals_quote": [
                str(n) for n in self.outside_abs_notionals_quote
            ],
        }


@dataclass(frozen=True, slots=True)
class HyperliquidEventResult:
    before_digest: str
    event_digest: str
    after: FuturesMarginAccount
    fills: tuple[HyperliquidOrdinaryFill, ...]
    expired_order_ids: tuple[str, ...]
    remaining_capacity: tuple[Fraction, ...]
    liquidation: HyperliquidBookLiquidationResult | None
    net_equity_delta_quote: Fraction
    fill_limits: HyperliquidFillLimits | None = None
    partition_fill_context: _PartitionFillContext | None = None

    @property
    def reward(self) -> Fraction:
        """Exact fixed-initial-capital increment; not a terminal settlement."""
        return amount(
            self.net_equity_delta_quote / self.after.account.initial_wallet_quote,
            "event reward",
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "hyperliquid_local_event_receipt_v1"
            if self.fill_limits is None
            else "hyperliquid_local_event_risk_receipt_v1",
            "before_digest": self.before_digest,
            "event_digest": self.event_digest,
            "after_digest": self.after.digest,
            "fills": [f.payload() for f in self.fills],
            "expired_order_ids": list(self.expired_order_ids),
            "remaining_capacity": [str(v) for v in self.remaining_capacity],
            "liquidation": None
            if self.liquidation is None
            else self.liquidation.payload(),
            "net_equity_delta_quote": str(self.net_equity_delta_quote),
            "reward": str(self.reward),
        }
        if self.fill_limits is not None:
            payload["fill_limits"] = self.fill_limits.payload()
        if self.partition_fill_context is not None:
            payload["schema"] = "hyperliquid_local_partition_scope_risk_receipt_v1"
            payload["partition_fill_context"] = self.partition_fill_context.payload()
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def advance_hyperliquid_event(
    before: FuturesMarginAccount,
    event: HyperliquidMarketEvent,
    *,
    expected_event_digest: str,
    fill_limits: HyperliquidFillLimits | None = None,
) -> HyperliquidEventResult:
    """Mark, settle prior orders, fund, and attempt one forced reduction.

    Use a deterministic roster order for ordinary orders, and the largest marked
    nonflat position for liquidation (roster order breaks ties). An economic
    admission refusal cancels the order; structural/numerical errors abort the
    entire immutable transition. No search for an alternative affordable fill.
    """
    if fill_limits is not None and type(fill_limits) is not HyperliquidFillLimits:
        raise ValueError("fill risk limits must be native")
    state = _mark_hyperliquid_event(
        before, event, expected_event_digest=expected_event_digest
    )
    return _advance_marked_hyperliquid_event(
        before, event, state, fill_limits=fill_limits
    )


def _mark_hyperliquid_event(
    before: FuturesMarginAccount,
    event: HyperliquidMarketEvent,
    *,
    expected_event_digest: str,
) -> FuturesMarginAccount:
    """Validate and mark once, before any ordinary fill."""
    if type(before) is not FuturesMarginAccount or before.hyperliquid_rules is None:
        raise ValueError("event requires a native Hyperliquid margin account")
    if type(event) is not HyperliquidMarketEvent:
        raise ValueError("event requires a native market event")
    if type(expected_event_digest) is not str or event.digest != expected_event_digest:
        raise ValueError("pinned event digest mismatch")
    rules = before.hyperliquid_rules
    if event.dataset_id != before.dataset_id or event.rules_digest != rules.digest:
        raise ValueError("event dataset or rule binding mismatch")
    if tuple(r.symbol for r in event.rows) != tuple(a.name for a in rules.assets):
        raise ValueError("event market roster differs from account")
    return before.mark(
        tuple(r.mark_price for r in event.rows),
        processing_index=event.index,
        mark_time_ns=event.timestamp_ns,
    )


def _advance_marked_hyperliquid_event(
    before: FuturesMarginAccount,
    event: HyperliquidMarketEvent,
    state: FuturesMarginAccount,
    *,
    fill_limits: HyperliquidFillLimits | None = None,
    partition_fill_context: _PartitionFillContext | None = None,
    owner_prior_partial_block_ms: int | None = None,
) -> HyperliquidEventResult:
    """Native fill/funding/liquidation after the already verified mark."""
    if fill_limits is not None and partition_fill_context is not None:
        raise ValueError("cannot mix local and parent risk limits")
    rules = before.hyperliquid_rules
    assert rules is not None
    survivors = {o.order_id for o in state.order_book.active_orders}
    expired = [
        o.order_id
        for o in before.order_book.active_orders
        if o.order_id not in survivors
    ]
    capacities = [r.executable_quantity for r in event.rows]
    fills = []
    for order in sorted(
        state.order_book.active_orders, key=lambda o: o.intent.symbol_index
    ):
        if event.index < order.intent.eligible_index:
            continue
        index = order.intent.symbol_index
        row = event.rows[index]
        remaining = _remaining(order)
        lot = rules.assets[index].lot_size
        count = min(abs(remaining), capacities[index]) // lot
        if count > _MAX_LOTS:
            raise ValueError("ordinary fill lot count exceeds bound")
        count *= 1 if remaining > 0 else -1
        price = row.buy_price if remaining > 0 else row.sell_price
        quantity = amount(count * lot, "simulated ordinary fill quantity")
        fee = amount(
            abs(quantity) * price * row.taker_fee_rate,
            "ordinary fill fee",
            nonnegative=True,
        )
        outcome: FillOutcome = "no_capacity"
        if quantity:
            try:
                candidate = state.fill(
                    order.order_id,
                    quantity=project_quantity(quantity),
                    price=price,
                    fee_quote=fee,
                    processing_index=event.index,
                    lot_size=float(lot),
                    lot_count=count,
                )
                if not order.intent.reduce_only:
                    if fill_limits is not None:
                        fill_limits.require(candidate)
                    if partition_fill_context is not None:
                        partition_fill_context.require(candidate)
            except FuturesAdmissionError as error:
                # Only explicitly classified admission refusals are economic outcomes.
                state = state.cancel(order.order_id, processing_index=event.index)
                outcome = error.code
                quantity = fee = ZERO
            else:
                state = candidate
                outcome = "filled"
                capacities[index] -= abs(quantity)
                if order.intent.time_in_force is TimeInForce.IOC and abs(
                    quantity
                ) < abs(remaining):
                    expired.append(order.order_id)
        elif order.intent.time_in_force is TimeInForce.IOC:
            state = state._replace_order(
                order.expire(processing_index=event.index, reason="ioc_no_capacity")
            )
            expired.append(order.order_id)
        fills.append(
            HyperliquidOrdinaryFill(
                order.order_id, row.symbol, outcome, quantity, price, fee
            )
        )
    if event.funding:
        state = state.fund_hyperliquid_hour(event.funding)
    liquidation = None
    if state.margin.maintenance_breached:
        # A breach requires a nonflat position. No venue priority is inferred.
        index = max(
            range(len(event.rows)),
            key=lambda i: abs(state.account.positions[i].mark_notional),
        )
        row = event.rows[index]
        position = state.account.positions[index]
        liquidation = simulate_hyperliquid_book_liquidation(
            state,
            row.symbol,
            execution_price=row.sell_price if position.quantity > 0 else row.buy_price,
            max_executable_quantity=capacities[index],
            taker_fee_rate=row.taker_fee_rate,
            owner_prior_partial_block_ms=owner_prior_partial_block_ms,
        )
        state = liquidation.after
        capacities[index] -= abs(liquidation.filled_quantity)
    result = HyperliquidEventResult(
        before.digest,
        event.digest,
        state,
        tuple(fills),
        tuple(expired),
        tuple(capacities),
        liquidation,
        amount(
            state.account.equity_quote - before.account.equity_quote,
            "net equity increment",
        ),
        fill_limits,
        partition_fill_context,
    )
    _ = result.reward
    return result


def verify_hyperliquid_event_receipt(
    before: FuturesMarginAccount,
    event: HyperliquidMarketEvent,
    payload: object,
    *,
    expected_event_digest: str,
    expected_digest: str,
    fill_limits: HyperliquidFillLimits | None = None,
) -> HyperliquidEventResult:
    """Verify event and receipt by replaying the very same transition."""
    result = advance_hyperliquid_event(
        before,
        event,
        expected_event_digest=expected_event_digest,
        fill_limits=fill_limits,
    )
    require_payload(result.payload(), payload, expected_digest)
    return result
