"""Exact generic owned-collateral futures event boundary.

Uniform linear contract margin only. Conversion is a separate explicit
current-observation operation, not an automatic source of settlement cash.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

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
    symbol,
)
from trade_rl.simulation.product_accounts.collateral import (
    CollateralInventory,
    CollateralMarketObservation,
    CollateralPolicy,
    _pin,
)
from trade_rl.simulation.product_accounts.collateral_exposure import (
    OwnedCollateralExposure,
    OwnedCollateralRiskLimits,
)
from trade_rl.simulation.product_accounts.event import HyperliquidFillLimits
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.liquidation import (
    LiquidationResult,
    LiquidationRule,
    liquidate_futures,
)
from trade_rl.simulation.product_accounts.reservation import (
    AdmissionCode,
    FuturesAdmissionError,
    FuturesMarginAccount,
    _remaining,
)
from trade_rl.simulation.quantities import exact_quantity, project_quantity

_MAX_LOTS = 2**63 - 1


@dataclass(frozen=True, slots=True)
class MultiCollateralEventPolicy:
    collateral: CollateralPolicy
    initial_quote: Fraction
    contracts: tuple[LinearContract, ...]
    liquidation_rules: tuple[LiquidationRule, ...]
    affordable_ioc_lot_limit: int | None = None
    liquidation_capacity_fallback: bool = False
    owned_collateral_risk: OwnedCollateralRiskLimits | None = None

    def __post_init__(self) -> None:
        if (
            self.owned_collateral_risk is not None
            and type(self.owned_collateral_risk) is not OwnedCollateralRiskLimits
        ):
            raise ValueError("owned collateral risk must be native limits")
        if type(self.liquidation_capacity_fallback) is not bool:
            raise ValueError("liquidation capacity fallback must be boolean")
        if self.affordable_ioc_lot_limit is not None and (
            type(self.affordable_ioc_lot_limit) is not int
            or not 1 <= self.affordable_ioc_lot_limit <= 1024
        ):
            raise ValueError("invalid affordable IOC lot search bound")
        if type(self.collateral) is not CollateralPolicy:
            raise ValueError(
                "multi-collateral event policy requires native collateral policy"
            )
        amount(self.initial_quote, "initial settlement cash", nonnegative=True)
        roster(self.contracts, LinearContract, field="futures contracts")
        roster(self.liquidation_rules, LiquidationRule, field="liquidation rules")
        if len(set(self.symbols)) != len(self.symbols) or self.symbols != tuple(
            r.symbol for r in self.liquidation_rules
        ):
            raise ValueError("multi-collateral contract/rule roster differs")
        for rule in self.liquidation_rules:
            if (
                rule.dataset_id != self.collateral.dataset_id
                or rule.quote_currency != self.collateral.quote_currency
            ):
                raise ValueError("multi-collateral liquidation rule identity differs")
            if exact_quantity(project_quantity(rule.lot_size)) != rule.lot_size:
                raise ValueError(
                    "multi-collateral lot must round-trip through native order quantities"
                )

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(c.symbol for c in self.contracts)

    @property
    def dataset_id(self) -> str:
        return self.collateral.dataset_id

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_multi_collateral_event_policy_v1",
            "collateral_policy": self.collateral.payload(),
            "initial_quote": str(self.initial_quote),
            "contracts": [c.payload() for c in self.contracts],
            "liquidation_rules": [r.payload() for r in self.liquidation_rules],
            "clock": "mark_prior_orders_close_funding_one_forced_reduction",
            "conversion": "explicit_current_mark_only_no_auto_sale",
        }
        if self.affordable_ioc_lot_limit is not None:
            payload.update(
                schema="local_multi_collateral_event_policy_v2",
                affordable_ioc_lot_limit=self.affordable_ioc_lot_limit,
            )
        if self.liquidation_capacity_fallback:
            payload.update(
                schema="local_multi_collateral_event_policy_v3",
                liquidation_capacity_fallback=True,
            )
        if self.owned_collateral_risk is not None:
            payload.update(
                schema="local_multi_collateral_event_policy_v4",
                owned_collateral_risk=self.owned_collateral_risk.payload(),
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def require_event(
        self, event: MultiCollateralMarketEvent, expected_digest: str
    ) -> None:
        _pin(expected_digest, "multi-collateral market event")
        if (
            type(event) is not MultiCollateralMarketEvent
            or event.digest != expected_digest
            or event.policy_digest != self.digest
            or event.dataset_id != self.dataset_id
            or tuple(r.symbol for r in event.rows) != self.symbols
        ):
            raise ValueError("multi-collateral event rule, identity or digest differs")
        event.collateral.require(self.collateral, event.collateral.digest)
        if any(
            not max(r.known_at_index, r.effective_from_index)
            <= event.index
            < r.valid_until_index
            for r in self.liquidation_rules
        ):
            raise ValueError(
                "multi-collateral liquidation rule outside observed validity window"
            )

    def require_state(self, state: FuturesMarginAccount) -> None:
        if type(state) is not FuturesMarginAccount:
            raise ValueError("native futures margin state required")
        inv = state.account.collateral
        if (
            inv is None
            or inv.policy != self.collateral
            or state.dataset_id != self.dataset_id
            or state.account.initial_wallet_quote != self.initial_quote
            or tuple(p.contract for p in state.account.positions) != self.contracts
            or state.margin_schedule is not None
            or state.mark_time_ns is not None
            or state.hyperliquid_rules is not None
            or state.account.collateral_scope is not None
        ):
            raise ValueError("multi-collateral account differs from event policy")
        for position, rule in zip(
            state.account.positions, self.liquidation_rules, strict=True
        ):
            if (
                not max(rule.known_at_index, rule.effective_from_index)
                <= state.mark_index
                < rule.valid_until_index
            ):
                raise ValueError("multi-collateral account outside event rule validity")
            if (position.quantity / rule.lot_size).denominator != 1:
                raise ValueError("position is not aligned with event lot")
        for order in state.order_book.active_orders:
            lot = self.liquidation_rules[order.intent.symbol_index].lot_size
            if (_remaining(order) / lot).denominator != 1:
                raise ValueError("pending order is not aligned with event lot")

    def open_flat(
        self,
        event: MultiCollateralMarketEvent,
        *,
        expected_policy_digest: str,
        expected_event_digest: str,
    ) -> FuturesMarginAccount:
        _pin(expected_policy_digest, "multi-collateral event policy")
        if self.digest != expected_policy_digest:
            raise ValueError("multi-collateral event policy digest differs")
        self.require_event(event, expected_event_digest)
        inventory = CollateralInventory.open(
            self.collateral,
            event.collateral,
            expected_policy_digest=self.collateral.digest,
            expected_observation_digest=event.collateral.digest,
        )
        account = FuturesAccount.open(
            self.collateral.quote_currency,
            self.initial_quote,
            self.contracts,
            tuple(r.mark_price for r in event.rows),
            collateral=inventory,
        )
        state = FuturesMarginAccount.open(
            account, dataset_id=self.dataset_id, mark_index=event.index
        )
        return _fund(state, event)


@dataclass(frozen=True, slots=True)
class MultiCollateralMarketRow:
    symbol: str
    mark_price: Fraction
    buy_price: Fraction
    sell_price: Fraction
    executable_contracts: Fraction
    funding_price_quote: Fraction | None
    funding_rate: Fraction

    def __post_init__(self) -> None:
        symbol(self.symbol)
        for price in (self.mark_price, self.buy_price, self.sell_price):
            amount(price, "futures price in settlement quote", positive=True)
        if not self.sell_price <= self.mark_price <= self.buy_price:
            raise ValueError("futures conversion prices must bracket mark")
        amount(self.executable_contracts, "executable contracts", nonnegative=True)
        amount(self.funding_rate, "funding rate")
        if self.funding_price_quote is None:
            if self.funding_rate:
                raise ValueError("funding rate requires explicit event price")
        else:
            amount(self.funding_price_quote, "funding event price", positive=True)

    def payload(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "mark_price": str(self.mark_price),
            "buy_price": str(self.buy_price),
            "sell_price": str(self.sell_price),
            "executable_contracts": str(self.executable_contracts),
            "funding_price_quote": None
            if self.funding_price_quote is None
            else str(self.funding_price_quote),
            "funding_rate": str(self.funding_rate),
        }

    @classmethod
    def from_payload(cls, value: object) -> MultiCollateralMarketRow:
        p = record(
            value,
            {
                "symbol",
                "mark_price",
                "buy_price",
                "sell_price",
                "executable_contracts",
                "funding_price_quote",
                "funding_rate",
            },
            field="multi-collateral market row",
        )
        return cls(
            symbol(p["symbol"]),
            fraction(p["mark_price"], "mark"),
            fraction(p["buy_price"], "buy"),
            fraction(p["sell_price"], "sell"),
            fraction(p["executable_contracts"], "capacity"),
            None
            if p["funding_price_quote"] is None
            else fraction(p["funding_price_quote"], "funding price"),
            fraction(p["funding_rate"], "funding rate"),
        )


@dataclass(frozen=True, slots=True)
class MultiCollateralMarketEvent:
    policy_digest: str
    index: int
    timestamp_ns: int
    available_at_ns: int
    source_digest: str
    collateral: CollateralMarketObservation
    rows: tuple[MultiCollateralMarketRow, ...]

    def __post_init__(self) -> None:
        _pin(self.policy_digest, "event policy")
        _pin(self.source_digest, "event source")
        revision(self.index)
        revision(self.timestamp_ns)
        revision(self.available_at_ns)
        if self.available_at_ns > self.timestamp_ns:
            raise ValueError("multi-collateral event clock is not causal")
        if (
            type(self.collateral) is not CollateralMarketObservation
            or self.collateral.index != self.index
        ):
            raise ValueError("collateral observation index differs from futures event")
        roster(self.rows, MultiCollateralMarketRow, field="futures market rows")
        if len({r.symbol for r in self.rows}) != len(self.rows):
            raise ValueError("duplicate futures market symbol")

    @property
    def dataset_id(self) -> str:
        return self.collateral.dataset_id

    @property
    def funded_symbols(self) -> tuple[str, ...]:
        return tuple(r.symbol for r in self.rows if r.funding_price_quote is not None)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_multi_collateral_market_event_v1",
            "policy_digest": self.policy_digest,
            "index": self.index,
            "timestamp_ns": self.timestamp_ns,
            "available_at_ns": self.available_at_ns,
            "source_digest": self.source_digest,
            "collateral": self.collateral.payload(),
            "collateral_digest": self.collateral.digest,
            "rows": [r.payload() for r in self.rows],
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> MultiCollateralMarketEvent:
        p = record(
            value,
            {
                "schema",
                "policy_digest",
                "index",
                "timestamp_ns",
                "available_at_ns",
                "source_digest",
                "collateral",
                "collateral_digest",
                "rows",
            },
            field="multi-collateral event",
        )
        result = cls(
            p["policy_digest"],
            revision(p["index"]),
            revision(p["timestamp_ns"]),
            revision(p["available_at_ns"]),
            p["source_digest"],
            CollateralMarketObservation.from_payload(
                p["collateral"], expected_digest=p["collateral_digest"]
            ),
            tuple(
                MultiCollateralMarketRow.from_payload(r)
                for r in rows(p["rows"], field="futures market rows")
            ),
        )
        require_payload(result.payload(), value, expected_digest)
        return result


def _fund(
    state: FuturesMarginAccount, event: MultiCollateralMarketEvent
) -> FuturesMarginAccount:
    for row in event.rows:
        if row.funding_price_quote is not None:
            state = state.fund(
                row.symbol,
                row.funding_price_quote,
                row.funding_rate,
                processing_index=event.index,
            )
    return state


@dataclass(frozen=True, slots=True)
class MultiCollateralFill:
    order_id: str
    symbol: str
    outcome: Literal["filled", "no_capacity"] | AdmissionCode
    quantity: Fraction
    price: Fraction
    fee_quote: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "outcome": self.outcome,
            "quantity": str(self.quantity),
            "price": str(self.price),
            "fee_quote": str(self.fee_quote),
        }


@dataclass(frozen=True, slots=True)
class MultiCollateralEventResult:
    before_digest: str
    policy_digest: str
    event_digest: str
    after: FuturesMarginAccount
    fills: tuple[MultiCollateralFill, ...]
    expired_order_ids: tuple[str, ...]
    remaining_capacity: tuple[Fraction, ...]
    liquidation: LiquidationResult | None
    net_equity_delta_quote: Fraction
    fill_limits: HyperliquidFillLimits | None = None
    owned_collateral_exposure: OwnedCollateralExposure | None = None

    @property
    def reward(self) -> Fraction:
        return amount(
            self.net_equity_delta_quote / self.after.account.initial_capital_quote,
            "multi-collateral fixed-capital reward",
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "local_multi_collateral_event_receipt_v1",
            "before_digest": self.before_digest,
            "policy_digest": self.policy_digest,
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
            payload.update(
                schema="local_multi_collateral_risk_event_receipt_v1",
                fill_limits=self.fill_limits.payload(),
            )
        if self.owned_collateral_exposure is not None:
            payload.update(
                schema="local_multi_collateral_owned_risk_event_receipt_v1",
                owned_collateral_exposure=self.owned_collateral_exposure.payload(),
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def advance_multi_collateral_event(
    before: FuturesMarginAccount,
    policy: MultiCollateralEventPolicy,
    event: MultiCollateralMarketEvent,
    *,
    expected_policy_digest: str,
    expected_event_digest: str,
    fill_limits: HyperliquidFillLimits | None = None,
) -> MultiCollateralEventResult:
    """One consecutive observed index; the tape cursor owns timestamp ordering."""
    _pin(expected_policy_digest, "multi-collateral event policy")
    if (
        type(policy) is not MultiCollateralEventPolicy
        or policy.digest != expected_policy_digest
    ):
        raise ValueError("multi-collateral event policy digest differs")
    policy.require_state(before)
    policy.require_event(event, expected_event_digest)
    if event.index != before.mark_index + 1:
        raise ValueError("multi-collateral event must advance one index")
    if fill_limits is not None:
        if type(fill_limits) is not HyperliquidFillLimits:
            raise ValueError("fill risk limits must be native")
        if any(
            order.intent.time_in_force is not TimeInForce.IOC
            or order.intent.submit_index != before.mark_index
            or order.intent.eligible_index != event.index
            for order in before.order_book.active_orders
        ):
            raise ValueError("risk-bound fills require next-event IOC orders")
    state = before.mark(
        tuple(r.mark_price for r in event.rows),
        processing_index=event.index,
        collateral_observation=event.collateral,
        expected_collateral_digest=event.collateral.digest,
    )
    survivors = {o.order_id for o in state.order_book.active_orders}
    expired = [
        o.order_id
        for o in before.order_book.active_orders
        if o.order_id not in survivors
    ]
    capacity = [r.executable_contracts for r in event.rows]
    fills: list[MultiCollateralFill] = []
    for order in sorted(
        state.order_book.active_orders, key=lambda o: o.intent.symbol_index
    ):
        if event.index < order.intent.eligible_index:
            continue
        i = order.intent.symbol_index
        row, rule = event.rows[i], policy.liquidation_rules[i]
        remaining = _remaining(order)
        lots = min(abs(remaining), capacity[i]) // rule.lot_size
        if lots > _MAX_LOTS:
            raise ValueError("ordinary fill exceeds bounded lot count")
        sign = 1 if remaining > ZERO else -1
        count = sign * lots
        price = row.buy_price if remaining > ZERO else row.sell_price
        quantity = fee = ZERO
        outcome: Literal["filled", "no_capacity"] | AdmissionCode = "no_capacity"
        if count:
            while True:
                quantity = amount(count * rule.lot_size, "ordinary fill contracts")
                fee = amount(
                    abs(quantity)
                    * policy.contracts[i].multiplier
                    * price
                    * rule.execution_fee_rate,
                    "ordinary fee",
                    nonnegative=True,
                )
                try:
                    candidate = state.fill(
                        order.order_id,
                        quantity=project_quantity(quantity),
                        price=price,
                        fee_quote=fee,
                        processing_index=event.index,
                        lot_size=project_quantity(rule.lot_size),
                        lot_count=count,
                    )
                    if not order.intent.reduce_only:
                        if fill_limits is not None:
                            fill_limits.require(candidate)
                        if policy.owned_collateral_risk is not None:
                            policy.owned_collateral_risk.require(candidate)
                except FuturesAdmissionError as error:
                    # Only an IOC with a released remainder can safely search
                    # smaller quantities after an actual initial-margin refusal.
                    # All candidates use the same immutable pre-fill account.
                    limit = policy.affordable_ioc_lot_limit
                    if (
                        limit is not None
                        and order.intent.time_in_force is TimeInForce.IOC
                        and not order.intent.reduce_only
                        and error.code == "initial_margin"
                        and abs(count) > 1
                    ):
                        if lots > limit:
                            raise ValueError(
                                "affordable IOC lot search exceeds explicit bound"
                            ) from error
                        count -= sign
                        continue
                    state = state.cancel(order.order_id, processing_index=event.index)
                    outcome = error.code
                    quantity = fee = ZERO
                else:
                    state = candidate
                    outcome = "filled"
                    capacity[i] -= abs(quantity)
                    if order.intent.time_in_force is TimeInForce.IOC and abs(
                        quantity
                    ) < abs(remaining):
                        expired.append(order.order_id)
                break
        elif order.intent.time_in_force is TimeInForce.IOC:
            state = state._replace_order(
                order.expire(processing_index=event.index, reason="ioc_no_capacity")
            )
            expired.append(order.order_id)
        fills.append(
            MultiCollateralFill(
                order.order_id, row.symbol, outcome, quantity, price, fee
            )
        )
    state = _fund(state, event)
    liquidation = None
    if state.margin.maintenance_breached:
        # Fixed roster tie-break, not an inferred venue priority. The opt-in
        # policy may bypass positions for which even one whole lot cannot be
        # executed. If all are blocked, keep the original zero-fill attempt
        # (and its native order cancellation and residual-breach evidence).
        candidates = range(len(event.rows))
        executable = (
            tuple(
                j
                for j in candidates
                if min(abs(state.account.positions[j].quantity), capacity[j])
                >= policy.liquidation_rules[j].lot_size
            )
            if policy.liquidation_capacity_fallback
            else ()
        )
        i = max(
            executable or candidates,
            key=lambda j: abs(state.account.positions[j].mark_notional),
        )
        row, rule = event.rows[i], policy.liquidation_rules[i]
        liquidation = liquidate_futures(
            state,
            rule,
            processing_index=event.index,
            execution_price=row.sell_price
            if state.account.positions[i].quantity > ZERO
            else row.buy_price,
            max_executable_quantity=capacity[i],
        )
        state = liquidation.after
        capacity[i] -= abs(liquidation.closed_quantity)
    policy.require_state(state)
    result = MultiCollateralEventResult(
        before.digest,
        policy.digest,
        event.digest,
        state,
        tuple(fills),
        tuple(expired),
        tuple(capacity),
        liquidation,
        amount(
            state.account.equity_quote - before.account.equity_quote,
            "multi-collateral equity increment",
        ),
        fill_limits,
        None
        if policy.owned_collateral_risk is None
        else policy.owned_collateral_risk.exposure(state),
    )
    _ = result.reward
    return result


def verify_multi_collateral_event(
    before: FuturesMarginAccount,
    policy: MultiCollateralEventPolicy,
    event: MultiCollateralMarketEvent,
    value: object,
    *,
    expected_policy_digest: str,
    expected_event_digest: str,
    expected_digest: str,
    fill_limits: HyperliquidFillLimits | None = None,
) -> MultiCollateralEventResult:
    result = advance_multi_collateral_event(
        before,
        policy,
        event,
        expected_policy_digest=expected_policy_digest,
        expected_event_digest=expected_event_digest,
        fill_limits=fill_limits,
    )
    require_payload(result.payload(), value, expected_digest)
    return result
