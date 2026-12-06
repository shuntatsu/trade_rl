"""Immutable observed-tape cursor for explicit scoped futures orders/transfers.

The opt-in weight path delegates risk projection to PreTradeRisk.
No strategy or second accounting engine is introduced.
A caller chooses only from the current observed state; the next market event
is selected by the pinned tape. Terminal reduction is explicit; no debt waiver.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction

import numpy as np

from trade_rl.artifacts.hashing import content_digest
from trade_rl.risk.pretrade import PreTradeRisk, PreTradeRiskConfig
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
)
from trade_rl.simulation.product_accounts.event import (
    HyperliquidFillLimits,
    HyperliquidMarketEvent,
    _digest,
)
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.isolated import (
    CollateralTransfer,
    HyperliquidCollateralPolicy,
    HyperliquidCollateralPortfolio,
    require_partition_event,
)
from trade_rl.simulation.product_accounts.isolated_event import (
    PartitionedHyperliquidEventResult,
    advance_partitioned_hyperliquid_event,
)
from trade_rl.simulation.product_accounts.reservation import (
    FuturesAdmissionError,
    _is_reduction,
)
from trade_rl.simulation.quantities import exact_quantity, project_quantity

PartitionWeightTargets = tuple[float | None, ...]


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionWeightConfig:
    """Parent exposure policy, not permission to transfer scoped collateral."""

    risk_config: PreTradeRiskConfig
    price_buffer_rate: Fraction
    fee_rate_ceiling: Fraction

    def __post_init__(self) -> None:
        if type(self.risk_config) is not PreTradeRiskConfig:
            raise ValueError("partition requires native risk config")
        amount(self.price_buffer_rate, "partition price buffer", nonnegative=True)
        amount(self.fee_rate_ceiling, "partition fee ceiling", nonnegative=True)
        if self.price_buffer_rate > 1 or self.fee_rate_ceiling > 1:
            raise ValueError("partition price buffer or fee ceiling exceeds one")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_weight_config_v1",
            "risk_config": asdict(self.risk_config),
            "price_buffer_rate": str(self.price_buffer_rate),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralSession:
    _tape: HyperliquidEventTape
    portfolio: HyperliquidCollateralPortfolio
    published_dataset_artifact_digest: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self._tape) is not HyperliquidEventTape
            or type(self.portfolio) is not HyperliquidCollateralPortfolio
        ):
            raise ValueError("collateral session requires a native tape and portfolio")
        if self.published_dataset_artifact_digest is not None:
            _digest(
                self.published_dataset_artifact_digest, "published Dataset artifact"
            )
        first, last = self._tape.events[0], self._tape.events[-1]
        policy = self.portfolio.policy
        require_partition_event(policy, first, self._tape.event_digests[0])
        require_partition_event(policy, last, self._tape.event_digests[-1])
        if not first.index <= self.portfolio.mark_index <= last.index:
            raise ValueError("collateral session index outside pinned tape")
        current = self.current_event
        if self.portfolio.mark_time_ns != current.timestamp_ns:
            raise ValueError("collateral session mark clock differs")
        for scope, names in zip(
            self.portfolio.scopes, policy.scope_symbols, strict=True
        ):
            if tuple(p.mark_price for p in scope.account.positions) != tuple(
                row.mark_price for row in current.rows if row.symbol in names
            ):
                raise ValueError("collateral session marks differ from pinned tape")
            if scope.funding_event_digests != tuple(
                f.digest for f in current.funding if f.symbol in names
            ):
                raise ValueError(
                    "collateral session funding receipts differ from pinned tape"
                )
            if any(
                o.intent.eligible_index > last.index
                for o in scope.order_book.active_orders
            ):
                raise ValueError("reservation eligibility outside pinned tape")

    @classmethod
    def open(
        cls,
        tape: HyperliquidEventTape,
        policy: HyperliquidCollateralPolicy,
        *,
        expected_tape_digest: str,
        expected_policy_digest: str,
        published_dataset_artifact_digest: str | None = None,
    ) -> HyperliquidCollateralSession:
        _digest(expected_tape_digest, "collateral tape")
        if (
            type(tape) is not HyperliquidEventTape
            or tape.digest != expected_tape_digest
        ):
            raise ValueError("collateral tape digest differs")
        portfolio = HyperliquidCollateralPortfolio.open(
            policy,
            tape.events[0],
            expected_policy_digest=expected_policy_digest,
            expected_event_digest=tape.event_digests[0],
        )
        return cls(tape, portfolio, published_dataset_artifact_digest)

    @property
    def current_event(self) -> HyperliquidMarketEvent:
        return self._tape.events[self.portfolio.mark_index - self._tape.events[0].index]

    @property
    def time_window_ns(self) -> tuple[int, int]:
        return self._tape.events[0].timestamp_ns, self._tape.events[-1].timestamp_ns

    @property
    def event_window(self) -> tuple[int, int]:
        return self._tape.events[0].index, self._tape.events[-1].index

    @property
    def at_end(self) -> bool:
        return self.portfolio.mark_index == self._tape.events[-1].index

    @property
    def cash_settled(self) -> bool:
        return (
            self.at_end
            and not self.portfolio.realized_debt_quote
            and all(
                not scope.order_book.active_orders
                and not any(p.quantity for p in scope.account.positions)
                for scope in self.portfolio.scopes
            )
        )

    def reserve(
        self,
        name: str,
        intent: OrderIntent,
        *,
        price_ceiling: Fraction,
        fee_rate_ceiling: Fraction,
    ) -> HyperliquidCollateralSession:
        if self.at_end:
            raise ValueError("cannot reserve at end of collateral tape")
        if (
            type(intent) is not OrderIntent
            or intent.eligible_index > self._tape.events[-1].index
        ):
            raise ValueError("reservation eligibility outside pinned tape")
        return replace(
            self,
            portfolio=self.portfolio.reserve(
                name,
                intent,
                price_ceiling=price_ceiling,
                fee_rate_ceiling=fee_rate_ceiling,
            ),
        )

    def cancel(self, name: str, order_id: str) -> HyperliquidCollateralSession:
        return replace(
            self,
            portfolio=self.portfolio.cancel(
                name, order_id, processing_index=self.portfolio.mark_index
            ),
        )

    def transfer(
        self, name: str, quantity_quote: Fraction
    ) -> tuple[HyperliquidCollateralSession, CollateralTransfer]:
        result = self.portfolio.transfer(
            name, quantity_quote, processing_index=self.portfolio.mark_index
        )
        return replace(self, portfolio=result.after), result

    def advance(
        self, *, fill_limits: HyperliquidFillLimits | None = None
    ) -> tuple[HyperliquidCollateralSession, PartitionedHyperliquidEventResult]:
        if self.at_end:
            raise ValueError("cannot advance beyond end of collateral tape")
        offset = self.portfolio.mark_index - self._tape.events[0].index + 1
        result = advance_partitioned_hyperliquid_event(
            self.portfolio,
            self._tape.events[offset],
            expected_event_digest=self._tape.event_digests[offset],
            fill_limits=fill_limits,
        )
        return replace(self, portfolio=result.after), result

    def step_weights(
        self,
        targets: PartitionWeightTargets,
        *,
        config: HyperliquidPartitionWeightConfig,
        drawdown: Fraction,
    ) -> HyperliquidPartitionWeightStep:
        """Project global signed exposures; reserve against each scope's cash."""
        if type(config) is not HyperliquidPartitionWeightConfig:
            raise ValueError("partition weight step requires native config")
        amount(drawdown, "partition decision drawdown", nonnegative=True)
        if drawdown > 1:
            raise ValueError("partition decision drawdown exceeds one")
        if self.at_end:
            raise ValueError("cannot take weight step at end of collateral tape")
        if any(scope.order_book.active_orders for scope in self.portfolio.scopes):
            raise ValueError("partition weight step cannot start with pending orders")
        names = self.portfolio.policy.symbols
        if (
            type(targets) is not tuple
            or len(targets) != len(names)
            or any(
                v is not None
                and (type(v) is not float or not np.isfinite(v) or abs(v) > 10)
                for v in targets
            )
        ):
            raise ValueError("invalid numeric partition target vector")
        scopes = tuple(self.portfolio.scope_for_symbol(name) for name in names)
        indices = tuple(
            s.account._index(name) for name, s in zip(names, scopes, strict=True)
        )
        positions = tuple(
            s.account.positions[i] for s, i in zip(scopes, indices, strict=True)
        )
        equity = self.portfolio.equity_quote
        current = tuple(
            amount(p.mark_notional / equity, "partition current weight")
            if equity > ZERO
            else ZERO
            for p in positions
        )
        existing = np.asarray([float(v) for v in current], dtype=np.float64)
        requested = np.asarray(
            [existing[i] if v is None else v for i, v in enumerate(targets)],
            dtype=np.float64,
        )
        emergency = np.asarray(
            [equity <= ZERO or s.account.equity_quote <= ZERO for s in scopes],
            dtype=np.bool_,
        )
        risk = config.risk_config
        constrained = PreTradeRisk(risk).constrain(
            requested,
            current=existing,
            drawdown=float(drawdown),
            emergency_flatten_mask=emergency,
        )
        weights = tuple(float(v) for v in constrained.weights)
        holds = tuple(
            i
            for i, v in enumerate(targets)
            if v is None and weights[i] == existing[i] and not emergency[i]
        )
        scale = exact_quantity(constrained.risk_scale)
        limits = HyperliquidFillLimits(
            exact_quantity(float(risk.max_gross)) * scale,
            exact_quantity(float(risk.max_abs_weight)) * scale,
        )
        quantities: list[Fraction | None] = []
        for i, (p, rule, weight) in enumerate(
            zip(positions, self.portfolio.policy.rules.assets, weights, strict=True)
        ):
            if i in holds:
                quantities.append(None)
                continue
            raw = (
                exact_quantity(weight)
                * max(ZERO, equity)
                / (p.contract.multiplier * p.mark_price)
            )
            quantities.append(
                amount(
                    (1 if raw >= ZERO else -1)
                    * (abs(raw) // rule.lot_size)
                    * rule.lot_size,
                    "partition target contracts",
                )
            )
        target_id = content_digest(
            {
                "schema": "hyperliquid_local_partition_weight_target_v1",
                "config_digest": config.digest,
                "before_portfolio_digest": self.portfolio.digest,
                "current_event_digest": self.current_event.digest,
                "drawdown": str(drawdown),
                "weights": list(weights),
                "holds": list(holds),
            }
        )
        reserved = self
        submitted: list[str] = []
        refused: list[tuple[int, str]] = []
        for i, (name, scope, local_i, p, target) in enumerate(
            zip(names, scopes, indices, positions, quantities, strict=True)
        ):
            if target is None:
                continue
            delta = amount(target - p.quantity, "partition target delta")
            if not delta:
                continue
            if scope.account.equity_quote <= ZERO:
                refused.append((i, "nonpositive_scope_equity"))
                continue
            projected = project_quantity(delta)
            if exact_quantity(projected) != delta:
                raise ValueError("partition target quantity cannot round-trip exactly")
            intent = OrderIntent.create(
                dataset_id=scope.dataset_id,
                target_identity=target_id,
                execution_policy_digest=scope.policy_digest,
                symbol_index=local_i,
                requested_quantity=projected,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                limit_price=None,
                stop_price=None,
                submit_index=scope.mark_index,
                eligible_index=scope.mark_index + 1,
                expiry_index=scope.mark_index + 1,
                submission_reference_price=float(p.mark_price),
                decision_equity=float(scope.account.equity_quote),
                reduce_only=_is_reduction(p.quantity, delta),
            )
            try:
                reserved = reserved.reserve(
                    name,
                    intent,
                    price_ceiling=max(
                        p.mark_price * (1 + config.price_buffer_rate),
                        exact_quantity(float(p.mark_price)),
                    ),
                    fee_rate_ceiling=config.fee_rate_ceiling,
                )
            except FuturesAdmissionError as error:
                refused.append((i, error.code))
            else:
                submitted.append(intent.order_id)
        after, event = reserved.advance(fill_limits=limits)
        if any(scope.order_book.active_orders for scope in after.portfolio.scopes):
            raise ValueError("partition weight step retained active orders")
        result = HyperliquidPartitionWeightStep(
            self.digest,
            config.digest,
            targets,
            drawdown,
            current,
            weights,
            tuple(quantities),
            holds,
            constrained.reasons,
            tuple(submitted),
            tuple(refused),
            event,
            after,
        )
        _ = result.digest
        return result

    def settle_terminal(
        self, *, price_buffer_rate: Fraction, fee_rate_ceiling: Fraction
    ) -> HyperliquidCollateralSettlement:
        """Consume remaining events with explicit scope-local reduction only."""
        amount(price_buffer_rate, "terminal price buffer", nonnegative=True)
        amount(fee_rate_ceiling, "terminal fee ceiling", nonnegative=True)
        if price_buffer_rate > 1 or fee_rate_ceiling > 1:
            raise ValueError("terminal price buffer or fee ceiling exceeds one")
        current = self
        steps: list[HyperliquidCollateralSettlementRow] = []
        while True:
            at_end = current.at_end
            row = current._terminal_row(price_buffer_rate, fee_rate_ceiling)
            steps.append(row)
            current = row.after
            if at_end:
                break
        reward = amount(
            (current.portfolio.equity_quote - self.portfolio.equity_quote)
            / self.portfolio.policy.initial_quote,
            "partition terminal fixed-capital reward",
        )
        if reward != sum(
            (row.event.reward for row in steps if row.event is not None), ZERO
        ):
            raise ValueError("partition terminal reward does not reconcile")
        result = HyperliquidCollateralSettlement(
            self.digest,
            price_buffer_rate,
            fee_rate_ceiling,
            current,
            tuple(steps),
            reward,
        )
        _ = result.digest
        return result

    def _terminal_row(
        self, price_buffer_rate: Fraction, fee_rate_ceiling: Fraction
    ) -> HyperliquidCollateralSettlementRow:
        current = self
        cancelled: list[str] = []
        for scope in self.portfolio.scopes:
            for order in scope.order_book.active_orders:
                name = scope.account.positions[
                    order.intent.symbol_index
                ].contract.symbol
                current = current.cancel(name, order.order_id)
                cancelled.append(order.order_id)
        submitted: list[str] = []
        event = None
        if not current.at_end:
            target_id = content_digest(
                {
                    "schema": "hyperliquid_partition_terminal_target_v1",
                    "before_portfolio_digest": current.portfolio.digest,
                    "current_event_digest": current.current_event.digest,
                    "price_buffer_rate": str(price_buffer_rate),
                    "fee_rate_ceiling": str(fee_rate_ceiling),
                }
            )
            for scope in current.portfolio.scopes:
                equity = scope.account.equity_quote
                if equity <= ZERO:
                    continue
                for i, position in enumerate(scope.account.positions):
                    if not position.quantity:
                        continue
                    quantity = -position.quantity
                    projected = project_quantity(quantity)
                    if exact_quantity(projected) != quantity:
                        raise ValueError(
                            "terminal close quantity cannot round-trip exactly"
                        )
                    intent = OrderIntent.create(
                        dataset_id=scope.dataset_id,
                        target_identity=target_id,
                        execution_policy_digest=scope.policy_digest,
                        symbol_index=i,
                        requested_quantity=projected,
                        order_type=OrderType.MARKET,
                        time_in_force=TimeInForce.IOC,
                        limit_price=None,
                        stop_price=None,
                        submit_index=scope.mark_index,
                        eligible_index=scope.mark_index + 1,
                        expiry_index=scope.mark_index + 1,
                        submission_reference_price=float(position.mark_price),
                        decision_equity=float(equity),
                        reduce_only=True,
                    )
                    current = current.reserve(
                        position.contract.symbol,
                        intent,
                        price_ceiling=max(
                            position.mark_price * (1 + price_buffer_rate),
                            exact_quantity(float(position.mark_price)),
                        ),
                        fee_rate_ceiling=fee_rate_ceiling,
                    )
                    submitted.append(intent.order_id)
            current, event = current.advance()
        return HyperliquidCollateralSettlementRow(
            self.portfolio.digest, tuple(cancelled), tuple(submitted), event, current
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_collateral_session_v1",
            "tape_digest": self._tape.digest,
            "policy_digest": self.portfolio.policy.digest,
            "published_dataset_artifact_digest": self.published_dataset_artifact_digest,
            "portfolio": self.portfolio.payload(),
            "portfolio_digest": self.portfolio.digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        tape: HyperliquidEventTape,
        policy: HyperliquidCollateralPolicy,
        expected_tape_digest: str,
        expected_policy_digest: str,
        expected_digest: str,
        expected_dataset_artifact_digest: str | None = None,
    ) -> HyperliquidCollateralSession:
        _digest(expected_tape_digest, "collateral tape")
        _digest(expected_policy_digest, "collateral policy")
        _digest(expected_digest, "collateral session")
        if expected_dataset_artifact_digest is not None:
            _digest(expected_dataset_artifact_digest, "published Dataset artifact")
        p = record(
            value,
            {
                "schema",
                "tape_digest",
                "policy_digest",
                "published_dataset_artifact_digest",
                "portfolio",
                "portfolio_digest",
            },
            field="collateral session",
        )
        if (
            type(tape) is not HyperliquidEventTape
            or tape.digest != expected_tape_digest
            or p["tape_digest"] != expected_tape_digest
        ):
            raise ValueError("collateral session tape pin differs")
        if (
            p["policy_digest"] != expected_policy_digest
            or p["published_dataset_artifact_digest"]
            != expected_dataset_artifact_digest
        ):
            raise ValueError("collateral session policy or publication pin differs")
        portfolio = HyperliquidCollateralPortfolio.from_payload(
            p["portfolio"],
            policy=policy,
            expected_policy_digest=expected_policy_digest,
            expected_digest=p["portfolio_digest"],
        )
        result = cls(tape, portfolio, expected_dataset_artifact_digest)
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralSettlementRow:
    before_portfolio_digest: str
    cancelled_order_ids: tuple[str, ...]
    submitted_order_ids: tuple[str, ...]
    event: PartitionedHyperliquidEventResult | None
    after: HyperliquidCollateralSession

    def payload(self) -> dict[str, object]:
        return {
            "before_portfolio_digest": self.before_portfolio_digest,
            "cancelled_order_ids": list(self.cancelled_order_ids),
            "submitted_order_ids": list(self.submitted_order_ids),
            "event": None if self.event is None else self.event.payload(),
            "after_portfolio_digest": self.after.portfolio.digest,
        }


@dataclass(frozen=True, slots=True)
class HyperliquidCollateralSettlement:
    before_digest: str
    price_buffer_rate: Fraction
    fee_rate_ceiling: Fraction
    after: HyperliquidCollateralSession
    steps: tuple[HyperliquidCollateralSettlementRow, ...]
    reward: Fraction

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_terminal_settlement_v1",
            "before_digest": self.before_digest,
            "price_buffer_rate": str(self.price_buffer_rate),
            "fee_rate_ceiling": str(self.fee_rate_ceiling),
            "after_digest": self.after.digest,
            "steps": [row.payload() for row in self.steps],
            "reward": str(self.reward),
            "settlement_complete": self.after.cash_settled,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_collateral_terminal_settlement(
    before: HyperliquidCollateralSession, value: object, *, expected_digest: str
) -> HyperliquidCollateralSettlement:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "price_buffer_rate",
            "fee_rate_ceiling",
            "after_digest",
            "steps",
            "reward",
            "settlement_complete",
        },
        field="partition terminal settlement",
    )
    result = before.settle_terminal(
        price_buffer_rate=fraction(p["price_buffer_rate"], "terminal price buffer"),
        fee_rate_ceiling=fraction(p["fee_rate_ceiling"], "terminal fee ceiling"),
    )
    require_payload(result.payload(), value, expected_digest)
    return result


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionWeightStep:
    before_digest: str
    config_digest: str
    requested_weights: PartitionWeightTargets
    drawdown: Fraction
    current_weights: tuple[Fraction, ...]
    approved_weights: tuple[float, ...]
    target_quantities: tuple[Fraction | None, ...]
    effective_holds: tuple[int, ...]
    risk_reasons: tuple[str, ...]
    submitted_order_ids: tuple[str, ...]
    refused_orders: tuple[tuple[int, str], ...]
    event: PartitionedHyperliquidEventResult
    after: HyperliquidCollateralSession

    @property
    def reward(self) -> Fraction:
        return self.event.reward

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_weight_step_v1",
            "before_digest": self.before_digest,
            "config_digest": self.config_digest,
            "requested_weights": list(self.requested_weights),
            "drawdown": str(self.drawdown),
            "current_weights": [str(v) for v in self.current_weights],
            "approved_weights": list(self.approved_weights),
            "target_quantities": [
                None if v is None else str(v) for v in self.target_quantities
            ],
            "effective_holds": list(self.effective_holds),
            "risk_reasons": list(self.risk_reasons),
            "submitted_order_ids": list(self.submitted_order_ids),
            "refused_orders": [list(v) for v in self.refused_orders],
            "event": self.event.payload(),
            "after_digest": self.after.digest,
            "reward": str(self.reward),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def verify_partition_weight_step(
    before: HyperliquidCollateralSession,
    value: object,
    *,
    config: HyperliquidPartitionWeightConfig,
    expected_digest: str,
) -> HyperliquidPartitionWeightStep:
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "config_digest",
            "requested_weights",
            "drawdown",
            "current_weights",
            "approved_weights",
            "target_quantities",
            "effective_holds",
            "risk_reasons",
            "submitted_order_ids",
            "refused_orders",
            "event",
            "after_digest",
            "reward",
        },
        field="partition weight step",
    )
    if (
        type(before) is not HyperliquidCollateralSession
        or type(config) is not HyperliquidPartitionWeightConfig
    ):
        raise ValueError(
            "partition weight verification requires native session and config"
        )
    if p["before_digest"] != before.digest or p["config_digest"] != config.digest:
        raise ValueError("partition weight step context differs")
    if type(p["requested_weights"]) is not list:
        raise ValueError("partition weight targets must be native list")
    result = before.step_weights(
        tuple(p["requested_weights"]),
        config=config,
        drawdown=fraction(p["drawdown"], "partition decision drawdown"),
    )
    require_payload(result.payload(), value, expected_digest)
    return result
